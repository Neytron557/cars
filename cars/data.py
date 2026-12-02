"""Loc-Bench loading, gold-file extraction, repository snapshots and splits.

Gold labels live only in `instances.parquet` and are read by the evaluator and
by the (training-fold) belief fitter. Nothing in the retrieval, view or judge
code reads them.
"""
import io
import os
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CARS_ROOT", "/workspace"))
DATA = ROOT / "data"
SNAP = DATA / "snapshots"
INDEX = DATA / "index"
MAX_FILE_BYTES = 1_500_000
SEED = 20261113


def load_locbench() -> pd.DataFrame:
    """The public Loc-Bench_V1 release (560 rows, single `test` split)."""
    path = DATA / "locbench.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from datasets import load_dataset

    df = load_dataset("czlll/Loc-Bench_V1", split="test").to_pandas()
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def parse_patch(patch: str):
    """Return [(old_path, new_path, status)] for every file in a unified diff."""
    out = []
    for block in re.split(r"(?m)^diff --git ", patch)[1:]:
        m = re.match(r"a/(\S+) b/(\S+)", block)
        if not m:
            continue
        header = block.split("\n@@", 1)[0]
        if re.search(r"(?m)^new file mode", header):
            status = "added"
        elif re.search(r"(?m)^deleted file mode", header):
            status = "deleted"
        elif re.search(r"(?m)^rename from", header):
            status = "renamed"
        else:
            status = "modified"
        out.append((m.group(1), m.group(2), status))
    return out


def is_test_path(path: str) -> bool:
    """Conservative test-file detector, applied identically to every method."""
    parts = path.lower().split("/")
    name = parts[-1]
    if any(p in ("test", "tests") for p in parts[:-1]):
        return True
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name in ("conftest.py", "tests.py")
    )


def snapshot_path(instance_id: str) -> Path:
    return SNAP / f"{instance_id}.parquet"


def fetch_snapshot(repo: str, sha: str, instance_id: str, retries: int = 5) -> str:
    """Stream the GitHub tarball for one commit and keep only its .py files.

    Members are read from the stream into memory; nothing is extracted to disk,
    so archive paths are never used as filesystem paths.
    """
    import requests

    out = snapshot_path(instance_id)
    if out.exists():
        return "cached"
    url = f"https://codeload.github.com/{repo}/tar.gz/{sha}"
    last = ""
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                if r.status_code == 404:
                    return "404"
                r.raise_for_status()
                paths, contents, skipped = [], [], 0
                with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                    for m in tf:
                        if not m.isfile() or not m.name.endswith(".py"):
                            continue
                        if m.size > MAX_FILE_BYTES:
                            skipped += 1
                            continue
                        rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
                        data = tf.extractfile(m).read()
                        paths.append(rel)
                        contents.append(data.decode("utf-8", errors="replace"))
            SNAP.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            pd.DataFrame({"path": paths, "content": contents}).to_parquet(
                tmp, compression="zstd"
            )
            tmp.rename(out)
            return f"ok files={len(paths)} skipped_large={skipped}"
        except Exception as e:  # network hiccup: back off and retry
            last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (attempt + 1))
    return f"error {last[:200]}"


def load_snapshot(instance_id: str) -> pd.DataFrame:
    return pd.read_parquet(snapshot_path(instance_id))


def build_instances(df: pd.DataFrame) -> pd.DataFrame:
    """Gold files, exclusions and the repository-grouped split.

    Gold (primary) = files named in Loc-Bench's `edit_functions` that exist at
    `base_commit`; this is the benchmark's own file-level label. `gold_patch`
    (every modified .py file in the reference patch) is kept for comparison.
    """
    rows = []
    for r in df.itertuples():
        sp = snapshot_path(r.instance_id)
        if not sp.exists():
            rows.append(dict(instance_id=r.instance_id, excluded="snapshot_missing"))
            continue
        files = set(pd.read_parquet(sp, columns=["path"])["path"])
        patch = parse_patch(r.patch)
        patch_py = sorted({o for o, n, s in patch if o.endswith(".py") and s != "added"})
        added_py = sorted({n for o, n, s in patch if n.endswith(".py") and s == "added"})
        ef = sorted({e.split(":", 1)[0] for e in list(r.edit_functions)})
        gold = [f for f in ef if f in files]
        gold_patch = [f for f in patch_py if f in files]
        excluded = ""
        if not gold:
            excluded = "no_gold_at_base_commit"
        elif any(is_test_path(g) for g in gold):
            excluded = "gold_is_test_file"
        rows.append(
            dict(
                instance_id=r.instance_id,
                repo=r.repo,
                base_commit=r.base_commit,
                category=r.category,
                problem_statement=r.problem_statement,
                gold=gold,
                gold_patch=gold_patch,
                n_gold_missing=len(ef) - len(gold),
                n_added_py=len(added_py),
                n_py_files=len(files),
                excluded=excluded,
            )
        )
    inst = pd.DataFrame(rows)
    return assign_splits(inst)


def assign_splits(inst: pd.DataFrame) -> pd.DataFrame:
    """60/40 development/test split by repository, then 5 CV folds inside dev.

    The test split is sealed: it is not indexed, judged or evaluated for the draft.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    inst = inst.copy()
    inst["split"] = ""
    inst["fold"] = -1
    ok = inst["excluded"].fillna("") == ""
    sub = inst[ok]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = [te for _, te in outer.split(sub, sub["category"], sub["repo"])]
    test_idx = np.concatenate(parts[:2])
    dev_idx = np.concatenate(parts[2:])
    inst.loc[sub.index[test_idx], "split"] = "test"
    inst.loc[sub.index[dev_idx], "split"] = "dev"
    dev = inst[inst["split"] == "dev"]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    for k, (_, te) in enumerate(inner.split(dev, dev["category"], dev["repo"])):
        inst.loc[dev.index[te], "fold"] = k
    # Fixed 40-issue subset of the dev pool used only to choose the judge prompt.
    rng = np.random.default_rng(SEED + 2)
    inst["prompt_dev"] = False
    pick = rng.choice(dev.index.to_numpy(), size=min(40, len(dev)), replace=False)
    inst.loc[pick, "prompt_dev"] = True
    return inst


def load_instances(split: str = "dev") -> pd.DataFrame:
    inst = pd.read_parquet(DATA / "instances.parquet")
    if split == "all":
        return inst
    return inst[inst["split"] == split].reset_index(drop=True)


def require_stage1(split: str):
    """Test artifacts (index, views, judgments) may be built only after the
    stage-1 freeze of pipeline, prompts and models (STAGE1.md)."""
    if split == "test" and not (ROOT / "STAGE1.md").exists():
        raise SystemExit("The test split is sealed: the stage-1 freeze (STAGE1.md) comes first.")


def require_freeze(split: str):
    """The test split may be scored only after the stage-2 freeze (FREEZE.md)."""
    if split == "test" and not (ROOT / "FREEZE.md").exists():
        raise SystemExit("The test split is sealed: write FREEZE.md (scripts/00_freeze.py) before scoring it.")


_GOLD_FN = None


def load_gold_functions() -> dict:
    """instance_id -> list of gold "path:qualname" keys (Loc-Bench `edit_functions`)."""
    global _GOLD_FN
    if _GOLD_FN is None:
        df = load_locbench()
        _GOLD_FN = {i: sorted(set(e)) for i, e in zip(df["instance_id"], df["edit_functions"])}
    return _GOLD_FN
