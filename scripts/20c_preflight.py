"""Checks, before the stage-2 freeze, that every input of the test run exists for every test issue.

  python3 scripts/20c_preflight.py

Counts files only: no score, prediction or label of the test split is read.
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CARS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from cars import data, listwise  # noqa: E402

ids = data.load_instances("test")["instance_id"].tolist()
D = ROOT / "data"
checks = {
    "file views": [D / "views" / f"{i}.parquet" for i in ids],
    "function views": [D / "fn" / f"{i}.parquet" for i in ids],
    "Qwen-7B file judgments": [D / "judge" / "qwen7b" / "yesno" / f"{i}.parquet" for i in ids],
}
for tag in ("qwen7b", "qwen3b", "qwen1.5b", "gpt41mini"):
    checks[f"{tag} function judgments"] = [D / "judge_fn" / tag / f"{i}.parquet" for i in ids]
for tag in ("qwen3b", "qwen1.5b", "gpt41mini"):
    checks[f"{tag} outline judgments"] = [D / "judge" / tag / "yesno" / f"{i}.parquet" for i in ids]
for src, tops in (("dense", (10, 20, 50, 100)), ("prior_lexical", (10, 20, 50, 100)), ("prior_full", (10, 20, 50, 100)),
                  ("cars_lexical_4000", (10,)), ("cars_lexical_8000", (10,)), ("cars_full_4000", (10,)), ("cars_full_8000", (10,))):
    checks[f"reranker candidates {src}"] = [listwise.cand_path(i, src) for i in ids]
    for t in tops:
        checks[f"reranker {src} top {t}"] = [listwise.result_path(t, i, src) for i in ids]
ok = True
for name, paths in checks.items():
    n = sum(p.exists() for p in paths)
    ok &= n == len(ids)
    print(f"{'ok  ' if n == len(ids) else 'MISSING'} {name:40s} {n}/{len(ids)}")
print("all inputs present" if ok else "inputs missing: do not freeze yet")
sys.exit(0 if ok else 1)
