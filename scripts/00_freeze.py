"""Freeze manifests for the sealed test split.

  python3 scripts/00_freeze.py --stage 1    # STAGE1.md: pipeline, prompts, models. Test artifacts may then be BUILT
                                            # (index, views, judgments), never scored.
  python3 scripts/00_freeze.py --stage 2    # FREEZE.md: beliefs, policies, stop rules, analyses. The test split may then
                                            # be SCORED, once, by scripts/20_test_run.sh.

Both refuse to run on a dirty working tree: the manifest names a commit, and
that commit must contain exactly the code that is frozen. Run inside the
container (it needs git and the project's Python packages).
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("CARS_ROOT", pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def sha(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def text_sha(s, n=16):
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def snapshots():
    hub = ROOT / ".runtime" / "hf" / "hub"
    out = {}
    for d in sorted(hub.glob("models--*")):
        snaps = sorted(p.name for p in (d / "snapshots").glob("*"))
        out[d.name.replace("models--", "").replace("--", "/")] = snaps[-1] if snaps else "?"
    return out


def common(stage):
    dirty = sh("git", "status", "--porcelain", "--", "cars", "scripts", "tests", "requirements.txt")
    if dirty:
        raise SystemExit("working tree is not clean; commit first:\n" + dirty)
    import pandas as pd

    inst = pd.read_parquet(ROOT / "data" / "instances.parquet")
    ids = {s: sorted(inst.loc[inst["split"] == s, "instance_id"]) for s in ("dev", "test")}
    return [
        f"# Stage-{stage} freeze", "",
        f"- Written: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Commit: `{sh('git', 'rev-parse', 'HEAD')}` ({sh('git', 'log', '-1', '--format=%s')})",
        f"- Split: {len(ids['dev'])} development issues (ids sha256 `{text_sha(chr(10).join(ids['dev']))}`), "
        f"{len(ids['test'])} test issues (ids sha256 `{text_sha(chr(10).join(ids['test']))}`); "
        f"`data/instances.parquet` sha256 `{sha(ROOT / 'data' / 'instances.parquet')}`",
        f"- Code: " + ", ".join(f"`{p.relative_to(ROOT)}` `{sha(p, 10)}`" for p in sorted((ROOT / 'cars').glob('*.py'))),
    ]


def stage1():
    from cars import critic, fnlevel, judge_api, listwise, views

    lines = common(1) + [
        "", "## What is frozen",
        "Everything that determines which candidates exist and what the models are asked: indexing, pools, views, prompts, "
        "judge models. After this point the test split may be indexed and judged. Nothing computed from test gold labels "
        "may be looked at until the stage-2 freeze.",
        "", "## Prompts (sha256 of the exact strings)",
        f"- Judge system message `{text_sha(views.SYSTEM)}`; file question `{text_sha(views.QUESTION['yesno'])}`; "
        f"function question `{text_sha(fnlevel.FN_QUESTION)}`",
        f"- Stop critic questions: a `{text_sha(critic.QUESTIONS['a'])}`, b `{text_sha(critic.QUESTIONS['b'])}`",
        f"- Listwise baseline: system `{text_sha(listwise.SYSTEM)}`, prefix `{text_sha(listwise.PREFIX)}`, post `{text_sha(listwise.POST)}`; "
        f"top {100}, window {listwise.WINDOW}, step {listwise.STEP}, {listwise.MAX_DOC_TOKENS} tokens per function",
        "", "## Models",
        "- Local snapshots: " + "; ".join(f"`{k}` @ `{v[:12]}`" for k, v in snapshots().items()),
        "- API judge: `gpt-4.1-mini` (served as `gpt-4.1-mini-2025-04-14`), one output token, top-20 log-probabilities, temperature 0. "
        f"Function level only (file outlines + function bodies). Spend cap ${judge_api.CAP_USD}.",
        "", "## Pool and view parameters",
        f"- Issue text: {views.ISSUE_MAX_TOKENS} tokens (head and tail); outline up to {views.SKIM_MAX_TOKENS} tokens; file excerpt up to "
        f"{views.READ_MAX_TOKENS}; function body up to {fnlevel.READ_MAX_TOKENS}.",
        "- File pool: top-50 BM25, top-50 dense, files named in the issue, import and same-directory neighbours of the fused "
        "top 30, capped at 300. Function pool: top-80 dense, top-40 BM25, functions named in the issue, same-file siblings, capped at 240.",
        "", "## Environment",
        f"- `pip freeze` saved to `docs/pip_freeze_stage1.txt` (sha256 `{pip_freeze(1)}`)",
    ]
    (ROOT / "STAGE1.md").write_text("\n".join(lines) + "\n")
    print((ROOT / "STAGE1.md").read_text())


def pip_freeze(stage):
    out = sh(sys.executable, "-m", "pip", "freeze")
    p = ROOT / "docs" / f"pip_freeze_stage{stage}.txt"
    p.parent.mkdir(exist_ok=True)
    p.write_text(out + "\n")
    return text_sha(out)


def stage2(notes: str):
    if not (ROOT / "STAGE1.md").exists():
        raise SystemExit("stage 1 comes first")
    from cars import eval as ev
    from cars import stopping

    res = ROOT / "results"
    rankers = {}
    for p in sorted(res.glob("summary_*.json")):
        if "_test" in p.name:
            raise SystemExit(f"{p.name} exists: the test split must not have been scored before the freeze")
        rankers[p.stem.replace("summary_", "")] = json.loads(p.read_text()).get("baseline_ranker", {})
    replay = (ROOT / "scripts" / "06_replay.py").read_text()
    pol = replay[replay.index("POLICIES = {"): replay.index("G = {}")].strip()
    lines = common(2) + [
        "", "## What is frozen",
        "The belief model, every policy and its parameters, the stopping rules and how their parameters are chosen, the list "
        "of analyses below, and the script that runs them. The test split is scored once by `scripts/20_test_run.sh` "
        f"(sha256 `{sha(ROOT / 'scripts' / '20_test_run.sh')}`); its console output is kept in `logs/20_test_run.log`. "
        "Nothing is changed afterwards; development and test numbers are reported side by side.",
        "", "## Fitting on the test run",
        "- Belief models (`full`, `nostruct`, `norel`): one fit on all 312 development issues, seed 0, 12 random inspection states per issue.",
        "- Each baseline is scored with the ranker (belief or judge-sort) that was better for it on the development pool: "
        + "; ".join(f"{k}: {v}" for k, v in rankers.items() if v),
        "- Stopping rules: parameters are chosen on the cross-fitted development traces for each target mean budget "
        f"{list(stopping.TARGETS)} and each token price {list(stopping.LAMBDAS)}, then applied to the test traces.",
        "", "## Policies", "```python", pol, "```",
        "", "## Evaluation",
        f"- Budgets: {len(ev.BUDGETS)} log-spaced hard budgets from {int(ev.BUDGETS[0])} to {int(ev.BUDGETS[-1])} tokens; "
        "anytime score = mean over budgets of at least 1,000 tokens. Main metric MRR; also Hit@1, Acc@5, Acc@10, Recall@10.",
        "- Uncertainty: paired bootstrap that resamples repositories (5,000 resamples for replays, 2,000 for stopping), seed 0.",
        f"- Stopping: caps {len(stopping.CAPS)} values up to {int(stopping.CAPS[-1])}; checkpoints {list(stopping.CHECKPOINTS)}; "
        "matched comparison against a mix of the two adjacent fixed budgets with the same mean spend; "
        "dispersion control with 200 permutations.",
        "", "## Analyses and primary contrasts", notes.strip(),
        "", "## Environment",
        f"- `pip freeze` saved to `docs/pip_freeze_stage2.txt` (sha256 `{pip_freeze(2)}`)",
    ]
    (ROOT / "FREEZE.md").write_text("\n".join(lines) + "\n")
    print((ROOT / "FREEZE.md").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--notes", default="docs/test_plan.md", help="stage 2: markdown file with the analyses and primary contrasts")
    a = ap.parse_args()
    if a.stage == 1:
        stage1()
    else:
        stage2((ROOT / a.notes).read_text())
