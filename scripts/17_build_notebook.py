"""Write CARS_reproduce.ipynb (the notebook the graders run on free Google Colab).

  python3 scripts/17_build_notebook.py

The notebook only calls the project's own scripts, so what it reproduces is
what the slides report. Sections that need files which exist only after the
test run (FREEZE.md, release/episodes/test_*) check for them and say so.
"""
import os
import pathlib

import nbformat as nbf

ROOT = pathlib.Path(os.environ.get("CARS_ROOT", pathlib.Path(__file__).resolve().parents[1]))
ZIP = "20220913_huseyn_project.zip"
HEADLINE = "rank_read,rank_skim,cascade,cascade_all,gar,cars"
# the numerical libraries of the frozen environment (docs/pip_freeze_stage2.txt), pinned for the replays
FROZEN = dict(line.strip().split("==", 1) for line in (ROOT / "docs" / "pip_freeze_stage2.txt").read_text().splitlines() if "==" in line)
PINS = {k: FROZEN[k] for k in ("numpy", "scipy", "scikit-learn", "pandas")}
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# CARS: Coverage-Aware Repository Search under a Token Budget

AIC.30300 Introduction to Large Language Models, course project, Team 7
(Huseyn Ismayilov, Seongjae Lee, Jinjae Lee).

This notebook reproduces the results of the presentation on **free Google Colab**.

| Part | What it does | Needs | Time on free Colab |
|---|---|---|---|
| 1 | Sets up the project files and the library versions that produced the results | CPU | 1-2 min |
| 2 | Replays the policies on the cached judgments of all four LLM judges (development pool and held-out test split), re-scores the published reranker, and checks every number against the shipped results | CPU | 50-75 min |
| 3 | Stopping study (belief-based and LLM-based stop rules against a fixed budget) | CPU | 17-25 min |
| 4 | Tables and figures of the slides, then a summary of every check | CPU | 1 min |
| 5 | Live demo: a small code LLM judges three issues from scratch, CARS runs on its answers | **GPU (T4)** | about 8 min |

Measured on free Colab: about 70 minutes on a CPU runtime and 100 minutes on a T4 runtime (whose CPUs were slower) for Parts 1-4.

**GPU use.** Parts 1 to 4 need no GPU: the LLM judgments were computed once (Qwen2.5-Coder on RTX 3090s,
GPT-4.1-mini through the OpenAI API) and are shipped as a cache, because a policy comparison must replay all
policies on identical judgments. Part 5 runs an LLM live and needs the free T4 GPU
(Runtime → Change runtime type → T4 GPU). It is skipped automatically when no GPU is present.

**How to run.** Upload `""" + ZIP + """` to the Colab session storage (folder icon on the left → upload),
then Runtime → Run all. The last cell of Part 4 should print `30 of 30 comparisons are identical to the shipped results.`
""")

md("## 1. Setup")
code("""
# Packages Colab lacks; the project's indexing code and Part 5 need them.
!pip install -q bm25s==0.3.16 PyStemmer==3.1.0 ftfy==6.3.1

# The numerical libraries in the exact versions that produced the shipped results. Every replay is compared with the
# shipped numbers to the last digit, and Colab's own versions change over time: NumPy 2.4, for example, sums float32
# columns in a different order, which moves the fitted belief model slightly and changes some replays. These versions
# go into a separate folder that only the project's scripts use (Parts 2-4), so Colab itself stays unchanged and no
# runtime restart is needed.
import os
PINNED = "numpy==""" + PINS["numpy"] + """ scipy==""" + PINS["scipy"] + """ scikit-learn==""" + PINS["scikit-learn"] + """ pandas==""" + PINS["pandas"] + """"
PYLIB = os.path.abspath("cars_pylib")
if not os.path.exists(os.path.join(PYLIB, "INSTALLED")):
    !pip install -q --no-deps --only-binary=:all: --target "{PYLIB}" {PINNED} && touch "{PYLIB}/INSTALLED"
""")
code("""
import glob, json, os, subprocess, sys, time, zipfile

ZIP_NAME = \"""" + ZIP + """\"
PYLIB = globals().get("PYLIB") or os.path.abspath("cars_pylib")
if os.path.exists("cars/__init__.py"):                       # already inside the project folder
    ROOT = os.getcwd()
else:
    hits = [p for p in (ZIP_NAME, f"/content/{ZIP_NAME}", f"/content/drive/MyDrive/{ZIP_NAME}") if os.path.exists(p)]
    if not hits:
        try:
            from google.colab import files
            print(f"Please choose {ZIP_NAME}")
            files.upload()
            hits = [ZIP_NAME]
        except ImportError:
            raise SystemExit(f"Put {ZIP_NAME} next to this notebook, or start the notebook from the unzipped project folder.")
    target = os.path.abspath("cars_project")
    with zipfile.ZipFile(hits[0]) as z:
        z.extractall(target)
    inner = [d for d in glob.glob(os.path.join(target, "*")) if os.path.exists(os.path.join(d, "cars", "__init__.py"))]
    ROOT = inner[0] if inner else target
os.chdir(ROOT)
# the project's scripts (Parts 2-4) see the pinned libraries first; this notebook's own Python is left as it is
os.environ.update(CARS_ROOT=ROOT, PYTHONPATH=os.pathsep.join([PYLIB, ROOT]), JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1")
sys.path.insert(0, ROOT)
WORKERS = str(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2))
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?") if os.path.exists("/proc/cpuinfo") else "?"
print("project folder:", ROOT, "| CPU:", cpu, "| cores:", WORKERS)
print("packed judgment caches:", [os.path.basename(p) for p in sorted(glob.glob("release/episodes/*"))])
HAS_TEST = os.path.exists("FREEZE.md") and os.path.exists("release/episodes/test_fn.pkl.gz")
print("test split available:", HAS_TEST)
probe = subprocess.run([sys.executable, "-c", "import numpy, scipy, sklearn, pandas; "
                        "print(numpy.__version__, scipy.__version__, sklearn.__version__, pandas.__version__)"],
                       capture_output=True, text=True)
USED = dict(zip(["numpy", "scipy", "scikit-learn", "pandas"], probe.stdout.split()))
WANTED = dict(p.split("==") for p in \"""" + " ".join(f"{k}=={v}" for k, v in PINS.items()) + """\".split())
print("libraries of the replays:", ", ".join(f"{k} {v}" for k, v in USED.items()) or probe.stderr[-500:])
if USED != WANTED:
    print("WARNING: these are not the versions that produced the shipped results (" + ", ".join(f"{k} {v}" for k, v in WANTED.items())
          + "), so some replays may differ slightly. Re-run the first cell of this part, or see 'Reproducibility notes' in the README.")

CHECKS = {}          # compared file -> verdict, for every comparison with the shipped results (a re-run replaces it)

def run(*args):
    \"\"\"Run one of the project's scripts and show its last lines; a comparison with the shipped results is recorded in CHECKS.\"\"\"
    t0 = time.time()
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    out = [l for l in lines if l.strip() and "Warning" not in l and "warn" not in l]
    print("\\n".join(out[-12:]))
    verdict = [l for l in lines if l.startswith(("REPRODUCED", "DIFFERENT"))]
    if verdict:                      # a difference is reported at the end of Part 4 instead of stopping the notebook
        CHECKS[args[-1]] = verdict[-1]
    elif r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed")
    print(f"[{' '.join(args[:1])} done in {time.time() - t0:.0f}s]\\n")
""")
code("""
# The protocol tests: exact token accounting, hard budgets, no access to gold labels or unpaid judge scores.
!python -m pytest -q tests -p no:cacheprovider 2>&1 | tail -2
""")

md("""
## 2. Replay the policies on the cached judgments

Every policy is replayed on the same cached judgments with exact token accounting. Development numbers are
repository-grouped 5-fold cross-validation (the belief model of a fold is fitted on the other four); test numbers use
one belief fitted on all development issues. Each replay is written under a new name (`repro_...`) and compared with
the shipped result file; a difference of exactly zero is expected, because the replay is deterministic with the library
versions installed in Part 1. No LLM is called here: the answers of all four judges (Qwen2.5-Coder 1.5B, 3B and 7B, and
GPT-4.1-mini through the OpenAI API) were saved when they were computed and ship in `release/episodes/`, so no API key
is needed.

`CHECK = "slides"` replays every setting shown on the slides (all four judges, both splits) with the headline policies:
reads in rank order, outlines only, two fixed outline-then-read schedules, graph-adaptive reranking, CARS.
`CHECK = "quick"` replays only the confirmatory judge (Qwen2.5-Coder-7B) at function level (about 10 min here and 10 in Part 3).
`CHECK = "all"` adds the ablations and the remaining baselines (about three times longer).
""")
code("""
CHECK = "slides"          # "quick", "slides" or "all"
HEADLINE = \"""" + HEADLINE + """\"
extra = [] if CHECK == "all" else ["--policies", HEADLINE]
RUNS = [("fn", "qwen7b", "lexical"), ("fn", "qwen7b", "full")]                 # (level, judge, prior): lexical = weak, full = strong
if CHECK != "quick":
    RUNS += [("file", "qwen7b", "lexical"), ("file", "qwen7b", "full"),
             ("fn", "gpt41mini", "lexical"), ("fn", "gpt41mini", "full"),
             ("fn", "qwen3b", "lexical"), ("fn", "qwen3b", "full"), ("fn", "qwen1.5b", "lexical"), ("fn", "qwen1.5b", "full")]
SPLITS = ["dev", "test"] if HAS_TEST else ["dev"]

def replay(split, level, tag, prior):
    stem = f"{level}_{tag}_{prior}" + ("_test" if split == "test" else "")
    print(f"===== {'development pool' if split == 'dev' else 'test split'}, {level} level, judge {tag}, "
          f"{'weak' if prior == 'lexical' else 'strong'} prior")
    run("scripts/06_replay.py", "--packed", "--eval-split", split, "--level", level, "--tag", tag, "--features", prior,
        "--workers", WORKERS, "--out", "repro_" + stem, *extra)
    run("scripts/19_compare.py", f"results/curves_{stem}.parquet", f"results/curves_repro_{stem}.parquet")

for split in SPLITS:
    for level, tag, prior in RUNS:
        replay(split, level, tag, prior)
""")
code("""
# The published reranker SweRankLLM-Small (7.6B) and the hybrid: re-scored from its saved rankings (release/listwise_*.json.gz).
# Running the reranker itself needs about 100k prompt tokens per issue on a 24 GB GPU, which the free T4 cannot hold.
for split in SPLITS:
    print(f"===== reranker table, {'development pool' if split == 'dev' else 'test split'}")
    run("scripts/13_listwise.py", "score", "--split", split, "--packed", "--out", "repro")
    run("scripts/19c_compare_json.py", f"results/listwise_{split}.json", f"results/listwise_{split}_repro.json")
""")

md("""
## 3. Stopping study

The inspection order of an anytime policy does not depend on when it stops, so every stop rule is evaluated on the
same trajectories. Each rule is compared with a fixed budget that has the same mean spend; the difference is split
into the cost of giving issues unequal budgets (dispersion) and the gain from giving them to the right issues
(selection). The scores of the LLM stop critic are shipped (`results/critic_*.parquet`), since they need an LLM.
""")
code("""
import shutil
os.makedirs("results/shipped", exist_ok=True)          # keep the shipped stopping results to compare against
for p in glob.glob("results/stopping_*.json"):
    shutil.copy(p, "results/shipped/")

def critics_of(stem):
    names = {os.path.basename(p).split("_cars_", 1)[1].replace(".parquet", "") for p in glob.glob(f"results/critic_{stem}_cars_*.parquet")}
    return sorted(n for n in names if n.endswith("_a"))      # prompt variant a is the one chosen on the 40 prompt-development issues

# judge Qwen2.5-Coder-7B (critics: Qwen 7B and GPT-4.1-mini); with CHECK != "quick" also GPT-4.1-mini as judge and critic
STOP_RUNS = [("fn", "qwen7b", "lexical"), ("fn", "qwen7b", "full")]
if CHECK != "quick":
    STOP_RUNS += [("fn", "gpt41mini", "lexical"), ("fn", "gpt41mini", "full")]
if CHECK == "all":
    STOP_RUNS += [("file", "qwen7b", "lexical"), ("file", "qwen7b", "full")]
for level, tag, prior in STOP_RUNS:
    stem = f"{level}_{tag}_{prior}"
    print(f"===== {level} level, judge {tag}, {'weak' if prior == 'lexical' else 'strong'} prior: development pool (cross-validated)")
    run("scripts/11_trajectories.py", "--packed", "--level", level, "--tag", tag, "--features", prior, "--workers", WORKERS)
    cr = critics_of(stem)
    run("scripts/12_stop_eval.py", "--stem", stem, "--policy", "cars", *(["--critics", ",".join(cr)] if cr else []))
    run("scripts/19b_compare_stopping.py", f"results/shipped/stopping_{stem}_cars.json", f"results/stopping_{stem}_cars.json")
    if HAS_TEST:
        print(f"===== {level} level, judge {tag}, {'weak' if prior == 'lexical' else 'strong'} prior: rules chosen on development, "
              "applied to the test split")
        run("scripts/11_trajectories.py", "--packed", "--eval-split", "test", "--level", level, "--tag", tag, "--features", prior,
            "--workers", WORKERS)
        cr = [c for c in cr if c in critics_of(stem + "_test")]
        run("scripts/12_stop_eval.py", "--stem", stem, "--eval-stem", stem + "_test", "--policy", "cars", *(["--critics", ",".join(cr)] if cr else []))
        run("scripts/19b_compare_stopping.py", f"results/shipped/stopping_{stem}_test_cars.json", f"results/stopping_{stem}_test_cars.json")
""")

md("""
## 4. Tables and figures of the slides

`scripts/22_results_tables.py` writes every reported number (development and test side by side) from the result files;
`scripts/24_test_readout.py` reads each contrast of the pre-registered test plan (`docs/test_plan.md`) with its rules
(confirmed / about zero as expected / not confirmed); `scripts/21_final_figures.py` draws the charts of the slides.
""")
code("""
from IPython.display import Image, Markdown, display
run("scripts/22_results_tables.py")
display(Markdown(open("docs/results.md").read()))
if HAS_TEST:
    run("scripts/24_test_readout.py")
    display(Markdown(open("docs/test_readout.md").read()))
""")
code("""
run("scripts/21_final_figures.py")
if HAS_TEST:
    run("scripts/21_final_figures.py", "--split", "test")
for p in sorted(glob.glob("figures/final_*.png")):
    print(p); display(Image(p, width=820))
""")
code("""
# Summary of every comparison with the shipped results in Parts 2 and 3. With CHECK = "slides" there are 30:
# 20 replays (10 settings x 2 splits), 2 reranker tables and 8 stopping studies (4 settings x 2 splits).
same = [f for f, v in CHECKS.items() if v.startswith("REPRODUCED")]
print(f"{len(same)} of {len(CHECKS)} comparisons are identical to the shipped results.")
for name, verdict in CHECKS.items():
    if not verdict.startswith("REPRODUCED"):
        print("  differs:", name, "-", verdict)
""")

md("""
## 5. Live demo on the GPU: judge three issues from scratch

A small open code LLM (Qwen2.5-Coder-3B, about 6 GB, fits the free T4 in half precision) reads the outlines and
function bodies of three development issues and answers Yes/No for each. Its fresh answers are compared with the
cached answers of the same model, and CARS is run on them. This cell is skipped when the runtime has no GPU.
""")
code("""
import torch
if not torch.cuda.is_available():
    print("No GPU in this runtime: skipping the live demo (Runtime -> Change runtime type -> T4 GPU to run it).")
elif not glob.glob("release/demo/*.json"):
    print("No demo issues in this package.")
else:
    import numpy as np
    from cars import demo, env, policies
    from cars import eval as ev
    from cars.belief import Belief
    MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
    eps, meta = env.load_packed("dev", "fn", "qwen3b")
    by_id = {e.instance_id: e for e in eps}
    demo_ids = [os.path.basename(p)[:-5] for p in sorted(glob.glob("release/demo/*.json"))]
    belief = Belief("fn", "lexical", use_struct=True, seed=0).fit([e for e in eps if e.instance_id not in demo_ids])
    for iid in demo_ids:
        d = demo.load(iid)
        t0 = time.time()
        live = demo.judge_live(MODEL, d)
        ep = by_id[iid]
        fresh = demo.with_live_scores(ep, live)
        ok = np.isfinite(ep.robs)
        r = np.corrcoef(ep.robs[ok], fresh.robs[ok])[0, 1]
        actions = ev.run_policy(fresh, policies.cars, belief, belief, max_budget=16000)
        tr = ev.evaluate_actions(fresh, actions, belief)
        print(f"\\n{iid}: {len(d['outlines'])} outlines + {len(d['functions'])} functions judged live in {time.time() - t0:.0f}s; "
              f"correlation with the cached scores {r:.3f}, max |difference| {np.abs(ep.robs[ok] - fresh.robs[ok]).max():.2f} log-odds")
        print(f"  CARS with a 16k-token budget: {len(actions)} inspections, {tr['spent'].iloc[-1]:.0f} tokens; reciprocal rank of the gold function "
              f"{tr['b_mrr'].iloc[0]:.2f} (prior) -> {tr['b_mrr'].iloc[-1]:.2f}")
        for k, (name, p, gold) in enumerate(demo.final_ranking(fresh, actions, belief), 1):
            print(f"   {k}. {'GOLD ' if gold else '     '}{p:.2f}  {name}")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = ROOT / "CARS_reproduce.ipynb"
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
