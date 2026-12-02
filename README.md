# CARS: Coverage-Aware Repository Search under a Token Budget

AIC.30300 Introduction to Large Language Models, final project, Team 7:
Huseyn Ismayilov, Seongjae Lee, Jinjae Lee.

Slides: `20220913_huseyn_project.pdf` (submitted separately). Everything in this
repository is the code and data behind them.

## Reproducing the results on Google Colab (free tier)

The steps below use the project archive `20220913_huseyn_project.zip`. To make it from a
clone of this repository, run `python3 scripts/18_build_zip.py` (Python standard library
only); it writes `dist/20220913_huseyn_project.zip`.

1. Open `CARS_reproduce.ipynb` in Google Colab (File → Upload notebook).
2. Upload `20220913_huseyn_project.zip` (unchanged) to the session
   storage: folder icon on the left → upload. The first cells find and unpack it.
3. Runtime → Run all. Nothing needs to be changed, and no API key is needed.

The last cell of Part 4 prints `30 of 30 comparisons are identical to the shipped
results.` (20 replays, 2 reranker tables, 8 stopping studies). A comparison that
differs is listed there with the size of the difference, and the notebook keeps
going instead of stopping at it.

| Part | What it does | Hardware | Time on free Colab |
|---|---|---|---|
| 1 | Installs what Colab lacks and the library versions that produced the results, unpacks the project, runs the protocol tests | CPU | 1–2 min |
| 2 | Replays the policies on the saved answers of all four LLM judges, for the development pool and the held-out test split, re-scores the published reranker from its saved rankings, and checks every number against the shipped result files (`REPRODUCED: identical`) | CPU | 50–75 min |
| 3 | Stopping study: belief-based and LLM-based stop rules against a fixed budget | CPU | 17–25 min |
| 4 | All result tables (`docs/results.md`), the reading of the pre-registered test contrasts (`docs/test_readout.md`), the charts of the slides and the summary of every comparison | CPU | about 1 min |
| 5 | Live demo: Qwen2.5-Coder-3B judges three issues from scratch on the GPU, CARS runs on its fresh answers | **T4 GPU** | about 8 min |

Two of us ran the notebook on free Colab with NumPy 2.1.3 on December 1, 2026:
Parts 1–4 took about 70 minutes on a CPU runtime and 100 minutes on a T4
runtime (its CPUs were slower), and all 30 comparisons were identical. This
version of the notebook was then tested from a clean extraction in the Colab
runtime image with NumPy 2.4.6 as its default, on 2 CPU cores: 30 of 30
identical in 68 minutes, peak memory 1.3 GB (free Colab has about 12 GB). For a
shorter check, set `CHECK = "quick"` in Part 2: it replays only the confirmatory
judge (Qwen2.5-Coder-7B, function level) and takes about 10 + 10 minutes.

**Library versions.** The replays are compared with the shipped results to the
last digit, so the notebook runs the project's scripts on the library versions
that produced them: numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1 and pandas
2.2.3 (all versions: `docs/pip_freeze_stage2.txt`). It installs them into a
separate folder (`cars_pylib`) that only the scripts see, so Colab's own
packages stay as they are and no runtime restart is needed. Without this step
the check fails on today's Colab. Its default NumPy (2.4.6 in December 2026)
sums float32 columns in a different order. The belief model standardizes its
float32 features with such sums, so its prior and fitted weights shift by about
1e-6, and wherever two candidates are nearly tied their order can flip: in the
random training states the fit draws, in the inspection order and in the final
ranking. With NumPy 2.4.6, 21 of the 30 comparisons differ (15 of 20 replays,
6 of 8 stopping studies): reported MRR values move by up to 0.8 points, anytime
MRR by up to 0.4, the CARS-minus-schedule contrasts by up to 0.24 and the
stop-rule results by up to 0.7. With the pinned versions all 30 comparisons are
identical, also when we emulate a CPU without AVX-512 (NumPy's AVX-512 code
paths switched off, OpenBLAS forced to its Haswell kernels), so the check does
not depend on whether Colab assigns a CPU with or without AVX-512.

**What is reproduced, and from what.** The notebook recomputes every reported
number from the stored LLM answers: the belief models (refitted for every
fold), all policies and baselines, the stop rules, the bootstrap intervals, the
tables and the charts. The LLM answers themselves are the inputs. They were
computed once and ship in `release/episodes/`, because a fair comparison replays
every policy on the same answers, re-judging all 559 issues takes about a
GPU-day on 24 GB GPUs, and the GPT-4.1-mini answers need a paid API key; free
Colab offers neither. That the stored answers are what the model produces is
checked in Part 5, which re-runs the Qwen2.5-Coder-3B judge live on three
issues: on a Colab T4 its scores correlate 0.999 to 1.000 with the stored ones
(largest difference 0.02 log-odds). Every script that produced the stored
answers is included; see "Rebuilding everything from scratch".

**GPU use.** Parts 1 to 4 use no GPU. Part 5 uses the free T4 GPU
(Runtime → Change runtime type → T4 GPU) and is skipped automatically without
one. Producing the judgments in the first place did use GPUs: the Qwen2.5-Coder
judges (1.5B, 3B, 7B), the dense retriever and the SweRankLLM reranker ran on
NVIDIA RTX 3090s (24 GB), and GPT-4.1-mini ran through the OpenAI API with the
course's credits.

**Dataset.** Loc-Bench_V1, public on Hugging Face:
<https://huggingface.co/datasets/czlll/Loc-Bench_V1> (560 GitHub issues from 165
Python repositories; one issue has no gold function at its base commit and is
excluded). The archive contains the split (`data/instances.parquet`) and the
packed judgments; the repository snapshots are downloaded from GitHub by
`scripts/01_prepare_data.py` only when the pipeline is rebuilt from scratch.

## The question

Given a repository snapshot and a GitHub issue, find the functions (or files)
that the fix edits. A retriever ranks candidates for free; an LLM judge can
inspect candidates, but every inspection costs tokens. With a budget of B tokens
per issue: **which inspections should be bought, and when should the search
stop?**

## Method

- **Free prior.** A logistic model over zero-token features (BM25, a dense
  retriever, paths and names mentioned in the issue) gives every candidate a
  probability. *Weak prior* = lexical features only; *strong prior* = plus the
  dense retriever SweRankEmbed-Small.
- **Evidence.** A pointwise zero-shot LLM judge answers Yes/No for one prompt;
  the score is the log-odds of Yes against No. Two kinds of prompt: the
  **outline** of a file (signatures and first docstring lines; it covers every
  candidate function in that file) and a **read** of one candidate (a function
  body, or an issue-focused file excerpt at file level). Cost = prompt tokens + 1.
- **Belief.** Each judge score adds a binned log-likelihood ratio, fitted on
  training repositories only, to the candidate's log-odds. The score is also
  compared with the other scores bought for the same issue, because the
  zero-shot judge is lenient on some issues and strict on others. Structural
  terms let a confirmed hit raise the other functions of its file and class.
- **Controller (CARS).** At every step, buy the inspection with the largest
  expected absolute change of the beliefs it covers, divided by its token cost.
  The belief model and the controller were fixed on November 13, before the
  work for the final presentation started.
- **Stopping.** Belief-based rules (stop when the top probability reaches a
  threshold; set each issue's budget from a fitted score) and LLM-based rules
  (stop at the judge's first Yes; ask an LLM stop critic at checkpoints whether
  the top candidate is right, with its prompt tokens charged), each compared
  with a fixed budget of the same mean spend.
- **Baselines.** On the same judgments and the same belief: reads in rank order
  (pointwise reranking), outlines only, outline the files of the top M
  candidates then read (M = 5, 10, 20, 40), outline everything then read,
  graph-adaptive reranking.
  **State of the art:** SweRankLLM-Small, a listwise reranker fine-tuned from
  Qwen2.5-Coder-7B (sliding window of 10, step 5, top 10 to 100), re-implemented
  with the official prompt and settings.

## Evaluation protocol

- **Split by repository:** 312 development issues (99 repositories; 5-fold
  cross-validation, every belief and stop rule fitted on the other folds) and
  247 test issues (66 repositories).
- **Sealed test split, two-stage freeze.** `STAGE1.md` fixed the pipeline,
  prompts and models before the test issues were indexed and judged (without
  looking at any score). `FREEZE.md` fixed the beliefs, policies, stop rules,
  analyses and the scoring script, with the expected development values
  (`docs/test_plan.md`), before the test split was scored **once** by
  `scripts/20_test_run.sh`. That script was first rehearsed end to end with a
  development fold in the role of the test split.
- **Leakage controls.** Models see only the issue text. Policies act through a
  `Session` that reveals a judge score only after its tokens have been charged
  and that holds no gold labels (`tests/`).
- **Metrics.** MRR of the first gold candidate (main), Hit@1, Acc@5/10 (all gold
  within the top k), Recall@10. "Anytime" = mean MRR over 29 log-spaced hard
  budgets from 1k to 64k tokens. 95% intervals: paired bootstrap that resamples
  repositories.

## Results

**Test split, read with the pre-registered rules.** `docs/test_readout.md`
(generated by `scripts/24_test_readout.py`) takes every contrast of
`docs/test_plan.md` and applies the reading rules fixed there before scoring:
26 confirmed, 29 about zero as expected, 23 not confirmed, 17 without a stated
expectation. In short:

- Confirmed: outlines beat reads per token at file level (C1: dev +6.1, test
  +2.5 MRR points); at function level with the weak prior, CARS beats every
  fixed schedule with the GPT-4.1-mini judge, and beats outlines only and
  outline-everything-then-read with the Qwen-7B judge (C2, J2); the gain from
  reading grows with judge strength (J1); belief-based stop rules only match a
  fixed budget (S1); the free LLM critic would gain on the weak prior (S1).
- Not confirmed: with the Qwen-7B judge, CARS against reads in rank order (+0.9
  [−0.9, +2.2]) and against outlining the files of the top 20 candidates (+0.5
  [−0.2, +1.0]); the pre-declared hybrid with a 4k-token CARS stage against the
  reranker alone (+1.7 [−0.3, +3.3]; with 8k tokens +3.5 [+1.0, +5.8]); the
  stop-rule results that depend on the setting (a charged critic gains on the
  weak prior of the test split, +1.8 [+0.4, +3.3] for GPT-4.1-mini, but on the
  strong prior of the development pool); and on the strong prior CARS is 1.3 to
  2.3 points better than three of the four fixed schedules, where a tie was
  expected (C3).

The tables below are generated by `scripts/22_results_tables.py` from the files
in `results/` (the same files the slides read); `docs/results.md` holds the same
tables.

<!-- results:start -->
All numbers are MRR in percent (differences in MRR points) unless stated otherwise. "dev" is the development pool (312 issues, 99 repositories, 5-fold cross-validation by repository); "test" is the held-out split (247 issues, 66 repositories), scored once after the analysis was frozen (`FREEZE.md`). Intervals are 95% paired bootstrap intervals over repositories. "Anytime" is the mean over the hard budgets from 1k to 64k judge tokens per issue.

#### 1. Policies with the Qwen2.5-Coder-7B judge: anytime MRR / MRR at 64k tokens

| Function level | weak prior, dev | weak prior, test | strong prior, dev | strong prior, test |
|---|---:|---:|---:|---:|
| First stage only (0 tokens) | 39.8 | 47.2 | 60.0 | 59.9 |
| Reads only, rank order (pointwise rerank) | 47.9 / 53.4 | 57.7 / 62.9 | 61.8 / 62.3 | 63.5 / 65.0 |
| Outlines only, rank order | 48.4 / 50.6 | 54.6 / 56.1 | 60.8 / 60.7 | 62.6 / 63.0 |
| Outline the files of the top 20 candidates, then read | 51.7 / 56.5 | 58.1 / 63.1 | 62.1 / 62.9 | 64.8 / 66.9 |
| Outline everything, then read | 50.9 / 59.7 | 56.7 / 64.3 | 61.5 / 63.4 | 63.6 / 66.9 |
| Graph-adaptive reranking | 47.7 / 53.3 | 57.7 / 62.8 | 61.7 / 62.3 | 63.4 / 64.8 |
| **CARS** | 52.8 / 59.8 | 58.6 / 64.3 | 62.1 / 63.3 | 64.9 / 66.9 |

| File level | weak prior, dev | weak prior, test | strong prior, dev | strong prior, test |
|---|---:|---:|---:|---:|
| First stage only (0 tokens) | 56.9 | 60.7 | 77.7 | 74.7 |
| Reads only, rank order (pointwise rerank) | 63.7 / 69.6 | 68.1 / 73.0 | 79.6 / 80.4 | 77.0 / 78.5 |
| Outlines only, rank order | 69.8 / 74.9 | 70.7 / 74.5 | 80.5 / 81.0 | 78.5 / 79.1 |
| Outline the files of the top 20 candidates, then read | 69.6 / 74.8 | 71.2 / 76.5 | 80.7 / 81.5 | 78.8 / 80.2 |
| Outline everything, then read | 69.7 / 74.9 | 70.9 / 76.0 | 80.5 / 81.3 | 78.6 / 79.4 |
| Graph-adaptive reranking | 63.3 / 69.4 | 67.7 / 72.1 | 79.6 / 80.4 | 76.9 / 78.1 |
| **CARS** | 69.7 / 76.1 | 71.5 / 77.6 | 80.7 / 81.4 | 78.8 / 80.4 |

Other metrics after 64k judge tokens, function level (Hit@1 / Acc@5 / Acc@10; Acc@k = every gold function within the top k):

| Function level | weak prior, dev | weak prior, test | strong prior, dev | strong prior, test |
|---|---:|---:|---:|---:|
| First stage only (0 tokens) | 29.8 / 33.3 / 48.1 | 35.6 / 40.9 / 50.6 | 49.7 / 53.2 / 64.7 | 50.6 / 49.0 / 59.9 |
| Reads only, rank order (pointwise rerank) | 42.3 / 48.7 / 59.0 | 54.3 / 52.2 / 59.1 | 52.2 / 57.4 / 67.0 | 56.3 / 54.7 / 63.2 |
| Outlines only, rank order | 37.5 / 50.0 / 60.9 | 45.3 / 46.6 / 58.7 | 50.0 / 55.8 / 66.3 | 54.3 / 51.0 / 63.6 |
| Outline the files of the top 20 candidates, then read | 44.9 / 53.5 / 61.2 | 53.4 / 55.5 / 61.9 | 53.5 / 58.0 / 67.6 | 58.7 / 55.5 / 64.0 |
| Outline everything, then read | 48.4 / 56.1 / 65.4 | 54.3 / 57.5 / 62.8 | 54.2 / 57.7 / 67.9 | 58.7 / 55.5 / 64.0 |
| Graph-adaptive reranking | 42.0 / 48.7 / 58.7 | 54.3 / 52.2 / 58.7 | 52.2 / 57.4 / 67.0 | 55.9 / 54.7 / 63.2 |
| **CARS** | 48.7 / 56.1 / 65.1 | 54.3 / 57.1 / 62.8 | 54.2 / 57.7 / 67.9 | 58.7 / 55.5 / 64.0 |

#### 2. CARS minus each fixed schedule (anytime MRR, paired)

| Qwen2.5-Coder-7B judge | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test | files, weak prior, dev | files, weak prior, test | files, strong prior, dev | files, strong prior, test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CARS − reads only, rank order (pointwise rerank) | +4.9 [+2.0, +7.9] | +0.9 [−0.9, +2.2] | +0.3 [−0.5, +1.1] | +1.4 [+0.3, +2.5] | +6.0 [+3.8, +8.0] | +3.3 [+2.0, +4.6] | +1.1 [+0.2, +2.0] | +1.9 [+0.5, +3.3] |
| CARS − outlines only, rank order | +4.5 [+3.2, +6.0] | +4.0 [+2.0, +5.7] | +1.3 [+0.4, +2.2] | +2.3 [+0.9, +3.8] | −0.1 [−1.4, +1.1] | +0.8 [−0.7, +2.0] | +0.2 [−0.4, +0.8] | +0.4 [−0.5, +1.4] |
| CARS − outline the files of the top 20 candidates, then read | +1.1 [+0.1, +2.4] | +0.5 [−0.2, +1.0] | −0.0 [−0.3, +0.3] | +0.1 [−0.1, +0.4] | +0.2 [−0.5, +0.7] | +0.2 [−0.4, +0.8] | +0.0 [−0.2, +0.3] | −0.0 [−0.4, +0.4] |
| CARS − outline everything, then read | +2.0 [+1.2, +2.8] | +1.9 [+0.9, +2.7] | +0.6 [+0.1, +1.1] | +1.3 [+0.4, +2.3] | −0.0 [−1.1, +0.9] | +0.6 [−0.8, +1.6] | +0.2 [−0.2, +0.6] | +0.2 [−0.5, +1.1] |
| CARS − outline the files of the top 5 candidates, then read | +3.2 [+1.4, +5.1] | +1.1 [−0.2, +2.5] | −0.2 [−0.7, +0.3] | +0.4 [+0.0, +0.8] | +2.1 [+0.8, +3.4] | +0.5 [−0.4, +1.4] | +0.1 [−0.2, +0.4] | +0.1 [−0.2, +0.4] |
| CARS − outline the files of the top 10 candidates, then read | +2.0 [+0.4, +3.8] | +0.1 [−0.7, +0.8] | −0.2 [−0.5, +0.0] | +0.1 [−0.2, +0.4] | +0.5 [−0.2, +1.3] | +0.2 [−0.3, +0.8] | −0.0 [−0.2, +0.2] | −0.1 [−0.4, +0.2] |
| CARS − outline the files of the top 40 candidates, then read | +1.0 [+0.3, +1.7] | +1.0 [+0.3, +1.7] | −0.0 [−0.3, +0.2] | +0.4 [−0.0, +0.8] | −0.0 [−0.8, +0.7] | +0.3 [−0.6, +1.0] | +0.1 [−0.2, +0.4] | +0.1 [−0.5, +0.7] |
| CARS − graph-adaptive reranking | +5.1 [+2.3, +7.9] | +0.9 [−0.8, +2.3] | +0.3 [−0.5, +1.2] | +1.5 [+0.3, +2.6] | +6.4 [+4.1, +8.5] | +3.7 [+2.2, +5.1] | +1.1 [+0.2, +2.0] | +1.9 [+0.5, +3.3] |

| GPT-4.1-mini judge | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test |
|---|---:|---:|---:|---:|
| CARS − reads only, rank order (pointwise rerank) | +4.7 [+2.0, +7.8] | +3.3 [+1.6, +4.8] | −0.1 [−0.9, +0.9] | +1.2 [+0.2, +2.1] |
| CARS − outlines only, rank order | +6.8 [+4.6, +8.8] | +6.3 [+3.9, +8.7] | +3.6 [+2.1, +5.1] | +3.9 [+2.2, +5.7] |
| CARS − outline the files of the top 20 candidates, then read | +2.3 [+1.1, +3.7] | +1.4 [+0.5, +2.3] | +0.3 [−0.1, +0.7] | +0.3 [−0.1, +0.7] |
| CARS − outline everything, then read | +3.6 [+2.4, +4.7] | +3.2 [+1.8, +4.6] | +2.0 [+1.1, +2.8] | +1.9 [+0.8, +3.0] |
| CARS − outline the files of the top 5 candidates, then read | +3.1 [+1.3, +5.0] | +2.1 [+0.7, +3.6] | +0.0 [−0.4, +0.5] | +0.9 [+0.3, +1.6] |
| CARS − outline the files of the top 10 candidates, then read | +2.2 [+0.7, +4.0] | +1.3 [+0.5, +2.1] | −0.1 [−0.4, +0.3] | +0.1 [−0.3, +0.6] |
| CARS − outline the files of the top 40 candidates, then read | +2.3 [+1.3, +3.1] | +1.8 [+0.9, +2.6] | +0.7 [+0.2, +1.1] | +0.7 [+0.2, +1.3] |
| CARS − graph-adaptive reranking | +4.6 [+1.4, +8.3] | +3.9 [+1.5, +5.8] | −0.2 [−1.0, +0.8] | +1.3 [+0.3, +2.2] |

#### 3. Evidence type and ablations (Qwen2.5-Coder-7B judge, anytime MRR, paired)

| Contrast | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test | files, weak prior, dev | files, weak prior, test | files, strong prior, dev | files, strong prior, test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Outlines only − reads only | +0.5 [−3.0, +3.7] | −3.1 [−5.0, −1.1] | −1.0 [−2.1, +0.2] | −0.9 [−2.3, +0.2] | +6.1 [+3.8, +8.4] | +2.5 [+0.6, +4.4] | +0.9 [+0.0, +1.8] | +1.5 [+0.0, +2.8] |
| Outline everything, then read − reads only | +3.0 [−0.0, +5.9] | −1.0 [−2.5, +0.4] | −0.3 [−1.2, +0.7] | +0.1 [−0.9, +1.1] | +6.0 [+3.7, +8.2] | +2.8 [+0.9, +4.6] | +0.9 [+0.1, +1.8] | +1.6 [+0.3, +2.8] |
| CARS − CARS without outlines | +5.4 [+2.6, +8.3] | +1.3 [−0.4, +2.7] | +0.4 [−0.4, +1.2] | +1.4 [+0.2, +2.6] | +6.3 [+4.2, +8.3] | +3.3 [+2.1, +4.4] | +1.1 [+0.3, +2.0] | +2.0 [+0.6, +3.4] |
| CARS − CARS without relative evidence | +4.1 [+2.5, +5.8] | +2.6 [+0.6, +4.4] | +1.2 [+0.0, +2.6] | +1.9 [+0.5, +3.3] | +5.3 [+2.8, +7.6] | +3.0 [+1.5, +4.4] | +0.8 [+0.1, +1.5] | +1.9 [+0.7, +3.1] |
| CARS − CARS without structure terms | +0.1 [−0.0, +0.2] | −0.1 [−0.1, +0.0] | −0.0 [−0.1, +0.0] | −0.0 [−0.1, +0.0] | +0.4 [+0.2, +0.7] | −0.1 [−0.4, +0.3] | −0.0 [−0.1, +0.0] | −0.0 [−0.1, +0.0] |
| CARS − CARS without cost normalisation | −0.2 [−0.6, +0.3] | −0.2 [−0.6, +0.1] | −0.1 [−0.2, +0.1] | −0.1 [−0.2, +0.1] | +5.6 [+3.4, +7.7] | +1.7 [+0.5, +2.7] | −0.0 [−0.2, +0.2] | +0.0 [−0.1, +0.2] |
| CARS − CARS with a top-k value-of-information gain | +0.6 [+0.1, +1.0] | +0.2 [−0.3, +0.6] | +0.0 [−0.2, +0.2] | +0.1 [−0.2, +0.4] | +2.7 [+1.5, +4.0] | +1.0 [+0.3, +1.8] | +0.1 [−0.0, +0.2] | +0.2 [−0.0, +0.4] |

#### 4. Stopping rules on the CARS trajectories: MRR minus a fixed budget with the same mean spend

Mean over the target budgets 1k, 2k, 4k, 8k and 16k tokens; rule parameters are chosen on development issues only.

| Judge: Qwen2.5-Coder-7B | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test | files, weak prior, dev | files, weak prior, test | files, strong prior, dev | files, strong prior, test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Belief: stop when the top probability reaches a threshold | +0.6 [−0.0, +1.2] | −0.0 [−0.7, +0.5] | −0.3 [−0.9, +0.2] | −0.1 [−0.5, +0.2] | +0.3 [−0.5, +1.2] | −0.2 [−1.0, +0.6] | +0.5 [−0.0, +1.2] | +0.1 [−0.4, +0.6] |
| Belief: budget from a fitted score | −0.1 [−1.0, +0.8] | +0.6 [−0.2, +1.3] | +0.0 [−0.4, +0.5] | −0.4 [−0.7, +0.0] | +0.4 [−0.2, +1.1] | +0.5 [−0.1, +1.0] | +0.3 [−0.1, +0.8] | +0.7 [+0.2, +1.1] |
| Belief: skip the issue or spend the budget | −0.3 [−1.5, +0.5] | +0.6 [−0.1, +1.3] | −0.4 [−1.1, +0.3] | −0.6 [−1.2, +0.1] | +0.6 [−0.3, +1.4] | +0.7 [−0.1, +1.4] | +0.3 [−0.3, +0.9] | +0.3 [−0.1, +0.6] |
| LLM: stop at the judge's first Yes | −2.3 [−3.9, −0.6] | −0.8 [−2.3, +0.8] | −1.4 [−2.7, −0.2] | −0.3 [−0.8, +0.1] | −0.9 [−2.0, +0.1] | −0.3 [−1.5, +0.7] | −0.4 [−0.8, −0.0] | +0.1 [+0.0, +0.2] |
| LLM critic (Qwen 7B), tokens charged | −0.9 [−1.9, +0.0] | +1.2 [−0.2, +2.7] | +0.3 [−0.4, +1.1] | −0.7 [−1.5, −0.1] | −0.8 [−1.5, +0.1] | +0.2 [−0.4, +0.8] | +0.3 [−0.2, +0.8] | −0.0 [−0.7, +0.6] |
| LLM critic (Qwen 7B), if it were free | +1.2 [−0.3, +2.4] | +3.2 [+1.6, +4.8] | +0.6 [−0.1, +1.3] | +0.2 [−0.8, +0.9] | +1.1 [+0.4, +1.8] | +1.4 [+0.6, +2.0] | +0.7 [+0.1, +1.3] | +0.4 [−0.4, +1.0] |
| LLM critic (GPT-4.1-mini), tokens charged | −0.1 [−1.6, +1.3] | +1.8 [+0.4, +3.3] | +0.9 [+0.2, +1.7] | −0.4 [−1.2, +0.5] | +0.8 [−1.5, +3.7] | +0.8 [−0.1, +1.8] | +0.6 [−0.1, +1.4] | +0.3 [−0.6, +1.3] |
| LLM critic (GPT-4.1-mini), if it were free | +2.4 [+0.3, +4.4] | +3.7 [+2.3, +5.0] | +1.5 [+0.5, +2.6] | +0.1 [−0.7, +1.0] | +3.0 [−0.2, +7.1] | +2.5 [+1.5, +3.5] | +0.6 [−0.2, +1.3] | +0.9 [−0.2, +2.0] |
| LLM critic (GPT-4.1-mini), one question before any inspection | +0.1 [−1.2, +1.0] | +1.6 [+0.4, +3.0] | +1.0 [+0.3, +1.9] | −0.4 [−1.3, +0.6] | +0.4 [−0.8, +1.6] | +0.8 [+0.0, +1.5] | +0.5 [−0.3, +1.4] | +0.3 [−0.7, +1.2] |
| Upper bound: perfect skip-or-spend decisions | +4.8 | +6.5 | +3.4 | +3.3 | +5.5 | +5.4 | +2.2 | +2.2 |
| Upper bound: best prefix in hindsight | +10.4 | +12.0 | +5.6 | +4.9 | +11.5 | +9.9 | +2.8 | +3.7 |
| Issues whose first gold rank no reading changes (%) | 39 | 45 | 63 | 66 | 47 | 52 | 78 | 73 |

| Judge: GPT-4.1-mini | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test |
|---|---:|---:|---:|---:|
| Belief: stop when the top probability reaches a threshold | +0.4 [−0.1, +0.9] | +0.0 [−0.8, +0.6] | −0.1 [−0.5, +0.4] | +0.4 [−0.2, +1.1] |
| Belief: budget from a fitted score | +0.5 [−0.5, +1.4] | +0.3 [−0.3, +0.9] | +0.2 [−0.2, +0.5] | +0.4 [−0.1, +0.9] |
| Belief: skip the issue or spend the budget | −0.3 [−1.1, +0.2] | +0.0 [−0.8, +0.6] | +0.2 [−0.4, +0.8] | +0.8 [−0.1, +1.6] |
| LLM: stop at the judge's first Yes | −1.0 [−2.7, +0.8] | −1.9 [−3.6, −0.5] | −0.8 [−1.7, +0.2] | −0.6 [−1.3, +0.1] |
| LLM critic (GPT-4.1-mini), tokens charged | −1.0 [−2.4, +0.2] | −0.4 [−1.7, +0.9] | −0.7 [−1.8, +0.4] | −0.4 [−1.0, +0.2] |
| LLM critic (GPT-4.1-mini), if it were free | +1.9 [−0.6, +4.4] | +2.1 [+0.7, +3.3] | −0.2 [−1.5, +1.0] | +0.9 [+0.1, +1.9] |
| LLM critic (GPT-4.1-mini), one question before any inspection | −0.3 [−1.3, +0.7] | +0.4 [−0.5, +1.4] | +0.3 [−0.7, +1.4] | −0.5 [−1.3, +0.2] |
| Upper bound: perfect skip-or-spend decisions | +5.1 | +5.1 | +4.1 | +3.6 |
| Upper bound: best prefix in hindsight | +13.1 | +11.0 | +6.9 | +6.3 |
| Issues whose first gold rank no reading changes (%) | 39 | 48 | 61 | 66 |

| AUROC for "more reading will not help", before any inspection | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test | files, weak prior, dev | files, weak prior, test | files, strong prior, dev | files, strong prior, test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Belief: top probability | 0.66 | 0.64 | 0.64 | 0.63 | 0.66 | 0.68 | 0.73 | 0.72 |
| Belief: fitted score | 0.65 | 0.69 | 0.66 | 0.67 | 0.65 | 0.75 | 0.83 | 0.78 |
| LLM critic, Qwen 7B | 0.78 | 0.81 | 0.73 | 0.77 | 0.85 | 0.85 | 0.82 | 0.82 |
| LLM critic, GPT-4.1-mini | 0.79 | 0.81 | 0.79 | 0.78 | 0.91 | 0.86 | 0.85 | 0.84 |

#### 5. Judge strength, function level: MRR at 64k judge tokens

| Judge | weak prior, dev: reads only | weak prior, dev: CARS | weak prior, dev: CARS − first stage | weak prior, test: reads only | weak prior, test: CARS | weak prior, test: CARS − first stage | strong prior, dev: reads only | strong prior, dev: CARS | strong prior, dev: CARS − first stage | strong prior, test: reads only | strong prior, test: CARS | strong prior, test: CARS − first stage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B | 43.6 | 46.4 | +6.7 [+3.8, +9.2] | 52.6 | 53.1 | +5.9 [+1.4, +10.4] | 60.2 | 60.6 | +0.6 [−0.4, +1.3] | 59.6 | 60.0 | +0.1 [−1.5, +1.8] |
| Qwen2.5-Coder-3B | 52.1 | 55.7 | +16.0 [+11.5, +20.4] | 56.5 | 58.6 | +11.4 [+6.7, +15.3] | 62.1 | 62.6 | +2.6 [+0.0, +5.1] | 62.8 | 62.5 | +2.6 [+0.2, +5.1] |
| Qwen2.5-Coder-7B | 53.4 | 59.8 | +20.1 [+14.4, +26.2] | 62.9 | 64.3 | +17.0 [+11.2, +22.1] | 62.3 | 63.3 | +3.3 [+1.1, +5.6] | 65.0 | 66.9 | +6.9 [+2.9, +11.0] |
| GPT-4.1-mini | 62.7 | 66.4 | +26.6 [+19.8, +33.6] | 67.1 | 69.6 | +22.4 [+16.6, +27.0] | 66.9 | 67.5 | +7.5 [+4.6, +10.2] | 68.1 | 69.9 | +10.0 [+6.2, +13.9] |

First stage only: weak prior, dev 39.8; weak prior, test 47.2; strong prior, dev 60.0; strong prior, test 59.9.

#### 6. Published reranker (SweRankLLM-Small, fine-tuned, listwise) and the hybrid, function level

| First stage, candidates reranked | dev: tokens | dev: MRR | dev: Hit@1 | dev: Acc@10 | dev: file Acc@5 | test: tokens | test: MRR | test: Hit@1 | test: Acc@10 | test: file Acc@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense retriever over all functions (published setup), no reranking | 0 | 58.1 | 48.1 | 62.8 | 82.4 | 0 | 58.5 | 50.2 | 53.4 | 74.5 |
| Dense retriever over all functions (published setup), top 10 | 5.5k | 67.0 | 59.6 | 62.8 | 82.1 | 6k | 67.6 | 62.3 | 53.4 | 74.9 |
| Dense retriever over all functions (published setup), top 20 | 16.1k | 67.3 | 59.6 | 67.3 | 84.0 | 17.9k | 69.5 | 64.0 | 59.1 | 78.1 |
| Dense retriever over all functions (published setup), top 50 | 47.9k | 69.1 | 61.9 | 67.6 | 86.2 | 52.2k | 70.3 | 64.4 | 61.9 | 80.2 |
| Dense retriever over all functions (published setup), top 100 | 99.5k | 71.5 | 64.1 | 69.6 | 86.2 | 111.3k | 71.7 | 65.6 | 62.3 | 79.4 |
| Our weak prior, no reranking | 0 | 39.8 | 29.8 | 48.1 | 67.9 | 0 | 47.2 | 35.6 | 50.6 | 70.4 |
| Our weak prior, top 10 | 6k | 57.2 | 51.6 | 48.1 | 69.9 | 6.6k | 63.9 | 57.9 | 50.6 | 73.7 |
| Our weak prior, top 20 | 17.8k | 61.9 | 56.1 | 54.2 | 74.0 | 19.8k | 65.0 | 58.7 | 56.3 | 76.1 |
| Our weak prior, top 50 | 51.3k | 66.9 | 59.9 | 62.8 | 79.5 | 56.8k | 67.7 | 61.1 | 59.1 | 78.9 |
| Our weak prior, top 100 | 99.1k | 70.0 | 62.8 | 65.4 | 83.7 | 110.9k | 69.3 | 62.8 | 60.3 | 81.4 |
| Our strong prior, no reranking | 0 | 60.0 | 49.7 | 64.7 | 83.7 | 0 | 59.9 | 50.6 | 59.9 | 78.5 |
| Our strong prior, top 10 | 5.7k | 67.9 | 60.9 | 64.7 | 83.7 | 6.2k | 68.2 | 62.3 | 59.9 | 79.8 |
| Our strong prior, top 20 | 16.7k | 69.2 | 61.9 | 67.6 | 84.0 | 18.2k | 69.4 | 63.2 | 65.2 | 80.6 |
| Our strong prior, top 50 | 48.7k | 71.8 | 64.4 | 69.9 | 85.6 | 53.7k | 70.7 | 63.6 | 67.6 | 83.0 |
| Our strong prior, top 100 | 99.5k | 72.0 | 64.4 | 70.2 | 86.2 | 110.7k | 70.3 | 64.0 | 65.2 | 82.6 |
| Hybrid: CARS 4k tokens on the weak prior, before the reranker window | 3.8k | 50.6 | 40.4 | 56.1 | 73.1 | 3.9k | 56.4 | 46.2 | 55.1 | 76.5 |
| Hybrid: CARS 4k tokens on the weak prior, one window over the top 10 | 9.7k | 62.5 | 57.1 | 56.1 | 74.0 | 10.4k | 65.9 | 60.3 | 55.1 | 76.5 |
| Hybrid: CARS 8k tokens on the weak prior, before the reranker window | 7.8k | 54.5 | 44.2 | 57.4 | 77.6 | 7.8k | 60.2 | 51.8 | 58.7 | 77.7 |
| Hybrid: CARS 8k tokens on the weak prior, one window over the top 10 | 13.7k | 64.3 | 58.7 | 57.4 | 77.9 | 14.4k | 68.0 | 62.8 | 58.7 | 78.1 |
| Hybrid: CARS 4k tokens on the strong prior, before the reranker window | 3.8k | 61.0 | 51.0 | 66.0 | 83.7 | 3.9k | 64.1 | 56.3 | 61.9 | 81.0 |
| Hybrid: CARS 4k tokens on the strong prior, one window over the top 10 | 9.5k | 68.1 | 61.5 | 66.0 | 83.7 | 10.1k | 68.6 | 62.3 | 61.9 | 81.4 |
| Hybrid: CARS 8k tokens on the strong prior, before the reranker window | 7.8k | 62.2 | 52.6 | 66.7 | 84.6 | 7.8k | 66.1 | 59.1 | 61.5 | 80.6 |
| Hybrid: CARS 8k tokens on the strong prior, one window over the top 10 | 13.6k | 68.4 | 61.2 | 66.7 | 84.6 | 14.1k | 69.7 | 63.2 | 61.5 | 81.4 |

| Hybrid − reranker alone at the same mean tokens | dev: tokens | dev: MRR | dev: Hit@1 | test: tokens | test: MRR | test: Hit@1 |
|---|---:|---:|---:|---:|---:|---:|
| Weak prior, CARS budget 4k (pre-declared) | 9.7k | +3.8 [+0.6, +7.5] | +4.0 [+0.3, +8.3] | 10.4k | +1.7 [−0.3, +3.3] | +2.2 [−0.3, +4.4] |
| Weak prior, CARS budget 8k | 13.7k | +4.0 [+1.0, +7.0] | +4.1 [+0.5, +7.7] | 14.4k | +3.5 [+1.0, +5.8] | +4.4 [+1.2, +7.3] |
| Strong prior, CARS budget 4k (pre-declared) | 9.5k | −0.3 [−2.0, +1.3] | +0.3 [−2.5, +2.8] | 10.1k | −0.0 [−1.4, +1.2] | −0.3 [−2.0, +1.4] |
| Strong prior, CARS budget 8k | 13.6k | −0.4 [−2.3, +1.2] | −0.4 [−3.2, +1.9] | 14.1k | +0.7 [−1.0, +2.5] | +0.3 [−1.5, +2.7] |

#### 7. Robustness of the function-level result (Qwen2.5-Coder-7B judge, anytime MRR, paired)

| CARS minus | functions, weak prior, dev | functions, weak prior, test | functions, strong prior, dev | functions, strong prior, test | files, weak prior, dev | files, weak prior, test | files, strong prior, dev | files, strong prior, test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reads only, as measured | +4.9 [+2.0, +7.9] | +0.9 [−0.9, +2.2] | +0.3 [−0.5, +1.1] | +1.4 [+0.3, +2.5] | +6.0 [+3.8, +8.0] | +3.3 [+2.0, +4.6] | +1.1 [+0.2, +2.0] | +1.9 [+0.5, +3.3] |
| outline everything, then read, as measured | +2.0 [+1.2, +2.8] | +1.9 [+0.9, +2.7] | +0.6 [+0.1, +1.1] | +1.3 [+0.4, +2.3] | −0.0 [−1.1, +0.9] | +0.6 [−0.8, +1.6] | +0.2 [−0.2, +0.6] | +0.2 [−0.5, +1.1] |
| reads only, issue prefix billed once (cached prefix) | +6.0 [+2.4, +10.1] | +1.4 [−0.5, +2.9] | +0.5 [−0.4, +1.5] | +1.8 [+0.5, +3.1] | +8.3 [+4.8, +11.9] | +4.9 [+3.3, +6.4] | +1.3 [+0.4, +2.3] | +2.2 [+0.7, +3.8] |
| outline everything, then read, issue prefix billed once (cached prefix) | +1.5 [+0.9, +2.3] | +1.5 [+0.6, +2.3] | +0.5 [+0.1, +1.0] | +1.1 [+0.4, +1.9] | +0.1 [−0.9, +1.0] | +0.8 [−0.3, +1.7] | +0.1 [−0.2, +0.5] | +0.1 [−0.4, +0.9] |
| reads only, only issues created after 2024-10-31 | +5.7 [+1.9, +9.3] | +1.8 [−0.6, +4.1] | −0.0 [−0.9, +0.8] | +1.2 [−0.1, +2.6] | +6.4 [+3.5, +8.8] | +3.7 [+2.2, +5.3] | +1.3 [+0.4, +2.4] | +1.7 [+0.0, +3.6] |
| outline everything, then read, only issues created after 2024-10-31 | +1.8 [+0.8, +2.8] | +1.7 [+0.4, +2.8] | +0.4 [−0.2, +0.8] | +1.4 [+0.1, +2.8] | +0.3 [−1.1, +1.4] | +0.4 [−1.6, +2.3] | +0.2 [−0.3, +0.6] | −0.1 [−1.0, +1.1] |

<!-- results:end -->

## Limitations

- The function pool contains about 84% of the gold functions; what retrieval
  misses cannot be found by any policy here.
- One benchmark, Python only. The judges are zero-shot and answer one token.
- SweRankLLM was fine-tuned on public Python repositories that may overlap
  Loc-Bench; the Qwen and GPT models may have seen older issues and fixes (the
  results are also reported for issues created after 2024-10-31).
- The stopping results hold for one-token Yes/No critics asked at fixed
  checkpoints.

## Rebuilding everything from scratch (server, GPUs)

The notebook replays from the shipped judgments. Rebuilding the judgments needs
NVIDIA GPUs (about a GPU-day on RTX 3090s), the OpenAI API for the GPT judge,
and the container defined in `docker/run.sh` (the Google Colab runtime image).

```bash
bash docker/run.sh && docker exec -it huseyn-llm bash
python3 scripts/01_prepare_data.py                    # Loc-Bench, repository snapshots, split
python3 scripts/02_build_index.py                     # definitions, import graph, BM25, mentions
python3 scripts/03_dense.py chunks && python3 scripts/03_dense.py embed && python3 scripts/03_dense.py score
python3 scripts/04_views.py && python3 scripts/04b_fn_views.py          # pools, outlines, reads
bash scripts/run_judge.sh Qwen/Qwen2.5-Coder-7B-Instruct yesno "0"     # file-level judgments
bash scripts/run_judge.sh Qwen/Qwen2.5-Coder-7B-Instruct fn "0" --level fn
python3 scripts/05b_judge_api.py run --subset dev --kinds skim,fn --stage dev --stage-cap 18   # GPT-4.1-mini (needs OPENAI_API_KEY in .env)
python3 scripts/05b_judge_api.py assemble --subset dev
python3 scripts/13_listwise.py cand && python3 scripts/13_listwise.py rerank --source dense --top 100
bash scripts/20b_dev_run.sh 7                         # every development result, figures, packed episodes
python3 -m pytest -q tests
```

The test split: `scripts/20a_build_test_artifacts.sh` builds its inputs (after
`STAGE1.md`), `scripts/00_freeze.py --stage 2` writes `FREEZE.md`, and
`scripts/20_test_run.sh` scores it. Slides: `scripts/21_final_figures.py`,
`scripts/16_build_final_deck.py`.

## Layout

```
CARS_reproduce.ipynb   the Colab notebook (generated by scripts/17_build_notebook.py)
cars/                  data, repo_index, dense, views, fnlevel, judge, judge_api, env, belief, policies,
                       eval, stopping, critic, listwise, demo, report, plots, deck
scripts/               00_freeze … 24_test_readout (numbered in pipeline order), run scripts 20*.sh
tests/                 protocol tests: budgets, token accounting, no gold access, stop rules, API score extraction
release/               packed judgments per split and level (episodes/), demo issues for the GPU cell (demo/),
                       the chart font Mulish with its license (fonts/, SIL Open Font License 1.1)
results/ figures/      result files and charts (regenerated by the notebook)
docs/                  test plan, test readout, log of the test run, pip freezes, results.md
STAGE1.md FREEZE.md    the two freeze manifests
```

## Use of the course's GPT API credits

GPT-4.1-mini (`gpt-4.1-mini-2025-04-14`) judged outlines and function bodies of
all 559 issues and served as a stop critic, with one output token and the top-20
log-probabilities per call. A local ledger capped the spend at $45 of the $50
key limit; the ledger total is $39.61: a pilot of two candidate models $0.82,
judgments $17.28 (development) and $14.53 (test), stop critic $3.40
(development), $1.00 (rehearsal of the test script) and $2.58 (test).

## License

The project's code and documentation are released under the MIT License
(`LICENSE`). Material from others keeps the terms of its source:

- the Mulish fonts in `release/fonts/` (SIL Open Font License 1.1,
  `release/fonts/OFL.txt`);
- the Loc-Bench issues in `data/instances.parquet` and the excerpts of the
  benchmark's GitHub repositories in `release/`;
- the system message and prompt of the SweRank reranker in `cars/listwise.py`,
  taken from the official implementation (github.com/SalesforceAIResearch/SweRank).

## References

- R. G. Reddy et al., "SWERank: Software Issue Localization with Code Ranking", International Conference on Learning Representations (ICLR), 2026. Dense retriever and the SweRankLLM reranker.
- Z. Chen et al., "LocAgent: Graph-Guided LLM Agents for Code Localization", Annual Meeting of the Association for Computational Linguistics (ACL), 2025. Source of Loc-Bench.
- S. Jeong et al., "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity", Conference of the North American Chapter of the Association for Computational Linguistics (NAACL), 2024.
- S. MacAvaney, N. Tonellotto, C. Macdonald, "Adaptive Re-Ranking with a Corpus Graph", ACM International Conference on Information and Knowledge Management (CIKM), 2022.
- D. Yang et al., "Knowing You Don't Know: Learning When to Continue Search in Multi-round RAG through Self-Practicing", International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR), 2025.
- S. Yoon et al., "AcuRank: Uncertainty-Aware Adaptive Computation for Listwise Reranking", Conference on Neural Information Processing Systems (NeurIPS), 2025.
- D. V. Lindley, "On a Measure of the Information Provided by an Experiment", The Annals of Mathematical Statistics, 1956.

Preprints (not peer-reviewed):

- Z. Li et al., "FastCode: Fast and Cost-Efficient Code Understanding and Reasoning", arXiv preprint arXiv:2603.01012, 2026.
- B. Hui et al., "Qwen2.5-Coder Technical Report", arXiv preprint arXiv:2409.12186, 2024. The Qwen judge models.
