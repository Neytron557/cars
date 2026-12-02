# Stage-2 freeze

- Written: 2026-11-25T15:53:46+00:00
- Commit: `2cd723211c76b52e5bd0f4bb86cd75e123ab60cf` (Notebook regenerated)
- Split: 312 development issues (ids sha256 `7f30b3ca38af8692`), 247 test issues (ids sha256 `0d3829bcd185a635`); `data/instances.parquet` sha256 `6bb80c8c8cc5d58a`
- Code: `cars/__init__.py` `73382d51b4`, `cars/belief.py` `0775b8e3a4`, `cars/critic.py` `10c28ccffb`, `cars/data.py` `942fddd08a`, `cars/deck.py` `ecc1d4ef85`, `cars/demo.py` `ee1ea11dcc`, `cars/dense.py` `74d65960d9`, `cars/env.py` `a24c9f7e41`, `cars/eval.py` `54a63a23a9`, `cars/fnlevel.py` `394840b1da`, `cars/judge.py` `de4cfe6412`, `cars/judge_api.py` `003b3bafbe`, `cars/listwise.py` `2307d67211`, `cars/listwise_pack.py` `bf2b773648`, `cars/plots.py` `09bf872f69`, `cars/policies.py` `d17c6467be`, `cars/repo_index.py` `d06641b773`, `cars/report.py` `a15f0a6124`, `cars/stopping.py` `f442128739`, `cars/views.py` `1225ca63cb`

## What is frozen
The belief model, every policy and its parameters, the stopping rules and how their parameters are chosen, the list of analyses below, and the script that runs them. The test split is scored once by `scripts/20_test_run.sh` (sha256 `3373f74c8d4d089f`); its console output is kept in `logs/20_test_run.log`. Nothing is changed afterwards; development and test numbers are reported side by side.

## Fitting on the test run
- Belief models (`full`, `nostruct`, `norel`): one fit on all 312 development issues, seed 0, 12 random inspection states per issue.
- Each baseline is scored with the ranker (belief or judge-sort) that was better for it on the development pool: file_qwen1.5b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen1.5b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen3b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen3b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen7b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; file_qwen7b_full_cached: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen7b_full_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; file_qwen7b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; file_qwen7b_lexical_cached: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; file_qwen7b_lexical_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_gpt41mini_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_gpt41mini_full_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_gpt41mini_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'judge-sort', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_gpt41mini_lexical_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'judge-sort', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_qwen1.5b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen1.5b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen3b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen3b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen7b_full: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_qwen7b_full_cached: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen7b_full_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_qwen7b_lexical: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}; fn_qwen7b_lexical_cached: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_all': 'belief'}; fn_qwen7b_lexical_recent: {'rank_read': 'belief', 'rank_skim': 'belief', 'gar': 'belief', 'cascade': 'belief', 'cascade_m5': 'belief', 'cascade_m10': 'belief', 'cascade_m40': 'belief', 'cascade_all': 'belief', 'posterior_greedy': 'belief', 'posterior_per_token': 'belief'}
- Stopping rules: parameters are chosen on the cross-fitted development traces for each target mean budget [1000, 2000, 4000, 8000, 16000] and each token price [1e-06, 3e-06, 1e-05], then applied to the test traces.

## Policies
```python
POLICIES = {
    "rank_read": ("rank_order", "full", dict(view=READ)),
    "rank_skim": ("rank_order", "full", dict(view=SKIM)),          # outlines only, in first-stage order
    "cascade": ("cascade", "full", dict(M=20)),
    "cascade_all": ("cascade", "full", dict(M=10**6)),             # outline every group, then read
    "cascade_m5": ("cascade", "full", dict(M=5)),
    "cascade_m10": ("cascade", "full", dict(M=10)),
    "cascade_m40": ("cascade", "full", dict(M=40)),
    "gar": ("gar", "full", dict(batch=4)),
    "posterior_greedy": ("posterior_greedy", "full", {}),
    "posterior_per_token": ("posterior_greedy", "full", dict(beta=1.0)),
    "cars": ("cars", "full", {}),
    "cars_info": ("cars", "full", dict(gain="info")),
    "cars_voi": ("cars", "full", dict(gain="voi")),
    "cars_voi_only": ("cars", "full", dict(gain="voi", eta=0.0)),
    "cars_read_only": ("cars", "full", dict(views=(READ,))),
    "cars_no_cost": ("cars", "full", dict(beta=0.0)),
    "cars_no_struct": ("cars", "nostruct", {}),
    "cars_no_rel": ("cars", "norel", {}, "norel"),       # belief without relative evidence, for selection and ranking
    "oracle": ("oracle", "full", {}),
}
```

## Evaluation
- Budgets: 29 log-spaced hard budgets from 500 to 64000 tokens; anytime score = mean over budgets of at least 1,000 tokens. Main metric MRR; also Hit@1, Acc@5, Acc@10, Recall@10.
- Uncertainty: paired bootstrap that resamples repositories (5,000 resamples for replays, 2,000 for stopping), seed 0.
- Stopping: caps 66 values up to 64000; checkpoints [0, 1000, 2000, 4000, 8000, 16000, 32000]; matched comparison against a mix of the two adjacent fixed budgets with the same mean spend; dispersion control with 200 permutations.

## Analyses and primary contrasts
Written before the test split is scored. "dev" values are the development-pool
numbers known when this was written; they are expectations, not targets.

### How the test numbers are read
- A difference is reported as confirmed when its 95% interval on the test split excludes zero in the direction seen on development. A contrast expected to be about zero is reported as such when its interval contains zero or the difference is below one MRR point. Everything else is reported as not confirmed, with both numbers shown.
- Development and test numbers are always shown side by side. No analysis, threshold, prompt or figure definition is changed after the test split has been scored; only the wording of the slides is written afterwards.
- The script that scores the test split (`scripts/20_test_run.sh`) was rehearsed end to end beforehand with one development fold in the role of the test split (the real test issues were excluded from that run). It refuses to score when any test input is missing (`scripts/20c_preflight.py`).
- The statements worded on the slides are checked against the result files of both splits when the deck is built (`check_claims` in `scripts/16_build_final_deck.py`); a statement that does not hold on the test split is reworded or reported as not confirmed.

### Settings
- Levels: file, function. Priors: weak (lexical features) and strong (plus the dense retriever).
- Confirmatory judge: Qwen2.5-Coder-7B. Qwen2.5-Coder-1.5B / 3B and GPT-4.1-mini (function level) enter the judge-strength analysis (J1, J2); GPT-4.1-mini also enters the stopping analysis as a critic (S1) and as judge and critic (S3).
- Main metric: MRR; "anytime" = mean over the log-spaced budgets of at least 1,000 tokens. Differences are paired, with a 95% interval from a bootstrap over repositories.

### Primary contrasts (anytime MRR, Qwen-7B)
- **C1, evidence type (file level, weak prior):** outlines only minus reads only, in the same order (`rank_skim - rank_read`). dev: +6.1 [+3.8, +8.4].
- **C2, coverage-aware control (function level, weak prior):** CARS minus each fixed schedule: `cascade_all` (dev +2.0), `cascade` with depth 20 (+1.1), `rank_skim` (+4.5), `rank_read` (+4.9).
- **C3, strong prior:** the contrasts of C1 and C2; expected within about one point of zero.
- **C4, file level:** CARS minus `rank_skim` and minus `cascade_all`; expected about zero (dev -0.1, 0.0).

### Stopping (CARS trajectories, Qwen-7B; rule parameters chosen on development traces only)
- **S1:** mean over the target budgets 1k to 16k of MRR minus the fixed budget with the same mean spend, with the split into dispersion and selection, for `conf`, `allocate`, `skip` (belief-based), `verdict=Yes` (the judge's own Yes), and the LLM critic: charged, uncharged (bound on the value of its signal), one question at zero tokens (`triage`), and the naive "critic says Yes".
- Critic prompt: variant `a` ("Is candidate [1] ... ?"), chosen on the 40 prompt-dev issues by AUROC (0.818 against 0.793 for variant `b`; top belief 0.718). Critic models: Qwen2.5-Coder-7B and GPT-4.1-mini, both on the Qwen-7B trajectories.
- **S2:** the two bounds (hindsight best prefix, perfect triage).
- **S3, same model as judge and critic:** S1 on the GPT-4.1-mini trajectories with the GPT-4.1-mini critic (function level). dev: charged critic -1.0 (weak prior) and -0.7 (strong prior); belief `conf` +0.4 and -0.1. Reading of the development results: a critic helps only when it is a stronger model than the judge (GPT critic on Qwen trajectories, strong prior: +0.9 [+0.2, +1.7]).
- Expected: belief-based rules and the charged critic within about one point of the fixed budget (dev: -0.9 to +0.6); the uncharged critic about one point above it (dev: +0.6 to +1.2); the naive rules below it at function level with the weak prior (dev: -2.3).

### Judge strength (function level)
- **J1:** CARS at 64k tokens minus the zero-token prior, for Qwen 1.5B, 3B, 7B and GPT-4.1-mini, weak and strong prior. dev: +6.6, +15.9, +20.0, +26.6 (weak) and +0.6, +2.6, +3.3, +7.5 (strong).
- **J2:** the contrasts of C2 with the GPT-4.1-mini judge (dev, weak prior: +3.7 against `cascade_all`, +2.3 against `cascade`, +6.8 against `rank_skim`, +4.7 against `rank_read`; strong prior: within one point of `rank_read`).

### State of the art
- **B1:** SweRankLLM-Small reranking the top 10 / 20 / 50 / 100 functions of (a) the dense retriever over every function of the snapshot (the published setup), (b) our weak prior and (c) our strong prior over the function pool: function MRR, Hit@1, Acc@10 and file Acc@5, with tokens per issue; against CARS with the zero-shot judges at the same number of tokens. dev: dense 58.1 -> 67.0 (top 10, 5.5k tokens) -> 71.5 (top 100, 99k); CARS at 64k: 63.3 (Qwen 7B), 67.5 (GPT-4.1-mini) on the strong prior.
- **B2, hybrid (declared before its development result was seen):** CARS with the Qwen-7B judge and a 4,000-token budget, then one SweRankLLM window over CARS's top 10; 8,000 tokens as a sensitivity check. Compared with the reranker alone on the same prior at the same mean tokens (a mix of the two adjacent top-k settings), paired over repositories. dev: weak prior 62.5 at 9.7k tokens and 64.3 at 13.7k (reranker alone: 57.2 at 6.0k, 61.9 at 17.8k); strong prior 68.1 at 9.5k (reranker alone: 67.9 at 5.7k, 69.2 at 16.7k). Expected: a gain on the weak prior, none on the strong prior.

### Robustness
- **R1:** C1 and C2 under the cached-prefix cost model.
- **R2:** C1 and C2 on the issues created after 2024-10-31.

### Ablations (function level, weak prior, Qwen-7B; anytime MRR, CARS minus the variant)
- Without outlines (`cars_read_only`): dev +5.4. Without relative evidence (`cars_no_rel`): dev +4.1. Without structure terms (`cars_no_struct`): dev +0.1. Without cost normalisation (`cars_no_cost`): dev -0.2. Expected: the first two matter, the last two do not.

### Spend
- GPT-4.1-mini stop critic on the test trajectories: ledger stage `critic_test`, cap $3.5 (development cost $3.4 for 312 issues); the project cap of $45 holds throughout.

## Environment
- `pip freeze` saved to `docs/pip_freeze_stage2.txt` (sha256 `7ca0111b2e241c85`)
