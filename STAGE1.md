# Stage-1 freeze

- Written: 2026-11-25T10:15:58+00:00
- Commit: `2b799c8beeb28b6b2a4e93e19998610ad646d2c0` (Stop critics with Qwen-7B and GPT-4.1-mini on development; reranker hybrid results; GPT judge in the packed episodes)
- Split: 312 development issues (ids sha256 `7f30b3ca38af8692`), 247 test issues (ids sha256 `0d3829bcd185a635`); `data/instances.parquet` sha256 `6bb80c8c8cc5d58a`
- Code: `cars/__init__.py` `73382d51b4`, `cars/belief.py` `0775b8e3a4`, `cars/critic.py` `10c28ccffb`, `cars/data.py` `942fddd08a`, `cars/deck.py` `ecc1d4ef85`, `cars/demo.py` `ee1ea11dcc`, `cars/dense.py` `74d65960d9`, `cars/env.py` `e72bccbead`, `cars/eval.py` `54a63a23a9`, `cars/fnlevel.py` `394840b1da`, `cars/judge.py` `de4cfe6412`, `cars/judge_api.py` `003b3bafbe`, `cars/listwise.py` `2307d67211`, `cars/plots.py` `09bf872f69`, `cars/policies.py` `d17c6467be`, `cars/repo_index.py` `d06641b773`, `cars/stopping.py` `f442128739`, `cars/views.py` `1225ca63cb`

## What is frozen
Everything that determines which candidates exist and what the models are asked: indexing, pools, views, prompts, judge models. After this point the test split may be indexed and judged. Nothing computed from test gold labels may be looked at until the stage-2 freeze.

## Prompts (sha256 of the exact strings)
- Judge system message `5acca8dd292de453`; file question `06ce54f20797175b`; function question `4dbfcd064e114a81`
- Stop critic questions: a `f8cd9937406cab45`, b `1f71ca1a463ee5e5`
- Listwise baseline: system `2b9f1254ae64564b`, prefix `3a2c62cc54be5ac6`, post `43acb4b80cbc3e55`; top 100, window 10, step 5, 1024 tokens per function

## Models
- Local snapshots: `Qwen/Qwen2.5-Coder-1.5B-Instruct` @ `2e1fd397ee46`; `Qwen/Qwen2.5-Coder-3B-Instruct` @ `488639f1ff80`; `Qwen/Qwen2.5-Coder-7B-Instruct` @ `c03e6d358207`; `Salesforce/SweRankEmbed-Small` @ `745d2a06103a`; `Salesforce/SweRankLLM-Small` @ `5f124b0dd0bb`; `Snowflake/snowflake-arctic-embed-m-long` @ `92d97331f1f4`; `nomic-ai/CodeRankEmbed` @ `3c4b60807d71`
- API judge: `gpt-4.1-mini` (served as `gpt-4.1-mini-2025-04-14`), one output token, top-20 log-probabilities, temperature 0. Function level only (file outlines + function bodies). Spend cap $45.0.

## Pool and view parameters
- Issue text: 512 tokens (head and tail); outline up to 256 tokens; file excerpt up to 1024; function body up to 600.
- File pool: top-50 BM25, top-50 dense, files named in the issue, import and same-directory neighbours of the fused top 30, capped at 300. Function pool: top-80 dense, top-40 BM25, functions named in the issue, same-file siblings, capped at 240.

## Environment
- `pip freeze` saved to `docs/pip_freeze_stage1.txt` (sha256 `7ca0111b2e241c85`)
