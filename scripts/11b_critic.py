"""Stop critic scores along the trajectories of a policy (see cars/critic.py).

  CUDA_VISIBLE_DEVICES=7 python3 scripts/11b_critic.py --stem fn_qwen7b_lexical --critic qwen7b --variant a
  python3 scripts/11b_critic.py --stem fn_qwen7b_lexical --critic gpt-4.1-mini --variant a --stage critic --stage-cap 4

Writes results/critic_{stem}_{policy}_{name}.parquet with one row per (issue,
checkpoint): prompt tokens and log-odds. name = <critic>_<variant>, where the
critic is "qwen7b" or "gpt".
"""
import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import pandas as pd

from cars import critic, data

LOCAL = {"qwen7b": "Qwen/Qwen2.5-Coder-7B-Instruct", "qwen3b": "Qwen/Qwen2.5-Coder-3B-Instruct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="fn_qwen7b_lexical", help="comma-separated stems")
    ap.add_argument("--policy", default="cars")
    ap.add_argument("--critic", default="qwen7b")
    ap.add_argument("--variant", default="a", help="comma-separated prompt variants")
    ap.add_argument("--stage", default="critic")
    ap.add_argument("--stage-cap", type=float, default=0.0)
    args = ap.parse_args()
    jobs = [(s, v) for s in args.stem.split(",") for v in args.variant.split(",")]
    if any(s.endswith("_test") for s, _ in jobs):
        data.require_freeze("test")
    if args.critic in LOCAL:      # one model load for all jobs
        prs = [critic.prompts(s, args.policy, v) for s, v in jobs]
        allp = pd.concat(prs, ignore_index=True)
        scored = critic.score_local(LOCAL[args.critic], allp)
        k = 0
        for (s, v), pr in zip(jobs, prs):
            out = scored.iloc[k:k + len(pr)].reset_index(drop=True)
            k += len(pr)
            path = data.ROOT / "results" / f"critic_{s}_{args.policy}_{args.critic}_{v}.parquet"
            out.to_parquet(path)
            print(f"{path.name}: {len(out)} prompts, mean {out['n_tokens'].mean():.0f} tokens, share Yes {(out['score'] > 0).mean():.2f}")
    else:
        if args.stage_cap <= 0:
            raise SystemExit("--stage-cap is required for an API critic")
        for s, v in jobs:
            pr = critic.prompts(s, args.policy, v)
            out = critic.score_api(args.critic, pr, f"critic_{s}_{args.policy}_{v}", args.stage, args.stage_cap,
                                   concurrency=96, rpm=10000, tpm=20_000_000)
            path = data.ROOT / "results" / f"critic_{s}_{args.policy}_gpt_{v}.parquet"
            out.to_parquet(path)
            print(f"{path.name}: {len(out)} prompts, mean {out['n_tokens'].mean():.0f} tokens, share Yes {(out['score'] > 0).mean():.2f}")


if __name__ == "__main__":
    main()
