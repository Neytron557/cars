"""Gate G2: does the zero-shot judge carry signal beyond the free prior?

  python3 scripts/diag_judge.py --subset prompt_dev --tags qwen1.5b,qwen7b --variants yesno,graded
"""
import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pandas as pd

from cars import data, env, judge
from cars import eval as ev


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ranks_to_score(order_scores):
    return -np.argsort(np.argsort(-order_scores, kind="stable"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="prompt_dev")
    ap.add_argument("--tags", default="qwen1.5b")
    ap.add_argument("--variants", default="yesno")
    args = ap.parse_args()
    inst = data.load_instances("dev")
    if args.subset == "prompt_dev":
        inst = inst[inst["prompt_dev"]].reset_index(drop=True)
    out = []
    for tag in args.tags.split(","):
        for variant in args.variants.split(","):
            have = [judge.out_path(tag, variant, i).exists() for i in inst["instance_id"]]
            sub = inst[have].reset_index(drop=True)
            if not len(sub):
                continue
            eps = env.load_episodes(sub, tag, variant, "file", workers=16)
            mass = np.mean([judge.load_judgments(tag, variant, i)["mass"].mean() for i in sub["instance_id"]])
            for vname, obs_of, cost_of in (("skim", lambda e: e.gobs, lambda e: e.gcost), ("read", lambda e: e.robs, lambda e: e.rcost)):
                rows = []
                for ep in eps:
                    o, cst = obs_of(ep), cost_of(ep)
                    ok = np.isfinite(o)
                    if not ok.any() or not (ep.gold & ok).any():
                        continue
                    prior = -np.arange(ep.n, dtype=float)  # pool is stored in fused-prior order
                    s = np.where(ok, o, -1e9)
                    jr, pr = np.argsort(np.argsort(-s)), np.arange(ep.n)
                    fused = 1 / (60 + jr) + 1 / (60 + pr)
                    r = dict(auc=auc(o[ep.gold & ok], o[~ep.gold & ok]), cost=float(np.nanmean(np.where(ok, cst, np.nan))),
                             judged=int(ok.sum()))
                    for name, sc in (("prior", prior), ("judge", s), ("rrf", fused)):
                        m = ev.metrics_from_scores(sc, ep)
                        r.update({f"{name}_hit1": m["hit1"], f"{name}_mrr": m["mrr"], f"{name}_acc5": m["acc5"]})
                    rows.append(r)
                d = pd.DataFrame(rows).mean()
                out.append(dict(judge=tag, prompt=variant, view=vname, issues=len(rows), yes_no_mass=round(mass, 3),
                                **{k: round(float(x), 3) for k, x in d.items()}))
    df = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    cols = ["judge", "prompt", "view", "issues", "yes_no_mass", "auc", "cost", "judged"]
    print(df[cols].to_string(index=False))
    for metric in ("hit1", "mrr", "acc5"):
        print(f"\n{metric}: pool-order prior vs judge-only vs RRF(prior, judge)")
        print(df[["judge", "prompt", "view"] + [f"{n}_{metric}" for n in ("prior", "judge", "rrf")]].to_string(index=False))
    df.to_csv(data.ROOT / "results" / f"diag_judge_{args.subset}.csv", index=False)


if __name__ == "__main__":
    main()
