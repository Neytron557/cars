"""Per-prefix traces of selected policies, for the stopping study.

  python3 scripts/11_trajectories.py --level fn --tag qwen7b --features lexical

Writes results/trace_{stem}.parquet (one row per issue, policy and prefix: tokens
spent, label-free state, metrics) and results/checkpoints_{stem}.parquet (the
top-5 list at each spend checkpoint, which is what an LLM critic is shown).
Development: beliefs are cross-fitted exactly as in 06_replay.py. With
--eval-split test (only after the freeze) the belief is fitted on all
development issues and the test issues are traced.
"""
import argparse
import os
import time
from multiprocessing import Pool

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cars import data, env, policies, stopping
from cars import eval as ev
from cars.belief import Belief
from cars.env import READ

POLICIES = {"cars": (policies.cars, {}), "cascade": (policies.cascade, dict(M=20)),
            "rank_read": (policies.rank_order, dict(view=READ))}
G = {}


def _work(k):
    ep, bel, fold = G["episodes"][k], G["belief"], G["fold"]
    trs, cks = [], []
    for name, (fn, params) in POLICIES.items():
        actions, gains = ev.run_policy(ep, fn, bel, bel, with_trace=True, **params)
        tr, ck = stopping.trace(ep, actions, gains, bel)
        for d in (tr, ck):
            d.insert(0, "policy", name)
            d.insert(0, "fold", fold)
            d.insert(0, "repo", ep.repo)
            d.insert(0, "instance_id", ep.instance_id)
        trs.append(tr)
        cks.append(ck)
    return pd.concat(trs, ignore_index=True), pd.concat(cks, ignore_index=True)


def _run(episodes, belief, fold, workers):
    G.update(episodes=episodes, belief=belief, fold=fold)
    with Pool(min(workers, len(episodes))) as pool:
        return pool.map(_work, range(len(episodes)), chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="fn", choices=["file", "fn"])
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--features", default="full", choices=["full", "lexical"])
    ap.add_argument("--eval-split", default="dev", choices=["dev", "test"])
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--packed", action="store_true", help="load episodes from release/episodes/")
    args = ap.parse_args()
    data.require_freeze(args.eval_split)
    t0 = time.time()
    dev, dev_eps = env.load_split("dev", args.level, args.tag, "yesno", args.packed, args.workers)
    res = []
    if args.eval_split == "dev":
        folds = dev["fold"].to_numpy()
        for k in sorted(set(folds)):
            bel = Belief(args.level, args.features, use_struct=True, seed=int(k)).fit([e for e, f in zip(dev_eps, folds) if f != k])
            res += _run([e for e, f in zip(dev_eps, folds) if f == k], bel, int(k), args.workers)
    else:
        bel = Belief(args.level, args.features, use_struct=True, seed=0).fit(dev_eps)
        res += _run(env.load_split("test", args.level, args.tag, "yesno", args.packed, args.workers)[1], bel, -1, args.workers)
    stem = f"{args.level}_{args.tag}_{args.features}" + ("" if args.eval_split == "dev" else "_test")
    out = data.ROOT / "results"
    tr = pd.concat([r[0] for r in res], ignore_index=True)
    ck = pd.concat([r[1] for r in res], ignore_index=True)
    tr.to_parquet(out / f"trace_{stem}.parquet")
    ck.to_parquet(out / f"checkpoints_{stem}.parquet")
    last = tr.groupby(["policy", "instance_id"]).tail(1)
    print(f"[{stem}] {tr['instance_id'].nunique()} issues, {len(tr)} prefix rows, {len(ck)} checkpoint rows, {time.time() - t0:.0f}s")
    print((last.groupby("policy")[["spent", "mrr", "hit1"]].mean() * [1, 100, 100]).round(1).to_string())


if __name__ == "__main__":
    main()
