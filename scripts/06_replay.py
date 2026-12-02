"""Repository-grouped 5-fold cross-validated replay of every policy on the
development pool. For fold k the belief model is fitted on the other folds and
all policies are replayed on fold k's issues, on identical cached judgments.

  python3 scripts/06_replay.py --level fn   --tag qwen7b --features full
  python3 scripts/06_replay.py --level file --tag qwen7b --features lexical

With --eval-split test (refused before FREEZE.md exists) the belief models are
fitted once on all development issues and the policies are replayed on the
test split; outputs get the suffix _test.
"""
import argparse
import dataclasses
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cars import data, env, judge, policies, views
from cars import eval as ev
from cars.belief import Belief
from cars.env import READ, SKIM

# name -> (policy function, selector belief, parameters[, ranker belief])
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
G = {}
SHOW = ["b_hit1", "b_mrr", "b_recall5", "b_acc5", "b_acc10"]


def _flat(meta, name, m):
    row = dict(meta, policy=name, budget=0, t=0, spent=0.0)
    row.update({f"b_{k}": v for k, v in m.items()})
    row.update({f"n_{k}": v for k, v in m.items()})
    return pd.DataFrame([row])


def _work(k):
    ep = G["episodes"][k]
    beliefs, ranker, todo = G["beliefs"], G["beliefs"]["full"], G["policies"]
    # cached-prefix cost model: the issue prefix is paid once, with the first inspection
    prefix = float(G.get("prefix", {}).get(ep.instance_id, 0.0))
    if prefix:
        ep = dataclasses.replace(ep, rcost=ep.rcost - prefix, gcost=ep.gcost - prefix)
    meta = dict(instance_id=ep.instance_id, repo=ep.repo, category=ep.category, n_gold=ep.n_gold,
                gold_in_pool=int(ep.gold.sum()), pool=ep.n)
    curves, tts, acts = [], [], []
    l0 = ranker.l0(ep.X)
    prior_rank = np.argsort(np.argsort(-l0, kind="stable"))
    for name, order in (("bm25", ep.bm25_order), ("dense", ep.dense_order)):
        s = np.empty(ep.n)  # order arrays list pool indices best-first; turn into a score per candidate
        s[order] = -np.arange(ep.n)
        curves.append(_flat(meta, name, ev.metrics_from_scores(s, ep)))
    curves.append(_flat(meta, "prior", ev.metrics_from_scores(l0, ep)))  # learned free prior, 0 LLM tokens
    for name in todo:
        fn_name, sel, params = POLICIES[name][:3]
        rk = beliefs[POLICIES[name][3]] if len(POLICIES[name]) > 3 else ranker
        params = dict(params)
        if fn_name == "oracle":
            params["gold"] = ep.gold
        actions = ev.run_policy(ep, policies.REGISTRY[fn_name], beliefs[sel], rk, max_budget=ev.MAX_BUDGET - prefix, **params)
        traj = ev.evaluate_actions(ep, actions, rk)
        if prefix:
            traj.loc[traj["t"] > 0, "spent"] += prefix
        c = ev.at_budgets(traj)
        for kk, vv in meta.items():
            c[kk] = vv
        c["policy"] = name
        curves.append(c)
        tts.append(dict(meta, policy=name, tts_b5=ev.tokens_to_success(traj, "b_acc5"),
                        tts_b10=ev.tokens_to_success(traj, "b_acc10"), tts_hit1=ev.tokens_to_success(traj, "b_hit1"),
                        total_spent=float(traj["spent"].iloc[-1]), n_actions=len(actions)))
        if name in ("cars", "rank_read", "gar", "cascade", "posterior_greedy"):
            spent = 0.0
            for t, (view, i, cst) in enumerate(actions):
                spent += cst
                if view == READ:
                    row = dict(prior_rank=int(prior_rank[i]), gold=bool(ep.gold[i]), group_size=1)
                else:
                    mem = ep.members[i]
                    row = dict(prior_rank=int(prior_rank[mem].min()) if len(mem) else -1,
                               gold=bool(ep.gold[mem].any()) if len(mem) else False, group_size=len(mem))
                acts.append(dict(instance_id=ep.instance_id, policy=name, t=t, view=int(view), cost=cst, spent=spent, **row))
    return pd.concat(curves, ignore_index=True), pd.DataFrame(tts), pd.DataFrame(acts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="fn", choices=["file", "fn"])
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--variant", default="yesno")
    ap.add_argument("--features", default="full", choices=["full", "lexical"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--subset", default="dev", choices=["dev", "prompt_dev"])
    ap.add_argument("--out", default="")
    ap.add_argument("--eval-split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-missing", action="store_true", help="development only: replay just the issues that have judgments")
    ap.add_argument("--packed", action="store_true",
                    help="load episodes from release/episodes/ (no snapshots, indexes or judge caches needed)")
    ap.add_argument("--cost-model", default="full", choices=["full", "cached"],
                    help="full: every prompt token is billed; cached: the issue prefix is billed once per issue")
    args = ap.parse_args()
    data.require_freeze(args.eval_split)
    t0 = time.time()
    inst, episodes = env.load_split("dev", args.level, args.tag, args.variant, args.packed, args.workers,
                                    args.allow_missing and args.eval_split == "dev")
    if args.subset == "prompt_dev":
        keep = inst["prompt_dev"].to_numpy(dtype=bool)
        inst, episodes = inst[keep].reset_index(drop=True), [e for e, k in zip(episodes, keep) if k]
    folds = inst["fold"].to_numpy()
    metas = [inst]
    if args.eval_split == "test":
        test_inst, test_eps = env.load_split("test", args.level, args.tag, args.variant, args.packed, args.workers)
        metas.append(test_inst)
        plan = [(-1, episodes, test_eps)]                 # one fit on all development issues
    else:
        plan = [(int(k), [e for e, f in zip(episodes, folds) if f != k], [e for e, f in zip(episodes, folds) if f == k])
                for k in sorted(set(folds))]
    print(f"[{args.level}] {len(episodes)} episodes in {time.time() - t0:.0f}s; mean pool {np.mean([e.n for e in episodes]):.0f}, "
          f"groups {np.mean([e.G for e in episodes]):.0f}, candidates with an outline "
          f"{np.mean([np.mean(e.grp >= 0) for e in episodes]):.2f}, gold in pool "
          f"{sum(e.gold.sum() for e in episodes) / sum(e.n_gold for e in episodes):.3f}", flush=True)

    G["prefix"] = {}
    if args.cost_model == "cached":
        meta = pd.concat(metas, ignore_index=True)
        if "prefix_tokens" in meta.columns:               # packed release files carry it
            G["prefix"] = dict(zip(meta["instance_id"], meta["prefix_tokens"].astype(float)))
        else:
            issues = views.load_issues()
            G["prefix"] = {e.instance_id: views.prefix_tokens(issues[e.instance_id]) for _, _, held in plan for e in held}
        print(f"cached-prefix cost model: mean shared prefix {np.mean(list(G['prefix'].values())):.0f} tokens", flush=True)
    all_curves, all_tts, all_acts, summaries = [], [], [], {}
    todo = args.policies.split(",")
    need = {"full"} | {POLICIES[p][1] for p in todo} | {POLICIES[p][3] for p in todo if len(POLICIES[p]) > 3}
    make = {"full": dict(use_struct=True), "nostruct": dict(use_struct=False), "norel": dict(use_struct=True, use_relative=False)}
    for k, train, test in plan:
        seed = max(int(k), 0)
        beliefs = {name: Belief(args.level, args.features, seed=seed, **make[name]).fit(train) for name in make if name in need}
        summaries[int(k)] = beliefs["full"].summary()
        G.update(episodes=test, beliefs=beliefs, policies=todo)
        with Pool(min(args.workers, len(test))) as pool:
            res = pool.map(_work, range(len(test)), chunksize=1)
        for c, t, a in res:
            c["fold"], t["fold"] = int(k), int(k)
            all_curves.append(c)
            all_tts.append(t)
            all_acts.append(a)
        print(f"fold {k}: train {len(train)} test {len(test)}  {time.time() - t0:.0f}s", flush=True)

    stem = args.out or (f"{args.level}_{args.tag}_{args.features}" + ("_cached" if args.cost_model == "cached" else "")
                        + ("_test" if args.eval_split == "test" else ""))
    out = data.ROOT / "results"
    out.mkdir(exist_ok=True)
    curves = pd.concat(all_curves, ignore_index=True)
    curves.to_parquet(out / f"curves_{stem}.parquet")
    pd.concat(all_tts, ignore_index=True).to_parquet(out / f"tts_{stem}.parquet")
    pd.concat(all_acts, ignore_index=True).to_parquet(out / f"actions_{stem}.parquet")
    (out / f"belief_{stem}.json").write_text(json.dumps(summaries, indent=1))

    zero = ["bm25", "dense", "prior"]
    flat = curves[curves["policy"].isin(zero)].groupby("policy")[SHOW].mean()
    print("\nzero-token rankings (prior = learned fusion of free features):\n", (flat * 100).round(1).to_string())
    c = curves[~curves["policy"].isin(zero)]
    for metric in SHOW:
        piv = c[c["budget"].isin([2000, 4000, 8000, 16000, 32000, 64000])].pivot_table(index="policy", columns="budget", values=metric)
        auc = c[(c["budget"] >= 1000)].groupby("policy")[metric].mean().rename("AUC")
        print(f"\n{metric} (belief ranker) by budget:\n", (pd.concat([piv, auc], axis=1) * 100).round(1).sort_values("AUC", ascending=False).to_string())
    piv = c[c["budget"].isin([2000, 8000, 32000, 64000])].pivot_table(index="policy", columns="budget", values="n_mrr")
    print("\nMRR with the classic judge-sort ranker:\n", (piv * 100).round(1).to_string())
    print("\nbelief (fold 0):", json.dumps({k: v for k, v in summaries[min(summaries)].items() if k != "prior"}))
    print(f"\ntotal {time.time() - t0:.0f}s -> results/*_{stem}.*")


if __name__ == "__main__":
    main()
