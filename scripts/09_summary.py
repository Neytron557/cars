"""Numbers behind the results slide, computed from results/ (nothing typed by hand).

  python3 scripts/09_summary.py --stem fn_qwen7b_full
Writes results/summary_{stem}.json and prints a compact report.
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd

from cars import data
from cars import eval as ev

RES = data.ROOT / "results"


RECENT = "2024-10-31"      # issues created after this date post-date the training data of the judges we use
PAIRS = (("rank_skim", "rank_read"), ("cascade_all", "rank_read"), ("cascade_all", "rank_skim"))   # contrasts between fixed schedules


def recent_ids() -> set:
    """Issues created after RECENT (from the benchmark's `created_at`, or the copy shipped in release/)."""
    p = data.ROOT / "release" / "issue_dates.parquet"
    d = pd.read_parquet(p) if p.exists() else data.load_locbench()[["instance_id", "created_at"]]
    when = pd.to_datetime(d["created_at"], unit="ms", utc=True)
    return set(d.loc[when > pd.Timestamp(RECENT, tz="UTC"), "instance_id"])


def summarize(stem: str, metric: str = "b_mrr", rankers_from: str = "", recent: bool = False) -> dict:
    # on the test split the baseline rankers are the ones chosen on the development pool
    rankers = json.loads((RES / f"summary_{rankers_from}.json").read_text())["baseline_ranker"] if rankers_from else None
    c = pd.read_parquet(RES / f"curves_{stem}.parquet")
    if recent:      # robustness: only issues created after the judges' training data; rankers stay as chosen on all issues
        rankers = rankers or json.loads((RES / f"summary_{stem}.json").read_text())["baseline_ranker"]
        c = c[c["instance_id"].isin(recent_ids())].reset_index(drop=True)
    c, used = ev.credit_best_ranker(c, rankers=rankers)
    clusters = c.drop_duplicates("instance_id").set_index("instance_id")["repo"]
    meta = c.drop_duplicates("instance_id")
    out = dict(stem=stem, metric=metric, issues=int(len(meta)), repos=int(meta["repo"].nunique()),
               pool_mean=float(meta["pool"].mean()),
               gold_in_pool=float(meta["gold_in_pool"].sum() / meta["n_gold"].sum()),
               multi_target_share=float((meta["n_gold"] > 1).mean()), baseline_ranker=used)
    for z in ("bm25", "dense", "prior"):
        d = c[c.policy == z]
        out[f"{z}_zero_token"] = {m[2:]: float(d[m].mean()) for m in ("b_hit1", "b_mrr", "b_acc5", "b_acc10", "b_recall5", "b_recall10")}
    pols = [p for p in c.policy.unique() if p not in ("bm25", "dense", "prior")]
    auc = {p: ev.anytime_auc(c[c.policy == p], metric) for p in pols}
    out["anytime_auc"] = {p: float(a.mean()) for p, a in sorted(auc.items(), key=lambda kv: -kv[1].mean())}
    out["final_64k"] = {p: float(c[(c.policy == p) & (c.budget == c.budget.max())][metric].mean()) for p in pols}
    out["at_budget"] = {str(b): {p: float(c[(c.policy == p) & (c.budget == b)][metric].mean()) for p in pols}
                        for b in (2000, 4000, 8000, 16000, 32000)}
    # the other metrics as plain means (the paired intervals below are for the main metric)
    out["other_metrics"] = {
        p: {m[2:]: dict(anytime=float(ev.anytime_auc(c[c.policy == p], m).mean()),
                        final=float(c[(c.policy == p) & (c.budget == c.budget.max())][m].mean()))
            for m in ("b_hit1", "b_acc5", "b_acc10", "b_recall10")} for p in pols}
    out["paired_auc_pairs"] = {}
    for a, b in PAIRS:
        if a in auc and b in auc:
            d = ev.paired_bootstrap(auc[a], auc[b], clusters, n_boot=5000)
            out["paired_auc_pairs"][f"{a} - {b}"] = dict(diff=d[0], lo=d[1], hi=d[2], p_better=d[3])
    out["paired_auc_vs_cars"] = {}
    if "cars" in auc:
        # what the judge adds in total: CARS at the largest budget against the zero-token prior
        top = c[(c.policy == "cars") & (c.budget == c.budget.max())].set_index("instance_id")[metric]
        d = ev.paired_bootstrap(top, c[c.policy == "prior"].set_index("instance_id")[metric], clusters, n_boot=5000)
        out["paired_final_vs_prior"] = dict(diff=d[0], lo=d[1], hi=d[2])
        for p in pols:
            if p != "cars":
                d = ev.paired_bootstrap(auc["cars"], auc[p], clusters, n_boot=5000)
                out["paired_auc_vs_cars"][p] = dict(diff=d[0], lo=d[1], hi=d[2], p_better=d[3])
        out["paired_at_budget_vs_rank"] = {}
        for b in (2000, 4000, 8000, 16000, 32000, 64000):
            a = c[(c.policy == "cars") & (c.budget == b)].set_index("instance_id")[metric]
            r = c[(c.policy == "rank_read") & (c.budget == b)].set_index("instance_id")[metric]
            d = ev.paired_bootstrap(a, r, clusters, n_boot=5000)
            out["paired_at_budget_vs_rank"][str(b)] = dict(diff=d[0], lo=d[1], hi=d[2])
        # tokens to reach what rank-order reaches at 16k and at 64k
        out["tokens_to_match_rank"] = {}
        for ref_b in (16000, 64000):
            target = c[(c.policy == "rank_read") & (c.budget == ref_b)][metric].mean()
            row = {}
            for p in ("cars", "cascade", "cascade_all", "rank_skim", "gar", "rank_read"):
                if p in pols:
                    d = c[(c.policy == p) & (c.budget > 0)].groupby("budget")[metric].mean()
                    ok = d[d >= target - 1e-9]
                    row[p] = int(ok.index[0]) if len(ok) else None
            out["tokens_to_match_rank"][str(ref_b)] = dict(target=float(target), **row)
    bpath = RES / f"belief_{stem}.json"
    if bpath.exists():
        b = json.loads(bpath.read_text())
        keys = list(next(iter(b.values()))["struct"].keys())
        out["belief_struct_mean"] = {k: float(np.mean([f["struct"][k] for f in b.values()])) for k in keys}
        keys = list(next(iter(b.values()))["own"].keys())
        out["belief_own_mean"] = {k: float(np.mean([f["own"][k] for f in b.values()])) for k in keys}
    apath = RES / f"actions_{stem}.parquet"
    if apath.exists():
        a = pd.read_parquet(apath)
        a = a[a.policy == "cars"]
        if len(a):
            out["cars_actions"] = dict(
                share_outline_tokens=float(a.loc[a["view"] == 0, "cost"].sum() / a["cost"].sum()),
                share_outline_tokens_first_8k=float(a.loc[(a["view"] == 0) & (a["spent"] <= 8000), "cost"].sum()
                                                    / max(a.loc[a["spent"] <= 8000, "cost"].sum(), 1)),
                mean_outline_cost=float(a.loc[a["view"] == 0, "cost"].mean()), mean_read_cost=float(a.loc[a["view"] == 1, "cost"].mean()),
                mean_group_size=float(a.loc[a["view"] == 0, "group_size"].mean()))
    (RES / f"summary_{stem}{'_recent' if recent else ''}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="fn_qwen7b_full")
    ap.add_argument("--metric", default="b_mrr")
    ap.add_argument("--rankers-from", default="", help="stem of the development summary that fixes each baseline's ranker")
    ap.add_argument("--recent", action="store_true", help=f"only issues created after {RECENT}; writes summary_<stem>_recent.json")
    args = ap.parse_args()
    s = summarize(args.stem, args.metric, args.rankers_from, args.recent)
    pr = lambda d: {k: round(v * 100, 1) if isinstance(v, float) else v for k, v in d.items()}
    print(f"{args.stem}{f' (created after {RECENT})' if args.recent else ''}: {s['issues']} issues / {s['repos']} repos, "
          f"pool {s['pool_mean']:.0f}, gold in pool {s['gold_in_pool']:.3f}")
    print("prior:", pr(s["prior_zero_token"]), "\ndense:", pr(s["dense_zero_token"]))
    print("anytime AUC:", pr(s["anytime_auc"]))
    print("final 64k:", pr({k: s["final_64k"][k] for k in list(s["anytime_auc"])[:8]}))
    for p, d in s.get("paired_auc_vs_cars", {}).items():
        print(f"  CARS - {p:22s} {d['diff'] * 100:+.2f}  [{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}]  P(>0)={d['p_better']:.3f}")
    for k, d in s.get("paired_auc_pairs", {}).items():
        print(f"  {k:29s} {d['diff'] * 100:+.2f}  [{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}]  P(>0)={d['p_better']:.3f}")
    if "paired_final_vs_prior" in s:
        d = s["paired_final_vs_prior"]
        print(f"  CARS at 64k - prior           {d['diff'] * 100:+.2f}  [{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}]")
    for b, d in s.get("paired_at_budget_vs_rank", {}).items():
        print(f"  CARS - rank_read @ {b:>6}: {d['diff'] * 100:+.2f}  [{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}]")
    print("tokens to match rank-order:", s.get("tokens_to_match_rank"))
    print("belief struct:", {k: round(v, 2) for k, v in s.get("belief_struct_mean", {}).items()})
    print("belief own:", {k: round(v, 2) for k, v in s.get("belief_own_mean", {}).items()})
    print("cars actions:", s.get("cars_actions"))


if __name__ == "__main__":
    main()
