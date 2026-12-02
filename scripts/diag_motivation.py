"""Measurements behind the problem statement (development pool, no LLM calls):
how deep gold files sit in first-stage rankings, how much inspection cost
varies between files, how clustered top candidates are, and how often a missed
gold file is a structural neighbour of a top-ranked file.
"""
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pandas as pd

from cars import data, dense, repo_index, views


def main():
    inst = data.load_instances("dev")
    rows, costs, depth = [], [], []
    for r in inst.itertuples():
        idx = repo_index.load_index(r.instance_id)
        d, _ = dense.load_dense(r.instance_id)
        n = len(idx["paths"])
        p2i = {p: i for i, p in enumerate(idx["paths"])}
        gold = np.array([p2i[g] for g in r.gold])
        adj = repo_index.neighbors(idx)
        dirs = np.array([p.rsplit("/", 1)[0] if "/" in p else "" for p in idx["paths"]])
        v = pd.read_parquet(views.VIEWS / f"{r.instance_id}.parquet")
        rd = v[v["view"] == "read"]
        costs.append(pd.DataFrame(dict(instance_id=r.instance_id, read=rd["view_tokens"].to_numpy(),
                                       skim=v.loc[v["view"] == "skim", "view_tokens"].to_numpy(),
                                       full=rd["file_tokens_est"].to_numpy())))
        for name, s in (("bm25", idx["bm25"]), ("dense", d)):
            order = np.argsort(-s, kind="stable")
            rank = np.empty(n, dtype=int)
            rank[order] = np.arange(1, n + 1)
            top5, top10 = order[:5], order[:10]
            for g in gold:
                depth.append(dict(instance_id=r.instance_id, retriever=name, rank=int(rank[g]), n_gold=len(gold)))
            missed = gold[rank[gold] > 5]
            near_imp = [bool(np.isin(adj[g], top5).any()) for g in missed]
            near_dir = [bool((dirs[top5] == dirs[g]).any()) for g in missed]
            # chance level: the same test for a random non-gold file ranked 6..100
            ctrl = order[5:100]
            ctrl = ctrl[~np.isin(ctrl, gold)]
            c_imp = float(np.mean([np.isin(adj[c], top5).any() for c in ctrl])) if len(ctrl) else np.nan
            c_dir = float(np.mean([(dirs[top5] == dirs[c]).any() for c in ctrl])) if len(ctrl) else np.nan
            dir_counts = pd.Series(dirs[top10]).value_counts()
            rows.append(dict(
                instance_id=r.instance_id, retriever=name, category=r.category, n_gold=len(gold), n_files=n,
                n_missed=len(missed), missed_near_imp=int(np.sum(near_imp)), missed_near_dir=int(np.sum(near_dir)),
                missed_near_any=int(np.sum(np.array(near_imp) | np.array(near_dir))) if len(missed) else 0,
                ctrl_imp=c_imp, ctrl_dir=c_dir,
                top10_modal_dir_share=float(dir_counts.iloc[0] / len(top10)), top10_n_dirs=int(len(dir_counts)),
            ))
    df, cost, depth = pd.DataFrame(rows), pd.concat(costs, ignore_index=True), pd.DataFrame(depth)
    out = data.ROOT / "results"
    df.to_parquet(out / "motivation_issue.parquet")
    cost.to_parquet(out / "motivation_cost.parquet")
    depth.to_parquet(out / "motivation_depth.parquet")

    summary = {}
    for name in ("bm25", "dense"):
        d_ = df[df.retriever == name]
        dep = depth[depth.retriever == name]
        nm = d_["n_missed"].sum()
        summary[name] = dict(
            gold_files=int(len(dep)),
            gold_in_top1=float((dep["rank"] <= 1).mean()), gold_in_top5=float((dep["rank"] <= 5).mean()),
            gold_in_top20=float((dep["rank"] <= 20).mean()), gold_beyond_50=float((dep["rank"] > 50).mean()),
            missed_gold_files=int(nm),
            missed_import_neighbour_of_top5=float(d_["missed_near_imp"].sum() / max(nm, 1)),
            missed_same_dir_as_top5=float(d_["missed_near_dir"].sum() / max(nm, 1)),
            missed_structurally_near_top5=float(d_["missed_near_any"].sum() / max(nm, 1)),
            chance_import_neighbour=float(d_["ctrl_imp"].mean()), chance_same_dir=float(d_["ctrl_dir"].mean()),
            top10_modal_dir_share=float(d_["top10_modal_dir_share"].mean()),
            top10_distinct_dirs=float(d_["top10_n_dirs"].mean()),
        )
    q = cost["read"].quantile([0.1, 0.5, 0.9])
    qf = cost["full"].quantile([0.1, 0.5, 0.9])
    summary["cost"] = dict(read_p10=float(q[0.1]), read_p50=float(q[0.5]), read_p90=float(q[0.9]),
                           skim_mean=float(cost["skim"].mean()), read_mean=float(cost["read"].mean()),
                           full_file_p10=float(qf[0.1]), full_file_p50=float(qf[0.5]), full_file_p90=float(qf[0.9]),
                           full_file_mean=float(cost["full"].mean()),
                           candidates_per_issue=float(len(cost) / inst.shape[0]))
    (out / "motivation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
