"""Zero-token retriever diagnostics on the development pool (gate G0/G1)."""
import os
import sys

import numpy as np
import pandas as pd

from cars import data, dense, repo_index, views


def rank_metrics(scores, gold_idx):
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), dtype=int)
    rank[order] = np.arange(1, len(scores) + 1)
    gr = np.sort(rank[gold_idx])
    return dict(hit1=gr[0] <= 1, hit5=gr[0] <= 5, hit10=gr[0] <= 10, acc5=(gr <= 5).all(), acc10=(gr <= 10).all(),
                mrr=1.0 / gr[0], recall5=(gr <= 5).mean(), first=gr[0], last=gr[-1])


def main():
    inst = data.load_instances("dev")
    have_dense = (dense.DENSE).exists()
    rows = []
    for r in inst.itertuples():
        idx = repo_index.load_index(r.instance_id)
        p2i = {p: i for i, p in enumerate(idx["paths"])}
        gi = np.array([p2i[g] for g in r.gold])
        base = dict(instance_id=r.instance_id, category=r.category, n_gold=len(gi), n_files=len(idx["paths"]))
        rows.append(dict(base, method="bm25", **rank_metrics(idx["bm25"], gi)))
        boost = idx["bm25"] / max(idx["bm25"].max(), 1e-6) + 0.5 * (idx["mention_path"] > 0) + 0.2 * np.minimum(idx["mention_sym"], 2)
        rows.append(dict(base, method="bm25+mentions", **rank_metrics(boost, gi)))
        if have_dense and (dense.DENSE / f"{r.instance_id}.npz").exists():
            d, _ = dense.load_dense(r.instance_id)
            rows.append(dict(base, method="dense", **rank_metrics(d, gi)))
            fused = views.rrf(idx["bm25"], d) + 0.02 * (idx["mention_path"] > 0) + 0.01 * np.minimum(idx["mention_sym"], 2)
            rows.append(dict(base, method="rrf+mentions", **rank_metrics(fused, gi)))
            pool = views.build_pool(idx, d)
            rows.append(dict(base, method="pool", pool=len(pool), pool_recall=np.isin(gi, pool).mean(), pool_all=np.isin(gi, pool).all()))
    df = pd.DataFrame(rows)
    df.to_parquet(data.ROOT / "results" / "diag_prior.parquet")
    cols = ["hit1", "hit5", "hit10", "acc5", "acc10", "mrr", "recall5"]
    m = df[df.method != "pool"].copy()
    m[cols] = m[cols].astype(float)
    print(f"development pool: {inst.shape[0]} issues")
    print((m.groupby("method")[cols].mean() * 100).round(1).to_string())
    print("\nmedian rank of first gold:", m.groupby("method")["first"].median().to_dict())
    print("gold first-rank > 50:", (m.assign(deep=m["first"] > 50).groupby("method")["deep"].mean() * 100).round(1).to_dict())
    if (df.method == "pool").any():
        p = df[df.method == "pool"].copy()
        p[["pool", "pool_recall", "pool_all"]] = p[["pool", "pool_recall", "pool_all"]].astype(float)
        print(f"\npool size mean {p['pool'].mean():.0f} (min {p['pool'].min():.0f}, max {p['pool'].max():.0f}); "
              f"gold-file recall of pool {p['pool_recall'].mean() * 100:.1f}%, issues fully covered {p['pool_all'].mean() * 100:.1f}%")
    print("\nby category (acc5):")
    print((m.groupby(["method", "category"])["acc5"].mean().unstack() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
