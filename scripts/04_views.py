"""Build candidate pools and evidence views for the development pool.

Usage: python3 scripts/04_views.py [--workers 32]
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cars import data, views


def _views(args):
    iid, issue = args
    try:
        r = views.build_views(iid, issue)
    except Exception as e:
        return {"instance_id": iid, "status": f"error {type(e).__name__}: {str(e)[:300]}"}
    r["issue_view"] = views.issue_view(issue)
    r["issue_tokens"] = views.ntok(r["issue_view"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    data.require_stage1(args.split)
    inst = data.load_instances(args.split)
    t = time.time()
    with Pool(args.workers, maxtasksperchild=8) as pool:
        res = list(pool.imap_unordered(_views, list(zip(inst["instance_id"], inst["problem_statement"]))))
    errs = [r for r in res if r["status"].startswith("error")]
    print("errors:", errs)
    ok = [r for r in res if not r["status"].startswith("error")]
    pd.DataFrame([{k: r[k] for k in ("instance_id", "issue_view", "issue_tokens")} for r in ok]).to_parquet(
        views.issues_path(args.split))
    stats = []
    for r in ok:
        v = pd.read_parquet(views.VIEWS / f"{r['instance_id']}.parquet", columns=["file_idx", "view", "view_tokens"])
        stats.append(dict(pool=v["file_idx"].nunique(),
                          skim=v.loc[v["view"] == "skim", "view_tokens"].mean(),
                          read=v.loc[v["view"] == "read", "view_tokens"].mean(),
                          total=v["view_tokens"].sum(), issue=r["issue_tokens"]))
    s = pd.DataFrame(stats)
    print(s.describe().round(1).to_string())
    est = (s["total"] + 2 * s["pool"] * (s["issue"] + 70)).sum()
    print(f"estimated judge tokens for both views, all issues: {est / 1e6:.0f}M   wall {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
