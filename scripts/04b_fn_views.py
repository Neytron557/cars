"""Function-level pools, prior features and read views for the development pool."""
import argparse
import os
import time
from multiprocessing import Pool

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd

from cars import data, fnlevel


def _w(args):
    try:
        return fnlevel.build_fn(*args)
    except Exception as e:
        return {"instance_id": args[0], "status": f"error {type(e).__name__}: {str(e)[:300]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    data.require_stage1(args.split)
    inst = data.load_instances(args.split)
    df = data.load_locbench().set_index("instance_id")
    t = time.time()
    with Pool(args.workers, maxtasksperchild=6) as pool:
        res = list(pool.imap_unordered(_w, list(zip(inst["instance_id"], inst["problem_statement"]))))
    print("errors:", [r for r in res if r["status"].startswith("error")])
    if args.split != "dev":      # no gold-based statistics on sealed data
        print(f"built {len(res)} function pools; wall {time.time() - t:.0f}s")
        return
    rows = []
    for r in inst.itertuples():
        p = pd.read_parquet(fnlevel.FN / f"{r.instance_id}.parquet", columns=["key", "view_tokens", "file_idx"])
        gold = set(df.loc[r.instance_id, "edit_functions"])
        rows.append(dict(pool=len(p), files=p["file_idx"].nunique(), tokens=p["view_tokens"].mean(), n_gold=len(gold),
                         in_pool=len(gold & set(p["key"]))))
    s = pd.DataFrame(rows)
    print(s[["pool", "files", "tokens", "n_gold"]].describe().round(1).loc[["mean", "min", "50%", "max"]].to_string())
    print(f"gold-function recall of the pool: {s['in_pool'].sum() / s['n_gold'].sum():.3f}; "
          f"issues fully covered: {(s['in_pool'] == s['n_gold']).mean():.3f}; wall {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
