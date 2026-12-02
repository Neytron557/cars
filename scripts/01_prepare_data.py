"""Download Loc-Bench and repository snapshots, extract gold, make the split.

Usage (inside the container):  python3 scripts/01_prepare_data.py [--workers 12]
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from cars import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    df = data.load_locbench()
    print(f"Loc-Bench rows: {len(df)}  repos: {df['repo'].nunique()}", flush=True)

    status = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {
            ex.submit(data.fetch_snapshot, r.repo, r.base_commit, r.instance_id): r.instance_id
            for r in df.itertuples()
        }
        for i, f in enumerate(as_completed(futs), 1):
            status[futs[f]] = f.result()
            if i % 25 == 0 or i == len(futs):
                kinds = Counter(s.split()[0] for s in status.values())
                print(f"  snapshots {i}/{len(futs)} {dict(kinds)}", flush=True)
    (data.DATA / "snapshot_status.json").write_text(json.dumps(status, indent=1))
    bad = {k: v for k, v in status.items() if not v.startswith(("ok", "cached"))}
    print(f"snapshot failures: {len(bad)}", bad if len(bad) < 20 else "", flush=True)

    inst = data.build_instances(df)
    inst.to_parquet(data.DATA / "instances.parquet")
    ok = inst[inst["excluded"].fillna("") == ""]
    print("\n== exclusions ==")
    print(inst["excluded"].fillna("").replace("", "kept").value_counts().to_string())
    print("\n== split sizes ==")
    print(ok.groupby("split").agg(n=("instance_id", "size"), repos=("repo", "nunique")).to_string())
    print("\n== dev folds ==")
    dev = ok[ok["split"] == "dev"]
    print(dev.groupby("fold").agg(n=("instance_id", "size"), repos=("repo", "nunique")).to_string())
    print("\n== category by split ==")
    print(ok.groupby(["split", "category"]).size().unstack(0).to_string())
    ng = ok["gold"].map(len)
    print(f"\ngold files/issue: mean {ng.mean():.2f}, single-file {(ng == 1).mean():.3f}")
    same = (ok["gold"].map(sorted).map(tuple) == ok["gold_patch"].map(sorted).map(tuple)).mean()
    print(f"official gold == all modified .py files in patch: {same:.3f}")
    print(f"issues with some official gold file missing at base commit: {(ok['n_gold_missing'] > 0).sum()}")
    print(f"median .py files per snapshot: {int(ok['n_py_files'].median())}, max {ok['n_py_files'].max()}")


if __name__ == "__main__":
    main()
