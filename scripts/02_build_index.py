"""Index every snapshot of a split (definitions, import graph, BM25,
issue-mention features). The test split is refused before the stage-1 freeze.

Usage: python3 scripts/02_build_index.py [--workers 48] [--split dev]
"""
import argparse
import time
from multiprocessing import Pool

from cars import data, repo_index


def work(args):
    iid, issue = args
    try:
        return repo_index.build_index(iid, issue)
    except Exception as e:
        return {"instance_id": iid, "status": f"error {type(e).__name__}: {str(e)[:200]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    data.require_stage1(args.split)
    inst = data.load_instances(args.split)
    jobs = list(zip(inst["instance_id"], inst["problem_statement"]))
    t = time.time()
    done, errors = 0, []
    with Pool(args.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(work, jobs):
            done += 1
            if r["status"].startswith("error"):
                errors.append(r)
            if done % 25 == 0 or done == len(jobs):
                print(f"  indexed {done}/{len(jobs)}  {time.time() - t:.0f}s  errors={len(errors)}", flush=True)
    print("errors:", errors)
    print(f"index wall-clock: {time.time() - t:.0f}s for {len(jobs)} snapshots on {args.workers} workers")


if __name__ == "__main__":
    main()
