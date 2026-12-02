"""Dense retrieval stages. Run inside the container.

  python3 scripts/03_dense.py chunks --workers 48
  CUDA_VISIBLE_DEVICES=k python3 scripts/03_dense.py embed --shard k --nshards N
  CUDA_VISIBLE_DEVICES=0 python3 scripts/03_dense.py score
"""
import argparse
import time
from multiprocessing import Pool

from cars import data, dense


def _chunks(iid):
    try:
        return dense.write_chunks(iid)
    except Exception as e:
        return {"instance_id": iid, "status": f"error {type(e).__name__}: {str(e)[:200]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["chunks", "embed", "score"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    data.require_stage1(args.split)
    inst = data.load_instances(args.split)
    t = time.time()
    if args.stage == "chunks":
        n, errs = 0, []
        with Pool(args.workers, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(_chunks, inst["instance_id"].tolist()):
                n += r.get("chunks", 0)
                if r["status"].startswith("error"):
                    errs.append(r)
        print(f"chunks written ({n} new) errors={errs}  {time.time() - t:.0f}s", flush=True)
        uni = dense.merge_unique(inst["instance_id"].tolist(), args.split)
        print(f"unique chunks: {len(uni)}  total chars {uni['n_chars'].sum() / 1e9:.2f}G  {time.time() - t:.0f}s")
    elif args.stage == "embed":
        dense.embed_shard(args.shard, args.nshards, args.split)
        print(f"shard {args.shard}/{args.nshards} done in {time.time() - t:.0f}s")
    else:
        dense.score_instances(inst)
        print(f"scored {len(inst)} instances in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
