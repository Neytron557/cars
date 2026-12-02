"""Pack the cached judgments into release/episodes/ (and the reranker's outputs into
release/listwise_{split}.json.gz) so that every replay and the reranker table can be
reproduced without snapshots, indexes or a GPU (this is what the Colab notebook loads).

  python3 scripts/14_export_episodes.py                 # development split
  python3 scripts/14_export_episodes.py --split test    # only after FREEZE.md (the pack contains gold labels)
"""
import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

from cars import data, env, judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    data.require_freeze(args.split)
    inst = data.load_instances(args.split)
    ids = inst["instance_id"].tolist()
    env.PACK.parent.mkdir(parents=True, exist_ok=True)      # creation dates of all issues, for the "recent issues" robustness check
    data.load_locbench()[["instance_id", "created_at"]].to_parquet(env.PACK.parent / "issue_dates.parquet")
    for level in ("file", "fn"):
        tags = []
        for tag in sorted(p.name for p in judge.JUDGE.iterdir() if p.is_dir()):
            files = all(judge.out_path(tag, "yesno", i).exists() for i in ids)
            fns = all(judge.fn_out_path(tag, i).exists() for i in ids)
            if level == "file" and files:
                import pandas as pd
                views_present = set(pd.read_parquet(judge.out_path(tag, "yesno", ids[0]), columns=["view"])["view"])
                if views_present >= {"skim", "read"}:      # a judge with outlines only cannot replay the file level
                    tags.append(tag)
            if level == "fn" and files and fns:
                tags.append(tag)
        if not tags:
            continue
        path = env.pack_episodes(inst, args.split, level, tags, args.workers)
        env._PACKS.clear()
        for tag in tags:                                    # round-trip check: the pack must give back exactly what was cached
            eps, meta = env.load_packed(args.split, level, tag)
            ref = env.load_episodes(inst.head(8), tag, "yesno", level, workers=8)
            for a, b in zip(eps[:8], ref):
                assert a.names == b.names and np.array_equal(a.A1, b.A1) and np.array_equal(a.gold, b.gold)
                for k in ("robs", "rcost", "gobs", "gcost"):
                    assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), (tag, a.instance_id, k)
        print(f"{path.name}: {len(eps)} issues, judges {tags}, {path.stat().st_size / 1e6:.1f} MB")
    # the reranker's outputs, so that its table can be re-scored without a GPU
    from cars import listwise, listwise_pack

    if any(listwise.cand_path(i, "dense").exists() for i in ids[:5]):
        d = listwise_pack.pack(args.split)
        print(f"{listwise_pack.path(args.split).name}: {len(d['rankings'])} issues, sources {sorted({s for v in d['rankings'].values() for s in v})}, "
              f"{listwise_pack.path(args.split).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
