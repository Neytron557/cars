"""Published listwise reranker (SweRankLLM-Small) as a state-of-the-art baseline,
and the hybrid in which CARS narrows the candidates before one listwise window.

  python3 scripts/13_listwise.py cand                                  # CPU: dense candidates (the published setup)
  python3 scripts/13_listwise.py sources                               # CPU: our prior and CARS rankings as first stages
  CUDA_VISIBLE_DEVICES=0 python3 scripts/13_listwise.py rerank --source dense --top 100,10,20,50 --shard 0 --nshards 7
  python3 scripts/13_listwise.py score                                 # results/listwise_{split}.parquet

Sources (first-stage rankings whose head is reranked):
  dense              every function of the snapshot by SweRankEmbed-Small
  prior_lexical/full the function pool in the order of our free prior (weak / strong)
  cars_<prior>_<B>   the pool in CARS's belief order after at most B tokens of the Qwen-7B judge; only its top 10 is
                     reranked (one window). Its token count includes what CARS spent.
`rerank` never reads gold. `score` on the test split is refused until FREEZE.md exists.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from cars import data, listwise

TOPS = (0, 10, 20, 50, 100)
HYBRID_BUDGETS = (4000, 8000)      # 4000 is the pre-declared configuration, 8000 a sensitivity check
G = {}


def _rank_one(k):
    """Our own first-stage rankings for one issue: {source: (keys best first, judge tokens spent)}."""
    from cars import eval as ev
    from cars import policies

    ep, bel, feats = G["episodes"][k], G["belief"], G["features"]
    out = {f"prior_{feats}": ([ep.names[j] for j in np.argsort(-bel.l0(ep.X), kind="stable")], 0.0)}
    for B in HYBRID_BUDGETS:
        actions = ev.run_policy(ep, policies.cars, bel, bel, max_budget=B)
        order = np.argsort(-ev.final_scores(ep, actions, bel), kind="stable")
        out[f"cars_{feats}_{B}"] = ([ep.names[j] for j in order], float(sum(c for _, _, c in actions)))
    for source, (keys, extra) in out.items():
        listwise.write_ranked_candidates(ep.instance_id, source, keys, top=100 if source.startswith("prior") else 10, extra_tokens=extra)
    return ep.instance_id


def sources(split, workers):
    from cars import env
    from cars.belief import Belief

    for feats in ("lexical", "full"):
        dev, dev_eps = env.load_split("dev", "fn", "qwen7b", workers=workers)
        if split == "dev":
            folds = dev["fold"].to_numpy()
            plan = [(int(k), [e for e, f in zip(dev_eps, folds) if f != k], [e for e, f in zip(dev_eps, folds) if f == k]) for k in sorted(set(folds))]
        else:
            plan = [(0, dev_eps, env.load_split("test", "fn", "qwen7b", workers=workers)[1])]
        n = 0
        for k, train, held in plan:
            G.update(episodes=held, belief=Belief("fn", feats, use_struct=True, seed=k).fit(train), features=feats)
            with Pool(min(workers, len(held))) as pool:
                n += len(pool.map(_rank_one, range(len(held)), chunksize=1))
        print(f"{split}/{feats}: first-stage rankings written for {n} issues", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cand", "sources", "rerank", "score"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--source", default="dense")
    ap.add_argument("--top", default="100", help="comma-separated numbers of candidates to rerank")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0, help="first N issues only (smoke test)")
    ap.add_argument("--packed", action="store_true", help="score: read the reranker outputs from release/listwise_{split}.json.gz")
    ap.add_argument("--out", default="", help="score: write results/listwise_{split}_{out}.* (used by the notebook to compare)")
    args = ap.parse_args()
    data.require_stage1(args.split)
    inst = data.load_instances(args.split)
    if args.limit:
        inst = inst.head(args.limit)
    ids = inst["instance_id"].tolist()

    if args.stage == "cand":
        t0 = time.time()
        with Pool(args.workers) as pool:
            res = pool.map(listwise.build_candidates, ids, chunksize=2)
        print(pd.Series([r["status"] for r in res]).value_counts().to_string(), f"\n{time.time() - t0:.0f}s")

    elif args.stage == "sources":
        sources(args.split, args.workers)

    elif args.stage == "rerank":
        try:
            from ftfy import fix_text
        except ImportError:
            fix_text = lambda s: s
        mine = [iid for k, iid in enumerate(ids) if k % args.nshards == args.shard]
        queries = dict(zip(inst["instance_id"], inst["problem_statement"]))
        tok, model = listwise.load()
        t0 = time.time()
        for source in args.source.split(","):
            for top in [int(x) for x in args.top.split(",")]:
                listwise.rerank(tok, model, mine, queries, top, fix=fix_text, source=source,
                                log=lambda m: print(f"{m}  shard {args.shard}  {time.time() - t0:.0f}s", flush=True))
        print(f"shard {args.shard} done in {time.time() - t0:.0f}s", flush=True)

    else:
        data.require_freeze(args.split)
        if args.packed:         # the notebook: rankings and gold functions from the release file
            from cars import listwise_pack

            P = listwise_pack.Pack(args.split)
            gold_fn, found, has, ranking = P.gold_fn, P.sources, P.has, P.ranking
        else:
            gold_fn = data.load_gold_functions()
            found = sorted({p.name.replace("cand_", "") if p.name != "cand" else "dense" for p in listwise.OUT.glob("cand*") if p.is_dir()})
            has = lambda iid, top, source: listwise.cand_path(iid, source).exists() and (
                top == 0 or listwise.result_path(top, iid, source).exists())
            ranking = listwise.ranking
        rows = []
        for r in inst.itertuples():
            for source in found:
                for top in TOPS:
                    if not has(r.instance_id, top, source):
                        continue
                    keys, tokens = ranking(r.instance_id, top, source)
                    rows.append(dict(instance_id=r.instance_id, repo=r.repo, source=source, top=top, tokens=tokens,
                                     **listwise.metrics(keys, set(gold_fn[r.instance_id]), set(r.gold))))
        df = pd.DataFrame(rows)
        stem = f"listwise_{args.split}" + (f"_{args.out}" if args.out else "")
        out = data.ROOT / "results" / f"{stem}.parquet"
        df.to_parquet(out)
        g = df.groupby(["source", "top"])
        show = g[[c for c in df.columns if c.startswith(("fn_", "file_"))]].mean() * 100
        show.insert(0, "issues", g.size())
        show.insert(1, "tokens", g["tokens"].mean().round(0))
        for (src, top), n in g.size().items():      # every setting must cover the whole split
            if n != len(inst):
                print(f"INCOMPLETE: {src} top {top} covers {n} of {len(inst)} issues")
        pd.set_option("display.width", 240)
        print(show.round(1).to_string())
        summary = {f"{s}/top{t}": {c: float(v) for c, v in row.items()} for (s, t), row in show.iterrows()}
        # Hybrid against the reranker alone on the same first stage, at the same mean tokens: the reference is a mix
        # of the two adjacent reranker settings (top 0/10/20/50/100) whose mean token count equals the hybrid's.
        from cars import eval as ev
        clusters = inst.set_index("instance_id")["repo"]
        summary["hybrid_vs_reranker"] = {}
        for feats in ("lexical", "full"):
            ref = {t: df[(df.source == f"prior_{feats}") & (df.top == t)].set_index("instance_id") for t in TOPS}
            ref = {t: d for t, d in ref.items() if len(d) == len(inst)}
            for B in HYBRID_BUDGETS:
                hyb = df[(df.source == f"cars_{feats}_{B}") & (df.top == 10)].set_index("instance_id")
                if len(hyb) != len(inst) or len(ref) < 2:
                    continue
                tok = hyb["tokens"].mean()
                ts = sorted(ref, key=lambda t: ref[t]["tokens"].mean())
                hi = next((t for t in ts if ref[t]["tokens"].mean() >= tok), ts[-1])
                lo = ts[max(ts.index(hi) - 1, 0)]
                a, b = ref[lo]["tokens"].mean(), ref[hi]["tokens"].mean()
                w = 0.0 if b <= a else float(np.clip((tok - a) / (b - a), 0, 1))
                row = dict(tokens=float(tok), mix=f"{1 - w:.2f} x top{lo} + {w:.2f} x top{hi}")
                for m in ("fn_mrr", "fn_hit1", "fn_acc10"):
                    mixed = (1 - w) * ref[lo][m] + w * ref[hi][m].reindex(ref[lo].index)
                    d = ev.paired_bootstrap(hyb[m], mixed, clusters, n_boot=5000)
                    row[m] = dict(hybrid=float(hyb[m].mean()), reranker=float(mixed.mean()), diff=d[0], lo=d[1], hi=d[2])
                summary["hybrid_vs_reranker"][f"{feats}_{B}"] = row
                print(f"hybrid {feats} prior, CARS budget {B}: {tok:.0f} tokens; MRR {row['fn_mrr']['hybrid'] * 100:.1f} against "
                      f"{row['fn_mrr']['reranker'] * 100:.1f} for the reranker alone at the same tokens ({row['mix']}): "
                      f"{row['fn_mrr']['diff'] * 100:+.1f} [{row['fn_mrr']['lo'] * 100:+.1f}, {row['fn_mrr']['hi'] * 100:+.1f}]; "
                      f"Hit@1 {row['fn_hit1']['diff'] * 100:+.1f} [{row['fn_hit1']['lo'] * 100:+.1f}, {row['fn_hit1']['hi'] * 100:+.1f}]")
        (data.ROOT / "results" / f"{stem}.json").write_text(json.dumps(summary, indent=1))
        print("->", out)


if __name__ == "__main__":
    main()
