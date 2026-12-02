"""The reranker's outputs in one small file, so that the reranker table can be re-scored without a GPU.

`pack(split)` writes release/listwise_{split}.json.gz: for every issue the gold functions and, for every
first-stage source, the candidate order, the tokens the source cost, and the reranked head with the
reranker's prompt and generated tokens for every top-k setting. `Pack(split)` reads it back and gives the
same rankings as `listwise.ranking`, which reads the full result files.
"""
import gzip
import json

from . import data

KEEP = 300      # candidates kept per source; every gold function ranked by a source sits far above this (checked in pack())


def path(split: str):
    return data.ROOT / "release" / f"listwise_{split}.json.gz"


def pack(split: str, tops=(10, 20, 50, 100)) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq

    from . import listwise

    inst = data.load_instances(split)
    gold_fn = data.load_gold_functions()
    sources = sorted({p.name.replace("cand_", "") if p.name != "cand" else "dense" for p in listwise.OUT.glob("cand*") if p.is_dir()})
    out = dict(split=split, gold_fn={}, rankings={})
    for iid in inst["instance_id"]:
        out["gold_fn"][iid] = sorted(gold_fn[iid])
        per = {}
        for src in sources:
            cp = listwise.cand_path(iid, src)
            if not cp.exists():
                continue
            c = pd.read_parquet(cp, columns=[x for x in ("key", "extra_tokens") if x in pq.read_schema(cp).names])
            keys = c["key"].tolist()
            gold_pos = [k for k, key in enumerate(keys) if key in set(gold_fn[iid])]
            assert not gold_pos or gold_pos[0] < KEEP, (iid, src, gold_pos[0])
            entry = dict(keys=keys[:KEEP], extra=float(c["extra_tokens"].iloc[0]) if "extra_tokens" in c.columns and len(c) else 0.0, top={})
            for t in tops:
                rp = listwise.result_path(t, iid, src)
                if rp.exists():
                    r = json.loads(rp.read_text())
                    entry["top"][str(t)] = dict(keys=r["keys"], tokens=r["prompt_tokens"] + r["gen_tokens"])
            per[src] = entry
        out["rankings"][iid] = per
    path(split).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path(split), "wt", compresslevel=9) as f:
        json.dump(out, f, separators=(",", ":"))
    return out


class Pack:
    def __init__(self, split: str):
        with gzip.open(path(split), "rt") as f:
            self.d = json.load(f)
        self.gold_fn = self.d["gold_fn"]
        self.sources = sorted({s for per in self.d["rankings"].values() for s in per})

    def has(self, instance_id: str, top_k: int, source: str) -> bool:
        e = self.d["rankings"].get(instance_id, {}).get(source)
        return e is not None and (top_k == 0 or str(top_k) in e["top"])

    def ranking(self, instance_id: str, top_k: int, source: str) -> tuple:
        """Same as listwise.ranking: (function keys best first, tokens)."""
        e = self.d["rankings"][instance_id][source]
        if top_k == 0:
            return e["keys"], e["extra"]
        r = e["top"][str(top_k)]
        seen = set(r["keys"])
        return r["keys"] + [k for k in e["keys"] if k not in seen], e["extra"] + r["tokens"]
