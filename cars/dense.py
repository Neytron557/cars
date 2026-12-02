"""Function-level dense retrieval (SweRankEmbed-Small), aggregated to files by max.

Stages (see scripts/03_dense.py):
  chunks  per-instance function chunks, hashed so identical code shared by
          several snapshots of one repository is embedded once
  embed   embed the unique chunks, one shard per GPU
  score   embed the issues and write per-file / per-chunk similarities
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from . import data, repo_index

MODEL = "Salesforce/SweRankEmbed-Small"
QUERY_PREFIX = "Represent this query for searching relevant code: "
CHUNKS = data.DATA / "chunks"
EMB = data.DATA / "emb"
DENSE = data.DATA / "dense"
DOC_MAX_TOKENS = 512
QUERY_MAX_TOKENS = 1024


def local_model_path(name: str) -> str:
    """Path of an already-downloaded Hub snapshot (no network access needed)."""
    pat = os.path.join(os.environ["HF_HOME"], "hub", "models--" + name.replace("/", "--"), "snapshots", "*")
    hits = sorted(glob.glob(pat))
    if not hits:
        raise FileNotFoundError(f"{name} is not in the local Hub cache")
    return hits[-1]


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def instance_chunks(instance_id: str, idx: dict = None):
    """Chunk table for one instance, in a deterministic order:
    (file_idx, kind, qual, start, end, text) for every non-test file."""
    idx = idx or repo_index.load_index(instance_id)
    snap = data.load_snapshot(instance_id).set_index("path")["content"]
    rows = []
    for fi, path in enumerate(idx["paths"]):
        for ch in repo_index.file_chunks(path, snap[path], idx["defs"][fi]):
            rows.append((fi, ch["kind"], ch["qual"], ch["start"], ch["end"], repo_index.chunk_doc(path, ch)))
    return pd.DataFrame(rows, columns=["file_idx", "kind", "qual", "start", "end", "doc"])


def write_chunks(instance_id: str) -> dict:
    out = CHUNKS / f"{instance_id}.parquet"
    if out.exists():
        return {"instance_id": instance_id, "status": "cached"}
    df = instance_chunks(instance_id)
    df["hash"] = np.array([_hash(d) for d in df["doc"]], dtype=np.uint64)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df[["file_idx", "hash", "doc"]].to_parquet(tmp, compression="zstd")
    tmp.rename(out)
    return {"instance_id": instance_id, "status": "ok", "chunks": len(df)}


def _suffix(split: str) -> str:
    """File-name suffix of a split. The development files keep their old names."""
    return "" if split == "dev" else f"_{split}"


def merge_unique(instance_ids, split: str = "dev") -> pd.DataFrame:
    """Deduplicate chunk texts across instances; longest first for batching."""
    seen, hashes, docs = set(), [], []
    for iid in instance_ids:
        df = pd.read_parquet(CHUNKS / f"{iid}.parquet", columns=["hash", "doc"])
        for h, d in zip(df["hash"].to_numpy(), df["doc"]):
            if h not in seen:
                seen.add(h)
                hashes.append(h)
                docs.append(d)
    uni = pd.DataFrame({"hash": np.array(hashes, dtype=np.uint64), "doc": docs})
    uni["n_chars"] = uni["doc"].str.len()
    uni = uni.sort_values("n_chars", ascending=False).reset_index(drop=True)
    uni.to_parquet(CHUNKS / f"_unique{_suffix(split)}.parquet", compression="zstd")
    return uni


def load_encoder(device: str = "cuda"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = local_model_path(MODEL)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, trust_remote_code=True, add_pooling_layer=False)
    return tok, model.half().to(device).eval()


def encode(tok, model, texts, max_tokens: int, token_budget: int = 48_000, progress: str = ""):
    """CLS embeddings, L2-normalised, float16. `texts` should be length-sorted."""
    import torch

    out = np.zeros((len(texts), model.config.hidden_size if hasattr(model.config, "hidden_size") else 768), dtype=np.float16)
    i, step = 0, 0
    while i < len(texts):
        est = min(max_tokens, max(16, len(texts[i]) // 3))
        bs = max(8, min(512, token_budget // est))
        batch = texts[i:i + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt").to(model.device)
        with torch.no_grad():
            e = model(**enc)[0][:, 0].float()
        e = torch.nn.functional.normalize(e, dim=1)
        out[i:i + len(batch)] = e.half().cpu().numpy()
        i += len(batch)
        step += 1
        if progress and step % 200 == 0:
            print(f"  {progress} {i}/{len(texts)}", flush=True)
    return out


def embed_shard(shard: int, n_shards: int, split: str = "dev"):
    uni = pd.read_parquet(CHUNKS / f"_unique{_suffix(split)}.parquet")
    sub = uni.iloc[shard::n_shards]
    out = EMB / f"emb{_suffix(split)}_{shard}_of_{n_shards}.npy"
    if out.exists():
        return
    EMB.mkdir(parents=True, exist_ok=True)
    tok, model = load_encoder()
    emb = encode(tok, model, sub["doc"].tolist(), DOC_MAX_TOKENS, progress=f"shard {shard}")
    np.save(EMB / f"hash{_suffix(split)}_{shard}_of_{n_shards}.npy", sub["hash"].to_numpy())
    tmp = str(out) + ".tmp.npy"
    np.save(tmp, emb)
    os.rename(tmp, out)


def load_embeddings():
    hs, es = [], []
    for hp in sorted(glob.glob(str(EMB / "hash_*.npy"))):
        hs.append(np.load(hp))
        es.append(np.load(os.path.join(os.path.dirname(hp), os.path.basename(hp).replace("hash_", "emb_", 1))))
    h = np.concatenate(hs)
    e = np.concatenate(es)
    order = np.argsort(h)
    return h[order], e[order]


def score_instances(inst: pd.DataFrame):
    """Write data/dense/{iid}.npz with `file_score` (max chunk similarity per
    file) and `chunk_score` (similarity per chunk, in `instance_chunks` order)."""
    import torch

    DENSE.mkdir(parents=True, exist_ok=True)
    tok, model = load_encoder()
    queries = [QUERY_PREFIX + q for q in inst["problem_statement"]]
    order = np.argsort([-len(q) for q in queries])
    q_emb = np.zeros((len(queries), 768), dtype=np.float32)
    q_emb[order] = encode(tok, model, [queries[i] for i in order], QUERY_MAX_TOKENS, token_budget=24_000)
    del model
    torch.cuda.empty_cache()
    hashes, emb = load_embeddings()
    for k, iid in enumerate(inst["instance_id"]):
        ch = pd.read_parquet(CHUNKS / f"{iid}.parquet", columns=["file_idx", "hash"])
        rows = np.searchsorted(hashes, ch["hash"].to_numpy())
        assert (hashes[rows] == ch["hash"].to_numpy()).all(), "missing chunk embedding"
        sims = emb[rows].astype(np.float32) @ q_emb[k]
        n_files = len(repo_index.load_index(iid)["paths"])
        file_score = np.full(n_files, -1.0, dtype=np.float32)
        np.maximum.at(file_score, ch["file_idx"].to_numpy(), sims)
        np.savez(DENSE / f"{iid}.npz", file_score=file_score, chunk_score=sims.astype(np.float16))
        if (k + 1) % 50 == 0:
            print(f"  scored {k + 1}/{len(inst)}", flush=True)


def load_dense(instance_id: str):
    z = np.load(DENSE / f"{instance_id}.npz")
    return z["file_score"], z["chunk_score"]
