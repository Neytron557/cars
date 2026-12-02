"""Function-level candidates: pool, free prior features and read views.

A candidate is one function or method of the snapshot. Its `read` view is the
function body. The cheap, coverage-style evidence at this level is the outline
of the *file* (one call that says something about every function in it); those
judgments are the file-level `skim` judgments, reused.
"""
import math
import re

import numpy as np
import pandas as pd

from . import data, dense, repo_index, views

FN = data.DATA / "fn"
READ_MAX_TOKENS = 600
FEATURES = [
    "dense", "dense_gap", "dense_logrank", "bm25_rel", "bm25_logrank", "file_dense_logrank",
    "file_bm25_logrank", "file_mention", "name_mention", "class_mention", "log_chars", "is_method",
    "is_private", "log_file_funcs",
]


def _ranks(scores):
    r = np.empty(len(scores), dtype=np.int64)
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


def build_fn(instance_id: str, issue: str, top_dense=80, top_bm25=40, seeds=15, sib_per_seed=6, cap=240) -> dict:
    out = FN / f"{instance_id}.parquet"
    if out.exists():
        return {"instance_id": instance_id, "status": "cached"}
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import bm25s

    idx = repo_index.load_index(instance_id)
    snap = data.load_snapshot(instance_id).set_index("path")["content"]
    dense_file, chunk_sim = dense.load_dense(instance_id)
    rows = []
    for fi, path in enumerate(idx["paths"]):
        for ch in repo_index.file_chunks(path, snap[path], idx["defs"][fi]):
            rows.append((fi, ch["kind"], ch["qual"], ch["start"], ch["end"], ch["text"]))
    ch = pd.DataFrame(rows, columns=["file_idx", "kind", "qual", "start", "end", "text"])
    assert len(ch) == len(chunk_sim), (instance_id, len(ch), len(chunk_sim))
    ch["dense"] = chunk_sim.astype(np.float32)
    ch = ch[ch["kind"].isin(["func", "method"])].copy()
    ch["path"] = [idx["paths"][f] for f in ch["file_idx"]]
    ch["key"] = ch["path"] + ":" + ch["qual"]
    ch = ch.sort_values("dense", ascending=False).drop_duplicates("key").reset_index(drop=True)
    n = len(ch)
    if n == 0:
        return {"instance_id": instance_id, "status": "error no functions"}

    # function-level BM25
    corpus = [repo_index.code_tokens(p.replace("/", " ").replace(".py", "") + " " + q) * 2 + repo_index.code_tokens(t)
              for p, q, t in zip(ch["path"], ch["qual"], ch["text"])]
    query = list(dict.fromkeys(repo_index.code_tokens(issue)))
    bm = bm25s.BM25()
    bm.index(corpus, show_progress=False)
    query = [q for q in query if q in bm.vocab_dict]
    bm25 = np.asarray(bm.get_scores(query), dtype=np.float32) if query else np.zeros(n, dtype=np.float32)
    d = ch["dense"].to_numpy()
    rd, rb = _ranks(d), _ranks(bm25)

    # issue mentions of function / class names
    idents = set(repo_index.TOKEN_RE.findall(issue))
    name = ch["qual"].str.rsplit(".", n=1).str[-1]
    cls = ch["qual"].where(ch["kind"] == "method", "").str.rsplit(".", n=1).str[0].where(ch["kind"] == "method", "")
    name_mention = np.array([(len(nm) >= 4 and nm in idents) for nm in name], dtype=float)
    qual_mention = np.array([("." in q and q in issue) for q in ch["qual"]], dtype=float)
    class_mention = np.array([(c != "" and len(c.rsplit(".", 1)[-1]) >= 4 and c.rsplit(".", 1)[-1] in idents) for c in cls], dtype=float)

    # pool (policy-independent)
    fused = 1.0 / (60 + rd + 1) + 1.0 / (60 + rb + 1) + 0.02 * np.maximum(name_mention, qual_mention)
    core = set(np.argsort(rd)[:top_dense].tolist()) | set(np.argsort(rb)[:top_bm25].tolist())
    ment = np.flatnonzero((name_mention + qual_mention) > 0)
    core |= set(ment[np.argsort(-fused[ment])][:30].tolist())
    order = np.argsort(-fused, kind="stable")
    fidx = ch["file_idx"].to_numpy()
    extra = []
    for s in order[:seeds]:
        sib = np.flatnonzero(fidx == fidx[s])
        sib = sib[sib != s]
        extra.extend(sib[np.argsort(-fused[sib], kind="stable")[:sib_per_seed]].tolist())
    extra = [e for e in dict.fromkeys(extra) if e not in core]
    extra.sort(key=lambda e: -fused[e])
    pool = sorted(list(core) + extra[: max(0, cap - len(core))], key=lambda e: -fused[e])
    pool = np.array(pool, dtype=np.int64)

    frd, frb = _ranks(dense_file), _ranks(idx["bm25"])
    n_funcs_file = pd.Series(fidx).map(pd.Series(fidx).value_counts()).to_numpy()
    p = ch.iloc[pool].reset_index(drop=True)
    pf = p["file_idx"].to_numpy()
    feats = dict(
        dense=d[pool], dense_gap=float(d.max()) - d[pool], dense_logrank=np.log1p(rd[pool]),
        bm25_rel=bm25[pool] / max(float(bm25.max()), 1e-6), bm25_logrank=np.log1p(rb[pool]),
        file_dense_logrank=np.log1p(frd[pf]), file_bm25_logrank=np.log1p(frb[pf]),
        file_mention=(idx["mention_path"][pf] > 0).astype(float),
        name_mention=np.maximum(name_mention, 2 * qual_mention)[pool], class_mention=class_mention[pool],
        log_chars=np.log1p(p["text"].str.len().to_numpy()), is_method=(p["kind"] == "method").to_numpy().astype(float),
        is_private=np.array([q.rsplit(".", 1)[-1].startswith("_") for q in p["qual"]], dtype=float),
        log_file_funcs=np.log1p(n_funcs_file[pool]),
    )
    for k in FEATURES:
        p[k] = np.asarray(feats[k], dtype=np.float32)
    p["dense_rank"], p["bm25_rank"] = rd[pool], rb[pool]

    # read view: where the function lives, its class line, its body (token-capped)
    tok = views.tokenizer()
    texts = []
    for path, q, kind, t in zip(p["path"], p["qual"], p["kind"], p["text"]):
        head = f"class {q.rsplit('.', 1)[0]}:  # (other members omitted)\n" if kind == "method" else ""
        texts.append(head + t)
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    texts = [t if len(i) <= READ_MAX_TOKENS else tok.decode(i[:READ_MAX_TOKENS]) + "\n# ... (truncated)" for t, i in zip(texts, ids)]
    p["view_text"] = texts
    p["view_tokens"] = [min(len(i), READ_MAX_TOKENS + 6) for i in ids]
    FN.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    p.drop(columns=["text"]).to_parquet(tmp, compression="zstd")
    tmp.rename(out)
    return {"instance_id": instance_id, "status": "ok", "pool": len(p), "functions": n}


FN_QUESTION = "To resolve the issue above, would this function need to be modified? Answer with a single word: Yes or No."


def user_prompt(issue_txt: str, path: str, qual: str, text: str) -> str:
    """Issue first, function last, so the issue prefix is shared across calls."""
    return f"# GitHub issue\n{issue_txt}\n\n# Candidate function: {qual} in {path}\n```python\n{text}\n```\n\n{FN_QUESTION}"


def chat_text(issue_txt: str, path: str, qual: str, text: str) -> str:
    msgs = [{"role": "system", "content": views.SYSTEM}, {"role": "user", "content": user_prompt(issue_txt, path, qual, text)}]
    return views.tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
