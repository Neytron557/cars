"""Pointwise LLM judge with a resumable on-disk cache.

One judgment = one chat prompt (issue + one file view) -> next-token log-probs
of Yes / No (or of the digits 0-3 for the graded variant). The judgment for a
given (issue, file, view) does not depend on anything else a policy has seen,
so it is computed once and replayed for every policy.

Cost of a judgment = prompt tokens + 1 output token.
"""
import time

import numpy as np
import pandas as pd

from . import data, dense, views

JUDGE = data.DATA / "judge"
TAGS = {
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "qwen1.5b",
    "Qwen/Qwen2.5-Coder-3B-Instruct": "qwen3b",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "qwen7b",
}
YES = ["Yes", "yes", " Yes", "YES"]
NO = ["No", "no", " No", "NO"]
DIGITS = ["0", "1", "2", "3"]
TOKEN_BUDGET = {"qwen1.5b": 40_000, "qwen3b": 24_000, "qwen7b": 12_000}


def load(model_name: str, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = dense.local_model_path(model_name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to(device).eval()
    return tok, model


def _single_ids(tok, words):
    ids = []
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
    return ids


def score_texts(tok, model, texts, token_budget: int):
    """Return (n_tokens, logp) where logp columns are
    [yes, no, d0, d1, d2, d3] next-token log-probabilities."""
    import torch

    yes_ids, no_ids = _single_ids(tok, YES), _single_ids(tok, NO)
    dig_ids = [tok.encode(d, add_special_tokens=False)[0] for d in DIGITS]
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    n_tokens = np.array([len(e) for e in enc], dtype=np.int32)
    order = np.argsort(-n_tokens, kind="stable")
    logp = np.zeros((len(texts), 6), dtype=np.float32)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev = model.device
    i = 0
    while i < len(order):
        bs = max(1, token_budget // int(n_tokens[order[i]]))
        while True:
            sel = order[i:i + bs]
            L = int(n_tokens[sel[0]])
            ids = torch.full((len(sel), L), pad, dtype=torch.long)
            att = torch.zeros((len(sel), L), dtype=torch.long)
            for r, j in enumerate(sel):  # left padding: last position is the real last token
                e = enc[j]
                ids[r, L - len(e):] = torch.tensor(e)
                att[r, L - len(e):] = 1
            try:
                with torch.no_grad():
                    h = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state[:, -1]
                    lp = torch.log_softmax(model.lm_head(h).float(), dim=-1)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
        cols = [
            torch.logsumexp(lp[:, yes_ids], dim=1),
            torch.logsumexp(lp[:, no_ids], dim=1),
        ] + [lp[:, d] for d in dig_ids]
        logp[sel] = torch.stack(cols, dim=1).cpu().numpy()
        i += len(sel)
    return n_tokens, logp


def out_path(tag: str, variant: str, instance_id: str):
    return JUDGE / tag / variant / f"{instance_id}.parquet"


def run(model_name: str, variant: str, instance_ids, view_names=("skim", "read"), top_k=None,
        shard: int = 0, n_shards: int = 1, log=print):
    tag = TAGS[model_name]
    vdir, prompt_variant = views.VIEWS, variant
    issues = views.load_issues()
    todo = [iid for k, iid in enumerate(instance_ids) if k % n_shards == shard
            and not out_path(tag, variant, iid).exists()]
    if not todo:
        log(f"[{tag}/{variant}] shard {shard}: nothing to do")
        return
    tok, model = load(model_name)
    t0, tokens_done = time.time(), 0
    for n, iid in enumerate(todo, 1):
        v = pd.read_parquet(vdir / f"{iid}.parquet")
        v = v[v["view"].isin(view_names)]
        if top_k is not None:  # views are stored in pool (fused-prior) order
            keep = list(dict.fromkeys(v["file_idx"].tolist()))[:top_k]
            v = v[v["file_idx"].isin(keep)]
        v = v.reset_index(drop=True)
        texts = [views.chat_text(issues[iid], p, vw, t, prompt_variant)
                 for p, vw, t in zip(v["path"], v["view"], v["text"])]
        if texts:
            n_tokens, logp = score_texts(tok, model, texts, TOKEN_BUDGET[tag])
        else:
            n_tokens, logp = np.zeros(0, dtype=np.int32), np.zeros((0, 6), dtype=np.float32)
        out = v[["file_idx", "path", "view", "view_tokens"]].copy()
        out["n_tokens"] = n_tokens
        for c, name in enumerate(["lp_yes", "lp_no", "lp_0", "lp_1", "lp_2", "lp_3"]):
            out[name] = logp[:, c]
        p = out_path(tag, variant, iid)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        out.to_parquet(tmp)
        tmp.rename(p)
        tokens_done += int(n_tokens.sum())
        if n % 5 == 0 or n == len(todo):
            dt = time.time() - t0
            log(f"[{tag}/{variant}] shard {shard}: {n}/{len(todo)} issues, "
                f"{tokens_done / 1e6:.1f}M tokens, {tokens_done / dt:.0f} tok/s, {dt:.0f}s")


def load_judgments(tag: str, variant: str, instance_id: str) -> pd.DataFrame:
    """Judgments with a single `score` column (log-odds of relevance)."""
    df = pd.read_parquet(out_path(tag, variant, instance_id))
    if variant == "graded":
        lp = df[["lp_0", "lp_1", "lp_2", "lp_3"]].to_numpy()
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        df["score"] = (p * np.arange(4)).sum(1)
        df["mass"] = np.exp(lp).sum(1)
    else:
        df["score"] = df["lp_yes"] - df["lp_no"]
        df["mass"] = np.exp(df["lp_yes"]) + np.exp(df["lp_no"])
    df["cost"] = df["n_tokens"] + 1
    return df


# ------------------------------------------------------------ function level
JUDGE_FN = data.DATA / "judge_fn"


def fn_out_path(tag: str, instance_id: str):
    return JUDGE_FN / tag / f"{instance_id}.parquet"


def run_fn(model_name: str, instance_ids, shard: int = 0, n_shards: int = 1, log=print):
    """Judge every pooled function ("would this function need to be modified?")."""
    from . import fnlevel

    tag = TAGS[model_name]
    issues = views.load_issues()
    todo = [iid for k, iid in enumerate(instance_ids) if k % n_shards == shard and not fn_out_path(tag, iid).exists()]
    if not todo:
        log(f"[{tag}/fn] shard {shard}: nothing to do")
        return
    tok, model = load(model_name)
    t0, tokens_done = time.time(), 0
    for n, iid in enumerate(todo, 1):
        v = pd.read_parquet(fnlevel.FN / f"{iid}.parquet", columns=["key", "path", "qual", "view_text", "view_tokens"])
        texts = [fnlevel.chat_text(issues[iid], p, q, t) for p, q, t in zip(v["path"], v["qual"], v["view_text"])]
        n_tokens, logp = score_texts(tok, model, texts, TOKEN_BUDGET[tag])
        out = v[["key", "view_tokens"]].copy()
        out["n_tokens"] = n_tokens
        out["lp_yes"], out["lp_no"] = logp[:, 0], logp[:, 1]
        p = fn_out_path(tag, iid)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        out.to_parquet(tmp)
        tmp.rename(p)
        tokens_done += int(n_tokens.sum())
        if n % 5 == 0 or n == len(todo):
            dt = time.time() - t0
            log(f"[{tag}/fn] shard {shard}: {n}/{len(todo)} issues, {tokens_done / 1e6:.1f}M tokens, "
                f"{tokens_done / dt:.0f} tok/s, {dt:.0f}s")


def load_fn_judgments(tag: str, instance_id: str) -> pd.DataFrame:
    df = pd.read_parquet(fn_out_path(tag, instance_id))
    df["score"] = df["lp_yes"] - df["lp_no"]
    df["cost"] = df["n_tokens"] + 1
    return df
