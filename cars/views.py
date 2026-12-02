"""Candidate pools, evidence views and judge prompts.

A *view* is what the judge LLM is shown for one file:
  skim  path + outline (class/def signatures, first docstring lines)
  read  path + issue-focused excerpt (most relevant function bodies, in order)

Everything here depends only on the issue text and the snapshot.
"""
import os
import re

import numpy as np
import pandas as pd

from . import data, dense, repo_index

JUDGE_TOKENIZER = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # shared by the 1.5B and 7B judges
VIEWS = data.DATA / "views"
ISSUE_MAX_TOKENS = 512
SKIM_MAX_TOKENS = 256
READ_MAX_TOKENS = 1024

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer

        _tok = AutoTokenizer.from_pretrained(dense.local_model_path(JUDGE_TOKENIZER))
    return _tok


def ntok(texts):
    """Token counts for a list of strings (or one string)."""
    if isinstance(texts, str):
        return len(tokenizer().encode(texts, add_special_tokens=False))
    if not texts:
        return []
    return [len(x) for x in tokenizer()(list(texts), add_special_tokens=False)["input_ids"]]


# -------------------------------------------------------------------- issue
_KEY_LINE = re.compile(r"\.py\b|File \"|Error\b|Exception\b|Traceback|^\s*(def|class) |`[^`]+`")


def issue_view(issue: str, max_tokens: int = ISSUE_MAX_TOKENS) -> str:
    """Head + tail truncation that keeps lines naming paths, errors or code."""
    issue = issue.strip()
    if ntok(issue) <= max_tokens:
        return issue
    lines = [ln[:400] for ln in issue.split("\n")]
    cost = [c + 1 for c in ntok(lines)]
    n = len(lines)
    keep = np.zeros(n, dtype=bool)
    used = 0
    head_budget, tail_budget = int(0.55 * max_tokens), int(0.20 * max_tokens)
    i = 0
    while i < n and used + cost[i] <= head_budget:
        keep[i] = True
        used += cost[i]
        i += 1
    j, t_used = n - 1, 0
    while j > i and t_used + cost[j] <= tail_budget:
        keep[j] = True
        t_used += cost[j]
        j -= 1
    used += t_used
    for k in range(i, j + 1):  # fill the remainder with informative middle lines
        if not keep[k] and _KEY_LINE.search(lines[k]) and used + cost[k] <= max_tokens - 8:
            keep[k] = True
            used += cost[k]
    out, gap = [], False
    for k in range(n):
        if keep[k]:
            if gap:
                out.append("[...]")
            out.append(lines[k])
            gap = False
        else:
            gap = True
    text = "\n".join(out)
    if ntok(text) > max_tokens + 16:  # a single very long first line
        ids = tokenizer().encode(text, add_special_tokens=False)[:max_tokens]
        text = tokenizer().decode(ids)
    return text


# --------------------------------------------------------------------- pool
def rrf(*score_arrays, k: int = 60) -> np.ndarray:
    """Reciprocal-rank fusion of several score arrays (higher = better)."""
    out = np.zeros(len(score_arrays[0]), dtype=np.float64)
    for s in score_arrays:
        rank = np.empty(len(s), dtype=np.int64)
        rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
        out += 1.0 / (k + rank + 1)
    return out


def build_pool(idx: dict, dense_file: np.ndarray, top: int = 50, seeds: int = 30,
               imp_per_seed: int = 8, dir_per_seed: int = 5, cap: int = 300) -> np.ndarray:
    """Policy-independent candidate pool: top-`top` BM25, top-`top` dense, files
    named in the issue, and import / same-directory neighbours of the fused top.
    Returns file indices sorted by fused prior (best first)."""
    n = len(idx["paths"])
    fused = rrf(idx["bm25"], dense_file) + 0.02 * (idx["mention_path"] > 0) + 0.01 * np.minimum(idx["mention_sym"], 2)
    order = np.argsort(-fused, kind="stable")
    core = set(np.argsort(-idx["bm25"], kind="stable")[:top].tolist())
    core |= set(np.argsort(-dense_file, kind="stable")[:top].tolist())
    core |= set(np.flatnonzero(idx["mention_path"] > 0)[:20].tolist())
    adj = repo_index.neighbors(idx)
    dirs = np.array([p.rsplit("/", 1)[0] if "/" in p else "" for p in idx["paths"]])
    extra = []
    for s in order[:seeds]:
        nb = adj[s]
        if len(nb):
            extra.extend(nb[np.argsort(-fused[nb], kind="stable")[:imp_per_seed]].tolist())
        sib = np.flatnonzero(dirs == dirs[s])
        sib = sib[sib != s]
        if len(sib):
            extra.extend(sib[np.argsort(-fused[sib], kind="stable")[:dir_per_seed]].tolist())
    extra = [e for e in dict.fromkeys(extra) if e not in core]
    extra.sort(key=lambda e: -fused[e])
    pool = list(core) + extra[: max(0, cap - len(core))]
    pool.sort(key=lambda e: -fused[e])
    return np.array(pool, dtype=np.int32)


# -------------------------------------------------------------------- views
def skim_view(defs: list, mod_doc: str, issue_tokens: set, max_tokens: int = SKIM_MAX_TOKENS) -> str:
    entries = []
    if mod_doc:
        entries.append((0, f'"""{mod_doc}"""'))
    for d in defs:
        indent = "    " * d["qual"].count(".")
        doc = f"  # {d['doc'][:70]}" if d["doc"] else ""
        name_toks = set(repo_index.code_tokens(d["qual"].rsplit(".", 1)[-1]))
        hit = len(name_toks & issue_tokens)
        prio = (0 if hit else 1) if d["kind"] != "method" else (1 if hit else 3)
        if d["kind"] == "class":
            prio = 0 if hit else 1
        entries.append((prio, f"{indent}{d['sig'][:140]}:{doc}"))
    if not entries:
        return "(no classes or functions; module-level code only)"
    costs = [c + 1 for c in ntok([e[1] for e in entries])]
    if sum(costs) <= max_tokens:
        return "\n".join(e[1] for e in entries)
    keep = np.zeros(len(entries), dtype=bool)
    used = 0
    for i in sorted(range(len(entries)), key=lambda i: (entries[i][0], i)):
        if used + costs[i] <= max_tokens - 12:
            keep[i] = True
            used += costs[i]
    lines = [entries[i][1] for i in range(len(entries)) if keep[i]]
    lines.append(f"# ... {int((~keep).sum())} more definitions omitted")
    return "\n".join(lines)


def read_view(src: str, chunks: list, scores: np.ndarray, max_tokens: int = READ_MAX_TOKENS) -> str:
    """Whole file if it fits; otherwise the best-matching chunks in file order."""
    if len(src) <= max_tokens * 6 and ntok(src) <= max_tokens:
        return src.rstrip()
    if not chunks:
        ids = tokenizer().encode(src, add_special_tokens=False)[:max_tokens]
        return tokenizer().decode(ids)
    order = np.argsort(-np.asarray(scores, dtype=np.float32), kind="stable")[:40]
    costs = dict(zip(order.tolist(), ntok([chunks[i]["text"] for i in order])))
    chosen, used, misses = [], 0, 0
    for i in order.tolist():
        c = costs[i] + 12
        if used + c <= max_tokens:
            chosen.append(i)
            used += c
        elif not chosen:  # best chunk alone is too long: truncate it
            ids = tokenizer().encode(chunks[i]["text"], add_special_tokens=False)[: max_tokens - 12]
            chunks = list(chunks)
            chunks[i] = dict(chunks[i], text=tokenizer().decode(ids))
            chosen.append(i)
            used = max_tokens
        else:
            misses += 1
            if misses >= 6:
                break
    chosen.sort(key=lambda i: (chunks[i]["start"], i))
    parts, shown_classes = [], set()
    for i in chosen:
        ch = chunks[i]
        if ch["kind"] == "class":
            shown_classes.add(ch["qual"])
        head = ""
        if ch["kind"] == "method":
            cls = ch["qual"].rsplit(".", 1)[0]
            if cls not in shown_classes:
                head = f"class {cls}:  # (other members omitted)\n"
                shown_classes.add(cls)
        label = "module-level code" if ch["kind"] == "module" else f"lines {ch['start']}-{ch['end']}"
        parts.append(f"# --- {label} ---\n{head}{ch['text']}")
    return "\n\n".join(parts)


def build_views(instance_id: str, issue: str) -> dict:
    """Pool + both views for one instance -> data/views/{iid}.parquet."""
    out = VIEWS / f"{instance_id}.parquet"
    if out.exists():
        return {"instance_id": instance_id, "status": "cached"}
    idx = repo_index.load_index(instance_id)
    dense_file, chunk_sim = dense.load_dense(instance_id)
    pool = build_pool(idx, dense_file)
    snap = data.load_snapshot(instance_id).set_index("path")["content"]
    ch_file = pd.read_parquet(dense.CHUNKS / f"{instance_id}.parquet", columns=["file_idx"])["file_idx"].to_numpy()
    issue_txt = issue_view(issue)
    issue_tokens = set(repo_index.code_tokens(issue))
    rows = []
    for fi in pool.tolist():
        path = idx["paths"][fi]
        src = snap[path]
        chunks = repo_index.file_chunks(path, src, idx["defs"][fi])
        lo, hi = np.searchsorted(ch_file, fi), np.searchsorted(ch_file, fi, side="right")
        sims = chunk_sim[lo:hi]
        assert len(sims) == len(chunks), (instance_id, path, len(sims), len(chunks))
        rows.append((fi, path, "skim", skim_view(idx["defs"][fi], idx["mod_doc"][fi], issue_tokens)))
        rows.append((fi, path, "read", read_view(src, chunks, sims)))
    df = pd.DataFrame(rows, columns=["file_idx", "path", "view", "text"])
    df["view_tokens"] = ntok(df["text"].tolist())
    df["file_tokens_est"] = [int(idx["n_chars"][fi] / 3.3) for fi in df["file_idx"]]
    VIEWS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd")
    tmp.rename(out)
    return {"instance_id": instance_id, "status": "ok", "pool": len(pool), "issue_view": issue_txt,
            "issue_tokens": ntok(issue_txt)}


# ------------------------------------------------------------------ prompts
def issues_path(split: str = "dev"):
    return VIEWS / ("_issues.parquet" if split == "dev" else f"_issues_{split}.parquet")


def load_issues() -> dict:
    """instance_id -> issue text shown to the models, for every split that has been built."""
    out = {}
    for p in sorted(VIEWS.glob("_issues*.parquet")):
        out.update(pd.read_parquet(p).set_index("instance_id")["issue_view"].to_dict())
    return out


SYSTEM = "You are an expert software engineer triaging GitHub issues for a Python repository."

QUESTION = {
    "yesno": "To resolve the issue above, would this file need to be modified? Answer with a single word: Yes or No.",
    "graded": (
        "How likely is it that this file must be modified to resolve the issue above? "
        "0 = unrelated, 1 = related context only, 2 = possibly modified, 3 = almost certainly modified. "
        "Answer with a single digit."
    ),
}
VIEW_NOTE = {
    "skim": "Outline of the file (signatures only):",
    "read": "Most relevant parts of the file:",
}


def user_prompt(issue_txt: str, path: str, view: str, text: str, variant: str = "yesno") -> str:
    """Issue first, file view last, so the issue prefix is shared across calls."""
    return (
        f"# GitHub issue\n{issue_txt}\n\n"
        f"# Candidate file: {path}\n{VIEW_NOTE[view]}\n```python\n{text}\n```\n\n"
        f"{QUESTION[variant]}"
    )


def prefix_tokens(issue_txt: str) -> int:
    """Tokens of the part of a judge prompt that every candidate of the issue
    shares: chat header, system message and the issue block. With a reused
    key-value cache (or prefix-cached billing) it is paid once per issue."""
    full = chat_text(issue_txt, "", "skim", "")
    return ntok(full[: full.index("# Candidate file:")])


def chat_text(issue_txt: str, path: str, view: str, text: str, variant: str = "yesno") -> str:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(issue_txt, path, view, text, variant)},
    ]
    return tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

