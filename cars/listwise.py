"""Listwise reranking baseline: SweRankLLM, re-run on our function candidates.

R. G. Reddy et al., "SWERank: Software Issue Localization with Code Ranking",
International Conference on Learning Representations (ICLR), 2026.

The system message, the prompt, the truncation rule, the sliding window and the
parsing of the answer follow the official implementation
(github.com/SalesforceAIResearch/SweRank: src/reranker/utils/llm_util.py,
rank_listwise_os_llm.py, rankllm.py; settings of script/run_rerank.sh: top 100,
window 10, step 5, numeric identifiers, 1024 tokens per function, context
32768). Differences, all stated on the slides: the official code serves the
model with vLLM, here it runs with plain transformers and greedy decoding; the
candidates come from our SweRankEmbed-Small ranking of our own function
chunks, not from the authors' pre-processed corpus.

Cost of one issue = prompt tokens + generated tokens, summed over its windows.
"""
import json
import re

import numpy as np
import pandas as pd

from . import data, dense, repo_index

MODEL = "Salesforce/SweRankLLM-Small"
TAG = "swerankllm-small"
OUT = data.DATA / "listwise"
WINDOW, STEP = 10, 5
MAX_DOC_TOKENS, MIN_DOC_TOKENS, CONTEXT = 1024, 300, 32768
KEEP = 300          # length of the dense ranking stored for scoring beyond the reranked prefix
SYSTEM = ("You are CodeRanker, an intelligent code reviewer that can analyze GitHub issues and rank code functions "
          "based on their relevance to contain the faults causing the GitHub issue.")
PREFIX = ("I will provide you with {num} code functions, each indicated by a numerical identifier []. Rank the code "
          "functions based on their relevance to contain the faults causing the GitHub issue: {query}.\n")
POST = ("GitHub Issue: {query}. \nRank the {num} code functions above based on their relevance to contain the faults "
        "causing the GitHub issue. All the code functions should be included and listed using identifiers, in "
        "descending order of relevance. The output format should be [] > [], e.g., [2] > [1]. Only respond with the "
        "ranking results, do not say any word or explain.")


# ------------------------------------------------------------------ candidates
# A "source" is the first-stage ranking whose head the reranker reorders:
#   dense            every function of the snapshot, by the dense retriever (the published setup)
#   prior_<features> the function pool in the order of our free prior (lexical = weak, full = strong)
#   cars_<features>_<B>  the pool in CARS's belief order after spending at most B judge tokens (the hybrid)
def cand_path(instance_id: str, source: str = "dense"):
    return OUT / ("cand" if source == "dense" else f"cand_{source}") / f"{instance_id}.parquet"


def function_texts(instance_id: str) -> dict:
    """key -> text shown to the reranker (path, qualified name, full body) for every function of the snapshot."""
    idx = repo_index.load_index(instance_id)
    snap = data.load_snapshot(instance_id).set_index("path")["content"]
    out = {}
    for fi, path in enumerate(idx["paths"]):
        for ch in repo_index.file_chunks(path, snap[path], idx["defs"][fi], max_chars=10**9):
            if ch["kind"] in ("func", "method"):
                out.setdefault(f"{path}:{ch['qual']}", f"{path}\n{ch['qual']}\n{ch['text']}")
    return out


def write_ranked_candidates(instance_id: str, source: str, keys: list, top: int = 100, extra_tokens: float = 0.0):
    """Candidate file for a ranking produced elsewhere (keys best first). `extra_tokens`
    is what producing that ranking cost in judge tokens (the CARS stage of the hybrid)."""
    texts = function_texts(instance_id)
    df = pd.DataFrame({"key": keys})
    df["content"] = [texts[k] if i < top else "" for i, k in enumerate(keys)]
    df["extra_tokens"] = float(extra_tokens)
    out = cand_path(instance_id, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd")
    tmp.rename(out)


def build_candidates(instance_id: str, top: int = 100) -> dict:
    """Every function and method of the snapshot, ranked by the dense retriever.
    Stores the best `KEEP` keys and, for the best `top`, the full text shown to
    the reranker (same document format as for the retriever: path, qualified
    name, body; the body is NOT cut at 2,400 characters here)."""
    out = cand_path(instance_id)
    if out.exists():
        return {"instance_id": instance_id, "status": "cached"}
    idx = repo_index.load_index(instance_id)
    snap = data.load_snapshot(instance_id).set_index("path")["content"]
    _, chunk_sim = dense.load_dense(instance_id)
    rows = []
    for fi, path in enumerate(idx["paths"]):
        for ch in repo_index.file_chunks(path, snap[path], idx["defs"][fi], max_chars=10**9):
            rows.append((path, ch["kind"], ch["qual"], ch["text"]))
    ch = pd.DataFrame(rows, columns=["path", "kind", "qual", "text"])
    assert len(ch) == len(chunk_sim), (instance_id, len(ch), len(chunk_sim))
    ch["dense"] = chunk_sim.astype(np.float32)
    ch = ch[ch["kind"].isin(["func", "method"])].copy()
    ch["key"] = ch["path"] + ":" + ch["qual"]
    ch = ch.sort_values("dense", ascending=False, kind="stable").drop_duplicates("key").head(KEEP).reset_index(drop=True)
    ch["content"] = [f"{p}\n{q}\n{t}" if i < top else "" for i, (p, q, t) in enumerate(zip(ch["path"], ch["qual"], ch["text"]))]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    ch[["key", "path", "qual", "dense", "content"]].to_parquet(tmp, compression="zstd")
    tmp.rename(out)
    return {"instance_id": instance_id, "status": "ok", "functions": len(ch)}


# ---------------------------------------------------------------------- prompt
def _replace_number(s: str) -> str:
    return re.sub(r"\[(\d+)\]", r"(\1)", s)


def output_tokens(tok, window: int) -> int:
    """Generation limit, computed as in the official `num_output_tokens`."""
    return len(tok.encode(" > ".join(f"[{chr(ord('A') + i)}]" for i in range(window)))) + 2


def build_prompt(tok, query: str, doc_tokens: list, n_out: int, fix=lambda s: s):
    """Official `create_prompt` for rerank_type="code", numeric identifiers.
    `doc_tokens` are the tokenized candidate texts. Returns (prompt, n_tokens)."""
    num = len(doc_tokens)
    q_all = tok.tokenize(query)
    max_query_len, max_doc = len(tok.encode(query)), MAX_DOC_TOKENS
    while True:
        q_tokens = q_all[:int(max_query_len)]
        q = tok.convert_tokens_to_string(q_tokens)
        prefix = PREFIX.format(num=num, query=q)
        ctx = prefix + "\n"
        for rank, dt in enumerate(doc_tokens, 1):
            ctx += f"[{rank}] {_replace_number(tok.convert_tokens_to_string(dt[:int(max_doc)]))}\n"
        ctx += POST.format(query=q, num=num)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ctx}]
        prompt = fix(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        n = len(tok.encode(prompt))
        if n <= CONTEXT - n_out:
            return prompt, n
        if len(q_tokens) + len(tok.encode(prefix)) > CONTEXT - MIN_DOC_TOKENS * num - n_out:
            max_query_len -= (n - (CONTEXT - n_out)) // 2 + 1          # shorten the issue
        else:
            max_doc -= max(1, (n - CONTEXT + n_out) // (num * 4))      # shorten the functions


def parse_permutation(response: str, n: int) -> list:
    """Official `_clean_response` + `receive_permutation`: 1-based identifiers in
    answer order, duplicates and out-of-range ids dropped, missing ones appended
    in their previous order. Returns 0-based positions inside the window."""
    cleaned = "".join(c if c.isdigit() else " " for c in response).strip()
    out = []
    for x in cleaned.split():
        i = int(x) - 1
        if 0 <= i < n and i not in out:
            out.append(i)
    return out + [i for i in range(n) if i not in out]


def windows(n: int, window: int = WINDOW, step: int = STEP) -> list:
    """(start, end) of the official back-to-front sliding window over n items."""
    out, end, start = [], n, n - window
    while end > 0 and start + step != 0:
        start = max(start, 0)
        out.append((start, end))
        end, start = end - step, start - step
    return out


# ----------------------------------------------------------------------- model
def load(device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = dense.local_model_path(MODEL)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to(device).eval()
    return tok, model


def generate(tok, model, prompts: list, n_tokens: list, n_out: int, token_budget: int = 20_000, max_batch: int = 8) -> list:
    """Greedy answers for a list of prompts. Batches are formed from the longest
    prompt down under a padded-token budget; a batch that does not fit in
    memory is split."""
    import torch

    order = np.argsort([-n for n in n_tokens])
    answers = [None] * len(prompts)

    def run(ids):
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=n_out, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if len(ids) == 1:
                raise
            run(ids[: len(ids) // 2])
            run(ids[len(ids) // 2:])
            return
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, row in zip(ids, new):
            row = row.tolist()
            n_gen = next((k + 1 for k, t in enumerate(row) if t == tok.eos_token_id), len(row))   # the end token is billed too
            answers[i] = (tok.decode(row[:n_gen], skip_special_tokens=True), n_gen)

    i = 0
    while i < len(order):
        longest = n_tokens[order[i]]
        bs = int(max(1, min(max_batch, token_budget // max(longest, 1))))
        run([int(j) for j in order[i:i + bs]])
        i += bs
    return answers


def result_path(top_k: int, instance_id: str, source: str = "dense"):
    return OUT / TAG / source / f"top{top_k}" / f"{instance_id}.json"


def rerank(tok, model, instance_ids, queries: dict, top_k: int, log=print, fix=lambda s: s, source: str = "dense"):
    """Sliding-window rerank of the best `top_k` candidates of every issue. The
    windows of one issue depend on each other, so the issues advance together,
    one window per round."""
    n_out = output_tokens(tok, WINDOW)
    todo = [i for i in instance_ids if not result_path(top_k, i, source).exists()]
    state = {}
    for iid in todo:
        c = pd.read_parquet(cand_path(iid, source)).head(top_k)
        state[iid] = dict(keys=c["key"].tolist(), toks=[tok.tokenize(t)[:MAX_DOC_TOKENS] for t in c["content"]],
                          order=list(range(len(c))), win=windows(len(c)), prompt_tokens=0, gen_tokens=0, calls=0, responses=[])
    rounds = max((len(s["win"]) for s in state.values()), default=0)
    for r in range(rounds):
        active = [iid for iid in todo if r < len(state[iid]["win"])]
        prompts, counts = [], []
        for iid in active:
            s = state[iid]
            a, b = s["win"][r]
            p, n = build_prompt(tok, queries[iid], [s["toks"][j] for j in s["order"][a:b]], n_out, fix)
            prompts.append(p)
            counts.append(n)
        answers = generate(tok, model, prompts, counts, n_out)
        for iid, n, (text, n_gen) in zip(active, counts, answers):
            s = state[iid]
            a, b = s["win"][r]
            cur = s["order"][a:b]
            s["order"][a:b] = [cur[j] for j in parse_permutation(text, b - a)]
            s["prompt_tokens"] += n
            s["gen_tokens"] += n_gen
            s["calls"] += 1
            s["responses"].append(text)
        log(f"[{TAG}/{source}/top{top_k}] round {r + 1}/{rounds}: {len(active)} prompts, {sum(counts) / 1e6:.2f}M tokens")
    for iid in todo:
        s = state[iid]
        p = result_path(top_k, iid, source)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(keys=[s["keys"][j] for j in s["order"]], prompt_tokens=s["prompt_tokens"],
                                       gen_tokens=s["gen_tokens"], calls=s["calls"], responses=s["responses"])))
        tmp.rename(p)


# --------------------------------------------------------------------- scoring
def ranking(instance_id: str, top_k: int, source: str = "dense") -> tuple:
    """(function keys best first, tokens). top_k = 0 is the source ranking alone.
    Tokens = what the source ranking cost (0 for a free first stage) + the reranker's prompt and generated tokens."""
    c = pd.read_parquet(cand_path(instance_id, source))
    keys = c["key"].tolist()
    extra = float(c["extra_tokens"].iloc[0]) if "extra_tokens" in c.columns and len(c) else 0.0
    if top_k == 0:
        return keys, extra
    r = json.loads(result_path(top_k, instance_id, source).read_text())
    head = r["keys"]
    seen = set(head)
    return head + [k for k in keys if k not in seen], extra + r["prompt_tokens"] + r["gen_tokens"]


def metrics(keys: list, gold_fn: set, gold_files: set) -> dict:
    """Function- and file-level metrics of one ranking. Gold targets that are
    not ranked count as misses; acc@k = every gold target inside the top k. A
    file is ranked by its best function, as in the SWERank paper."""
    def one(ranked, gold, prefix):
        pos = {k: i + 1 for i, k in enumerate(ranked)}
        gr = sorted(pos[g] for g in gold if g in pos)
        first = gr[0] if gr else np.inf
        n = max(len(gold), 1)
        return {f"{prefix}mrr": 1.0 / first if np.isfinite(first) else 0.0, f"{prefix}hit1": float(first <= 1),
                f"{prefix}acc5": float(sum(g <= 5 for g in gr) == len(gold) and len(gold) > 0),
                f"{prefix}acc10": float(sum(g <= 10 for g in gr) == len(gold) and len(gold) > 0),
                f"{prefix}recall10": sum(g <= 10 for g in gr) / n}
    files = list(dict.fromkeys(k.split(":", 1)[0] for k in keys))
    return {**one(keys, gold_fn, "fn_"), **one(files, gold_files, "file_")}
