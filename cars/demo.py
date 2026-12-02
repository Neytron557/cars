"""Live demonstration: judge a few issues with a small local model and run CARS
on the fresh judgments (the GPU cell of the Colab notebook).

The zero-token stage (candidate pool, outlines, function bodies) is shipped in
release/demo/; the LLM stage runs live. A T4 (15 GB) holds Qwen2.5-Coder-3B in
half precision.
"""
import json

import numpy as np

from . import data, views

DEMO = data.ROOT / "release" / "demo"
QUESTION_FILE = views.QUESTION["yesno"]


def export(instance_ids):
    """Write the prompts' ingredients for a few issues (run on the server)."""
    import pandas as pd

    from . import fnlevel

    issues = views.load_issues()
    DEMO.mkdir(parents=True, exist_ok=True)
    for iid in instance_ids:
        v = pd.read_parquet(views.VIEWS / f"{iid}.parquet")
        v = v[v["view"] == "skim"]
        f = pd.read_parquet(fnlevel.FN / f"{iid}.parquet", columns=["key", "path", "qual", "view_text"])
        (DEMO / f"{iid}.json").write_text(json.dumps(dict(
            instance_id=iid, issue=issues[iid],
            outlines=[dict(path=r.path, text=r.text) for r in v.itertuples()],
            functions=[dict(key=r.key, path=r.path, qual=r.qual, text=r.view_text) for r in f.itertuples()])))


def load(instance_id: str) -> dict:
    return json.loads((DEMO / f"{instance_id}.json").read_text())


def judge_live(model_name: str, demo: dict, token_budget: int = 6000, device: str = "cuda") -> dict:
    """Score every outline and function of one issue with a local model.
    Returns {"outline": {path: (log-odds, tokens)}, "function": {key: (log-odds, tokens)}}."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import fnlevel, judge

    if not hasattr(judge_live, "_cache") or judge_live._cache[0] != model_name:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device).eval()
        judge_live._cache = (model_name, tok, model)
    _, tok, model = judge_live._cache

    def chat(user):
        return tok.apply_chat_template([{"role": "system", "content": views.SYSTEM}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True)

    texts = [chat(views.user_prompt(demo["issue"], o["path"], "skim", o["text"])) for o in demo["outlines"]]
    texts += [chat(fnlevel.user_prompt(demo["issue"], f["path"], f["qual"], f["text"])) for f in demo["functions"]]
    n_tokens, logp = judge.score_texts(tok, model, texts, token_budget)
    score = logp[:, 0] - logp[:, 1]
    k = len(demo["outlines"])
    return dict(outline={o["path"]: (float(s), int(n)) for o, s, n in zip(demo["outlines"], score[:k], n_tokens[:k])},
                function={f["key"]: (float(s), int(n)) for f, s, n in zip(demo["functions"], score[k:], n_tokens[k:])})


def with_live_scores(ep, live: dict):
    """Copy of a packed function-level episode whose judge scores and costs are the live ones."""
    import dataclasses

    robs = np.array([live["function"][k][0] for k in ep.names])
    rcost = np.array([live["function"][k][1] + 1.0 for k in ep.names])
    gobs, gcost = ep.gobs.copy(), ep.gcost.copy()
    for g, mem in enumerate(ep.members):
        if len(mem):
            path = ep.names[mem[0]].split(":", 1)[0]
            if path in live["outline"] and np.isfinite(ep.gcost[g]):
                gobs[g], gcost[g] = live["outline"][path][0], live["outline"][path][1] + 1.0
    return dataclasses.replace(ep, robs=robs, rcost=rcost, gobs=gobs, gcost=gcost)


def final_ranking(ep, actions, belief, k: int = 5) -> list:
    """Top-k candidates after an action sequence: (name, belief, is_gold)."""
    from .belief import group_q
    from .env import READ

    has_r, r = np.zeros(ep.n, dtype=bool), np.zeros(ep.n)
    has_g, g = np.zeros(ep.G, dtype=bool), np.zeros(ep.G)
    for view, i, _ in actions:
        if view == READ:
            has_r[i], r[i] = True, ep.robs[i]
        else:
            has_g[i], g[i] = True, ep.gobs[i]
    l0 = belief.l0(ep.X)
    st = belief.compute(l0, group_q(l0, ep.grp, ep.members), has_r, r, has_g, g, ep.grp, ep.A1, ep.A2)
    order = np.argsort(-st.logit, kind="stable")[:k]
    return [(ep.names[j], float(st.p[j]), bool(ep.gold[j])) for j in order]
