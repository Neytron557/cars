"""Pointwise judge through the OpenAI API, cached in the format of cars/judge.py.

Same messages as the local judge (system + user prompt), one output token and
the log-probabilities of the 20 most likely tokens. Score = log-sum-exp of the
tokens that read "yes" minus those that read "no". Cost of a judgment = prompt
tokens reported by the API + 1 output token.

Every response is stored raw (data/judge_api/<tag>/<kind>/<issue>.jsonl) before
anything is derived from it, every spend is appended to logs/openai_ledger.jsonl,
and nothing is sent once a dollar cap would be exceeded. The key is read from
<project>/.env and never printed.
"""
import asyncio
import hashlib
import json
import math
import os
import time

import numpy as np
import pandas as pd

from . import data, fnlevel, judge, views

MODELS = {   # USD per 1M tokens (input, output), OpenAI pricing page, 2026-11-25
    "gpt-4.1-mini": dict(tag="gpt41mini", usd_in=0.40, usd_out=1.60),
    "gpt-4o-mini": dict(tag="gpt4omini", usd_in=0.15, usd_out=0.60),
    "gpt-4.1": dict(tag="gpt41", usd_in=2.00, usd_out=8.00),
    "gpt-6-luna": dict(tag="gpt6luna", usd_in=0.10, usd_out=0.50, reasoning=True),
}
RAW = data.DATA / "judge_api"
LEDGER = data.ROOT / "logs" / "openai_ledger.jsonl"
CAP_USD = 45.0          # hard cap for the whole project; the key itself is limited to $50
OVERHEAD = 11           # chat-format tokens per request (measured: forecast 345 + 2 = billed 347), forecast only


def load_key():
    env = data.ROOT / ".env"
    if "OPENAI_API_KEY" not in os.environ and env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (put it in .env)")


def tag_of(model: str) -> str:
    return MODELS[model]["tag"]


def usd(model: str, prompt_tokens: float, completion_tokens: float) -> float:
    m = MODELS[model]
    return (prompt_tokens * m["usd_in"] + completion_tokens * m["usd_out"]) / 1e6


# ------------------------------------------------------------------- requests
_ISSUES = None


def _issue(instance_id: str) -> str:
    global _ISSUES
    if _ISSUES is None:
        _ISSUES = views.load_issues()
    return _ISSUES[instance_id]


def requests_for(instance_id: str, kind: str, top: int = None) -> list:
    """Requests of one issue. kind: 'skim' / 'read' (file views) or 'fn'
    (function bodies). `top` keeps the first N candidates in stored order
    (fused-prior order). The user text is identical to the local judge's."""
    issue = _issue(instance_id)
    out = []
    if kind in ("skim", "read"):
        v = pd.read_parquet(views.VIEWS / f"{instance_id}.parquet")
        v = v[v["view"] == kind]
        if top is not None:
            v = v[v["file_idx"].isin(list(dict.fromkeys(v["file_idx"].tolist()))[:top])]
        for r in v.itertuples():
            out.append(dict(id=int(r.file_idx), path=r.path, view_tokens=int(r.view_tokens),
                            user=views.user_prompt(issue, r.path, kind, r.text, "yesno")))
    elif kind == "fn":
        v = pd.read_parquet(fnlevel.FN / f"{instance_id}.parquet", columns=["key", "path", "qual", "view_text", "view_tokens"])
        if top is not None:
            v = v.head(top)
        for r in v.itertuples():
            out.append(dict(id=r.key, path=r.path, view_tokens=int(r.view_tokens),
                            user=fnlevel.user_prompt(issue, r.path, r.qual, r.view_text)))
    else:
        raise ValueError(kind)
    for q in out:
        q["rid"] = hashlib.sha1((views.SYSTEM + "\n" + q["user"]).encode("utf-8", "replace")).hexdigest()[:16]
    return out


def raw_path(model: str, kind: str, instance_id: str):
    return RAW / tag_of(model) / kind / f"{instance_id}.jsonl"


def load_raw(model: str, kind: str, instance_id: str) -> dict:
    p = raw_path(model, kind, instance_id)
    if not p.exists():
        return {}
    return {r["rid"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


_ENC = None


def count_tokens(texts: list) -> list:
    """Local forecast of prompt tokens (system + user + chat overhead)."""
    global _ENC
    import tiktoken

    if _ENC is None:
        _ENC = tiktoken.get_encoding("o200k_base")
    sys_n = len(_ENC.encode(views.SYSTEM))
    return [len(x) + sys_n + OVERHEAD for x in _ENC.encode_batch(texts, num_threads=4, disallowed_special=())]


def forecast(model: str, instance_ids, kinds, top: int = None) -> dict:
    """Requests, tokens and dollars still to be spent (cached requests excluded)."""
    n, toks = 0, 0
    for iid in instance_ids:
        for kind in kinds:
            done = load_raw(model, kind, iid)
            todo = [q for q in requests_for(iid, kind, top) if q["rid"] not in done]
            n += len(todo)
            toks += sum(count_tokens([q["user"] for q in todo])) if todo else 0
    return dict(requests=n, prompt_tokens=toks, usd=usd(model, toks, n))


# --------------------------------------------------------------------- ledger
def spent_usd(stage: str = None) -> float:
    if not LEDGER.exists():
        return 0.0
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
    return float(sum(r["usd"] for r in rows if stage is None or r.get("stage") == stage))


def _ledger(**row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **row)) + "\n")


# ---------------------------------------------------------------------- calls
def extract(top: list) -> tuple:
    """(lp_yes, lp_no, censored) from [[token, logprob], ...]. A side that is
    not among the returned tokens is set one nat below the smallest returned
    log-probability and flagged (1 = yes missing, 2 = no missing)."""
    def lse(xs):
        m = max(xs)
        return m + math.log(sum(math.exp(x - m) for x in xs))
    ys = [lp for t, lp in top if t.strip().lower() == "yes"]
    ns = [lp for t, lp in top if t.strip().lower() == "no"]
    floor = min(lp for _, lp in top) - 1.0 if top else -30.0
    return (lse(ys) if ys else floor), (lse(ns) if ns else floor), int(not ys) + 2 * int(not ns)


def _params(model: str) -> dict:
    p = dict(model=model, max_completion_tokens=1, logprobs=True, top_logprobs=20, seed=0)
    if MODELS[model].get("reasoning"):       # reasoning models: no reasoning, and at most 5 alternatives are returned
        p.update(reasoning_effort="none", top_logprobs=5)
    else:
        p["temperature"] = 0
    return p


class _Limiter:
    """Requests-per-minute and tokens-per-minute limits as two leaky buckets."""

    def __init__(self, rpm: float, tpm: float):
        self.rpm, self.tpm, self.r, self.t, self.last = rpm, tpm, rpm / 6, tpm / 6, time.monotonic()
        self.lock = asyncio.Lock()

    async def take(self, tokens: float):
        while True:
            async with self.lock:
                now = time.monotonic()
                dt, self.last = now - self.last, now
                self.r = min(self.rpm / 6, self.r + dt * self.rpm / 60)      # at most 10 s of burst
                self.t = min(self.tpm / 6, self.t + dt * self.tpm / 60)
                if self.r >= 1 and self.t >= min(tokens, self.tpm / 6):
                    self.r -= 1
                    self.t -= tokens
                    return
            await asyncio.sleep(0.05)


async def _one(client, model: str, q: dict, sem, limiter, est: int) -> dict:
    async with sem:
        await limiter.take(est)
        r = await client.chat.completions.create(
            messages=[{"role": "system", "content": views.SYSTEM}, {"role": "user", "content": q["user"]}], **_params(model))
    ch = r.choices[0]
    lp = ch.logprobs.content[0] if ch.logprobs and ch.logprobs.content else None
    return dict(rid=q["rid"], id=q["id"], prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens,
                token=lp.token if lp else None, top=[[t.token, t.logprob] for t in lp.top_logprobs] if lp else [],
                model=r.model, fingerprint=getattr(r, "system_fingerprint", None))


async def _run(model, instance_ids, kinds, stage, stage_cap, top, concurrency, rpm, tpm, log, provider=None):
    from openai import AsyncOpenAI

    provider = provider or (lambda iid, kind: requests_for(iid, kind, top))
    load_key()
    client = AsyncOpenAI(max_retries=8, timeout=90)
    sem, limiter = asyncio.Semaphore(concurrency), _Limiter(rpm, tpm)
    t0, n_done, tok_done = time.time(), 0, 0
    for k, iid in enumerate(instance_ids, 1):
        for kind in kinds:
            done = load_raw(model, kind, iid)
            todo = [q for q in provider(iid, kind) if q["rid"] not in done]
            if not todo:
                continue
            est = count_tokens([q["user"] for q in todo])
            need = usd(model, sum(est), len(todo))
            if spent_usd(stage) + need > stage_cap or spent_usd() + need > CAP_USD:
                raise SystemExit(f"cap reached: stage {stage} ${spent_usd(stage):.2f}/{stage_cap}, total ${spent_usd():.2f}/{CAP_USD}; "
                                 f"next batch needs ${need:.2f}")
            res = await asyncio.gather(*[_one(client, model, q, sem, limiter, e) for q, e in zip(todo, est)], return_exceptions=True)
            ok = [r for r in res if isinstance(r, dict)]
            p = raw_path(model, kind, iid)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as f:
                for r in ok:
                    f.write(json.dumps(r) + "\n")
            pt, ct = sum(r["prompt_tokens"] for r in ok), sum(r["completion_tokens"] for r in ok)
            _ledger(stage=stage, model=model, instance_id=iid, kind=kind, requests=len(ok), prompt_tokens=pt,
                    completion_tokens=ct, forecast_tokens=int(sum(est)), usd=usd(model, pt, ct))
            n_done, tok_done = n_done + len(ok), tok_done + pt
            errs = [r for r in res if not isinstance(r, dict)]
            if errs:
                raise SystemExit(f"{len(errs)} requests failed for {iid}/{kind}: {type(errs[0]).__name__}: {str(errs[0])[:300]}")
        if k % 10 == 0 or k == len(instance_ids):
            dt = time.time() - t0
            log(f"[{tag_of(model)}/{stage}] {k}/{len(instance_ids)} issues, {n_done} requests, {tok_done / 1e6:.2f}M tokens, "
                f"{tok_done / max(dt, 1) * 60 / 1e6:.2f}M tok/min, ${spent_usd(stage):.2f} this stage, ${spent_usd():.2f} total, {dt:.0f}s")


def run(model, instance_ids, kinds, stage, stage_cap, top=None, concurrency=48, rpm=400, tpm=150_000, log=print, provider=None):
    """`provider(instance_id, kind) -> [dict(rid, id, user)]` replaces the judge prompts (used by the stop critic)."""
    asyncio.run(_run(model, list(instance_ids), list(kinds), stage, stage_cap, top, concurrency, rpm, tpm, log, provider))


def request_id(user: str) -> str:
    return hashlib.sha1((views.SYSTEM + "\n" + user).encode("utf-8", "replace")).hexdigest()[:16]


# ------------------------------------------------------------------- assemble
def scored(model: str, kind: str, instance_id: str, top: int = None) -> pd.DataFrame:
    """Judgments of one issue from the raw store (rows for answered requests only)."""
    raw = load_raw(model, kind, instance_id)
    rows = []
    for q in requests_for(instance_id, kind, top):
        r = raw.get(q["rid"])
        if r is None:
            continue
        y, n, cens = extract(r["top"])
        rows.append(dict(id=q["id"], path=q["path"], view_tokens=q["view_tokens"], n_tokens=r["prompt_tokens"],
                         lp_yes=y, lp_no=n, censored=cens))
    return pd.DataFrame(rows)


def assemble(model: str, instance_ids, kinds) -> dict:
    """Write the judge caches that cars/env.py reads, for issues whose requests
    are all answered with finite scores. File views of one issue go to one file."""
    tag, done, missing = tag_of(model), 0, []
    for iid in instance_ids:
        parts, complete = [], True
        for kind in [k for k in kinds if k != "fn"]:
            d, n = scored(model, kind, iid), len(requests_for(iid, kind))
            if len(d) != n or not np.isfinite(d[["lp_yes", "lp_no"]].to_numpy()).all():
                complete = False
                break
            d = d.rename(columns={"id": "file_idx"})
            d["view"] = kind
            parts.append(d)
        if complete and parts:
            out = pd.concat(parts, ignore_index=True)[["file_idx", "path", "view", "view_tokens", "n_tokens", "lp_yes", "lp_no"]]
            for c in ("lp_0", "lp_1", "lp_2", "lp_3"):
                out[c] = np.nan
            p = judge.out_path(tag, "yesno", iid)
            p.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(p)
        if "fn" in kinds and complete:
            d, n = scored(model, "fn", iid), len(requests_for(iid, "fn"))
            if len(d) != n or not np.isfinite(d[["lp_yes", "lp_no"]].to_numpy()).all():
                complete = False
            else:
                p = judge.fn_out_path(tag, iid)
                p.parent.mkdir(parents=True, exist_ok=True)
                d.rename(columns={"id": "key"})[["key", "view_tokens", "n_tokens", "lp_yes", "lp_no"]].to_parquet(p)
        done += complete
        if not complete:
            missing.append(iid)
    return dict(tag=tag, complete=done, incomplete=missing)
