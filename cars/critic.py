"""LLM stop critic: at a spend checkpoint, ask an LLM whether the search can stop.

The critic sees the issue and the current five best candidates with what the
search has paid for so far: free metadata (path, qualified name), the earlier
Yes/No verdicts of the judge with their log-odds, and the belief. It sees no
code that was not paid for, and its answer never changes the ranking: it is
only a stop signal. Its prompt tokens are charged to the issue's budget by the
stopping rule (cars/stopping.py, class Critic).

Two prompt variants:
  a  "Is candidate [1] a <unit> that must be modified ...?"
  b  "Is a <unit> that must be modified ... among the candidates above?"
"""
import numpy as np
import pandas as pd

from . import data, judge_api, views

QUESTIONS = {
    "a": "Is candidate [1] a {unit} that must be modified to resolve the issue? Answer with a single word: Yes or No.",
    "b": "Is a {unit} that must be modified to resolve the issue among the candidates above? Answer with a single word: Yes or No.",
}


def _verdict(has, score) -> str:
    return "not inspected" if not has else f"{'Yes' if score > 0 else 'No'} ({score:+.1f})"


def user_prompt(issue_txt: str, level: str, row, variant: str) -> str:
    """Starts with the same issue block as the judge prompts (shared prefix)."""
    unit = "file" if level == "file" else "function"
    lines = []
    for k, (name, p, hr, r, ho, o) in enumerate(zip(row["cand"], row["p"], row["has_read"], row["read"], row["has_outline"], row["outline"]), 1):
        if level == "fn":
            path, qual = name.split(":", 1)
            what = f"{qual} in {path}"
            seen = f"outline of its file judged: {_verdict(ho, o)}; function body judged: {_verdict(hr, r)}"
        else:
            what = name
            seen = f"outline judged: {_verdict(ho, o)}; excerpt judged: {_verdict(hr, r)}"
        lines.append(f"[{k}] {what}\n    estimated probability {float(p):.2f}; {seen}")
    return (
        f"# GitHub issue\n{issue_txt}\n\n"
        f"# Search state\nA search is looking for the {unit} that must be modified to resolve the issue above. It has spent "
        f"{int(row['spent'])} tokens on inspections. \"Judged\" is an earlier Yes/No answer (with log-odds) to whether that "
        f"{unit} needs to be modified; \"not inspected\" means it has not been looked at yet. Current best candidates, most "
        f"likely first:\n" + "\n".join(lines) + "\n\n" + QUESTIONS[variant].format(unit=unit)
    )


def prompts(stem: str, policy: str, variant: str, instance_ids=None) -> pd.DataFrame:
    """One row per (issue, checkpoint) of a policy's trajectories: the critic prompt."""
    level = stem.split("_", 1)[0]
    ck = pd.read_parquet(data.ROOT / "results" / f"checkpoints_{stem}.parquet")
    ck = ck[ck["policy"] == policy]
    if instance_ids is not None:
        ck = ck[ck["instance_id"].isin(set(instance_ids))]
    ck = ck.sort_values(["instance_id", "ck"]).reset_index(drop=True)
    ck["user"] = [user_prompt(judge_api._issue(r["instance_id"]), level, r, variant) for r in ck.to_dict("records")]
    return ck[["instance_id", "ck", "t", "spent", "user"]]


def score_local(tag_model: str, pr: pd.DataFrame, token_budget: int = 12_000) -> pd.DataFrame:
    """Scores from a local judge model (log-odds Yes vs No, prompt tokens)."""
    from . import judge

    tok, model = judge.load(tag_model)
    texts = [tok.apply_chat_template([{"role": "system", "content": views.SYSTEM}, {"role": "user", "content": u}],
                                     tokenize=False, add_generation_prompt=True) for u in pr["user"]]
    n_tokens, logp = judge.score_texts(tok, model, texts, token_budget)
    out = pr[["instance_id", "ck", "t"]].copy()
    out["n_tokens"], out["score"] = n_tokens, logp[:, 0] - logp[:, 1]
    return out


def score_api(model: str, pr: pd.DataFrame, kind: str, stage: str, stage_cap: float, **kw) -> pd.DataFrame:
    """Scores from an API model; raw responses and spend go through cars/judge_api.py."""
    by = {iid: g for iid, g in pr.groupby("instance_id", sort=False)}

    def provider(iid, _kind):
        return [dict(rid=judge_api.request_id(u), id=int(c), user=u) for c, u in zip(by[iid]["ck"], by[iid]["user"])]

    judge_api.run(model, list(by), [kind], stage, stage_cap, provider=provider, **kw)
    rows = []
    for iid, g in by.items():
        raw = judge_api.load_raw(model, kind, iid)
        for r in g.itertuples():
            a = raw[judge_api.request_id(r.user)]
            y, n, _ = judge_api.extract(a["top"])
            rows.append(dict(instance_id=iid, ck=r.ck, t=r.t, n_tokens=a["prompt_tokens"], score=y - n))
    return pd.DataFrame(rows)
