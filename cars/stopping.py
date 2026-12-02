"""Stopping rules on top of an anytime policy.

The inspection order of an anytime policy does not depend on when it stops, so
every stopping rule is evaluated on the same cached trajectory ("trace"): one
row per prefix of the action sequence, with the tokens spent, a label-free
state, and the ranking metrics at that prefix. A rule maps the state columns to
a stop prefix. The metric columns are read only by the evaluator.

Rule families (all take a hard budget cap B as well):
  fixed      stop at the cap                                   (reference)
  conf       stop when the top belief reaches tau              (belief-based)
  gain       stop when the controller's best expected belief
             change per token falls below g                    (belief-based, CARS only)
  skip       spend nothing if a zero-token score says reading
             will not help, otherwise spend up to the cap      (belief-based triage)
  allocate   per-issue budget B * (1 + kappa * (s - mean s) / mean s) from a
             fitted "reading will help" score s; kappa = 0 is the fixed budget
  verdict    stop at the first inspection the judge scores above s   (LLM-based, free)
  critic     at spend checkpoints, ask an LLM whether the search can stop;
             its prompt tokens are charged to the budget           (LLM-based, paid)
Bounds (not rules): hindsight best prefix, perfect triage.
"""
import numpy as np
import pandas as pd

from . import eval as ev
from .belief import Belief, entropy, group_q
from .env import READ, Episode

STATE = ["p1", "p2", "margin", "sum5", "sum_p", "ent10", "n_read", "n_skim", "top_read", "top_evd",
         "max_read", "max_any", "gain", "n"]
METRICS = ["mrr", "hit1", "acc5", "acc10", "recall10"]
CHECKPOINTS = (0, 1000, 2000, 4000, 8000, 16000, 32000)
CAPS = np.concatenate([[0], np.unique(np.round(np.geomspace(250, ev.MAX_BUDGET, 65)))]).astype(float)
TARGETS = (1000, 2000, 4000, 8000, 16000)
LAMBDAS = (1e-6, 3e-6, 1e-5)        # price of a token in reciprocal-rank units: 1 MRR point per 10k / 3.3k / 1k tokens
PRIOR_FEATURES = ["p1", "p2", "margin", "sum5", "sum_p", "ent10", "log_n"]
NEVER = 10**9


# ------------------------------------------------------------------- tracing
def trace(ep: Episode, actions: list, gains: list, belief: Belief) -> tuple:
    """Per-prefix table of one trajectory, and the top-5 list at every spend
    checkpoint (what an LLM critic may be shown). `gains[t]` is the policy's own
    score of action t (CARS: expected belief change per token), if it has one."""
    n = ep.n
    has_r, r_score = np.zeros(n, dtype=bool), np.zeros(n)
    has_g, g_score = np.zeros(ep.G, dtype=bool), np.zeros(ep.G)
    l0 = belief.l0(ep.X)
    q = group_q(l0, ep.grp, ep.members)
    rows, tops, spent = [], [], 0.0

    def snap(t):
        nonlocal spent
        st = belief.compute(l0, q, has_r, r_score, has_g, g_score, ep.grp, ep.A1, ep.A2)
        order = np.argsort(-st.logit, kind="stable")
        top, p = int(order[0]), st.p
        g_top = ep.grp[top]
        m = ev.metrics_from_scores(st.logit, ep)
        max_read = float(r_score[has_r].max()) if has_r.any() else -99.0
        max_skim = float(g_score[has_g].max()) if has_g.any() else -99.0
        gain = float(gains[t]) if t < len(gains) else (0.0 if len(gains) else np.nan)
        rows.append(dict(
            t=t, spent=spent, **{k: m[k] for k in METRICS},
            p1=float(p[order[0]]), p2=float(p[order[1]]) if n > 1 else 0.0,
            margin=float(np.clip(st.logit[order[0]] - (st.logit[order[1]] if n > 1 else -10.0), -10, 10)),
            sum5=float(p[order[:5]].sum()), sum_p=float(p.sum()), ent10=float(entropy(p[order[:10]]).sum()),
            n_read=int(has_r.sum()), n_skim=int(has_g.sum()), top_read=float(has_r[top]),
            top_evd=float(has_r[top] or (g_top >= 0 and has_g[g_top])),
            max_read=max_read, max_any=max(max_read, max_skim), gain=gain, n=n))
        idx = order[:5]
        grp = ep.grp[idx]
        has_out = np.array([g >= 0 and bool(has_g[g]) for g in grp])
        tops.append(dict(cand=[ep.names[j] for j in idx], p=[float(p[j]) for j in idx],
                         has_read=[bool(has_r[j]) for j in idx],
                         read=[float(r_score[j]) if has_r[j] else None for j in idx],
                         has_outline=[bool(h) for h in has_out],
                         outline=[float(g_score[g]) if h else None for g, h in zip(grp, has_out)]))

    snap(0)
    for t, (view, i, c) in enumerate(actions, 1):
        if view == READ:
            has_r[i], r_score[i] = True, ep.robs[i]
        else:
            has_g[i], g_score[i] = True, ep.gobs[i]
        spent += c
        snap(t)
    tr = pd.DataFrame(rows)
    # what is known about the top five at each spend checkpoint (only evidence that was paid for)
    ck = []
    sp = tr["spent"].to_numpy()
    for c in CHECKPOINTS:
        hit = np.flatnonzero(sp >= c)
        if not len(hit):
            break
        t = int(hit[0])
        ck.append(dict(ck=c, t=t, spent=float(sp[t]), **tops[t]))
    return tr, pd.DataFrame(ck)


def load_traces(path, policy: str) -> list:
    """Traces of one policy as a list of dicts of arrays, one per issue."""
    df = pd.read_parquet(path)
    df = df[df["policy"] == policy].sort_values(["instance_id", "t"])
    out = []
    for iid, g in df.groupby("instance_id", sort=False):
        d = {c: g[c].to_numpy() for c in ["spent"] + METRICS + STATE}
        d.update(instance_id=iid, repo=g["repo"].iloc[0], fold=int(g["fold"].iloc[0]))
        d["log_n"] = np.log(np.maximum(d["n"], 1.0))
        out.append(d)
    return out


def attach_critic(traces: list, critic: pd.DataFrame, name: str):
    """Add the scores of one critic (rows: instance_id, t, n_tokens, score) to the traces."""
    by = {iid: g.sort_values("t") for iid, g in critic.groupby("instance_id")}
    for tr in traces:
        g = by.get(tr["instance_id"])
        if g is None:
            raise KeyError(f"no critic scores for {tr['instance_id']}")
        tr[f"ck_t_{name}"], tr[f"ck_cost_{name}"], tr[f"ck_score_{name}"] = (
            g["t"].to_numpy(), g["n_tokens"].to_numpy(dtype=float) + 1.0, g["score"].to_numpy(dtype=float))


# ---------------------------------------------------------------------- rules
def _cap_index(tr, caps):
    return np.searchsorted(tr["spent"], caps, side="right") - 1


def _first(mask):
    hit = np.flatnonzero(mask)
    return int(hit[0]) if len(hit) else NEVER


class Fixed:
    name, grid = "fixed", [None]

    def fit(self, train):
        return None

    def stops(self, model, traces, caps=CAPS):
        idx = np.stack([_cap_index(tr, caps) for tr in traces], axis=1)[None]      # [1, C, N]
        return idx, np.zeros(idx.shape)


class Threshold:
    """Stop at the first prefix whose signal reaches the threshold (or at the cap)."""

    def __init__(self, name, signal, grid):
        self.name, self.signal, self.grid = name, signal, list(grid)

    def fit(self, train):
        return None

    def stops(self, model, traces, caps=CAPS):
        idx = np.zeros((len(self.grid), len(caps), len(traces)), dtype=np.int64)
        for i, tr in enumerate(traces):
            cap, s = _cap_index(tr, caps), self.signal(tr)
            for a, thr in enumerate(self.grid):
                idx[a, :, i] = np.minimum(_first(s >= thr), cap)
        return idx, np.zeros(idx.shape)


class _Scored:
    """Families that use a fitted zero-token score "reading will help"."""
    horizon = 16000

    def fit(self, train):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = np.array([[tr[f][0] for f in PRIOR_FEATURES] for tr in train])
        y = np.array([tr["mrr"][_cap_index(tr, [self.horizon])[0]] > tr["mrr"][0] + 1e-9 for tr in train])
        if y.all() or not y.any():
            return dict(clf=None, mean=float(y.mean()))
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X, y)
        return dict(clf=clf, mean=float(clf.predict_proba(X)[:, 1].mean()))

    def score(self, model, traces):
        if model["clf"] is None:
            return np.full(len(traces), model["mean"])
        return model["clf"].predict_proba(np.array([[tr[f][0] for f in PRIOR_FEATURES] for tr in traces]))[:, 1]


class Skip(_Scored):
    """Triage at zero tokens: skip the issue if the score is below tau."""
    name = "skip"

    def __init__(self, grid=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)):
        self.grid = list(grid)

    def stops(self, model, traces, caps=CAPS):
        s = self.score(model, traces)
        idx = np.zeros((len(self.grid), len(caps), len(traces)), dtype=np.int64)
        for i, tr in enumerate(traces):
            cap = _cap_index(tr, caps)
            for a, thr in enumerate(self.grid):
                idx[a, :, i] = 0 if s[i] < thr else cap
        return idx, np.zeros(idx.shape)


class Allocate(_Scored):
    """Nested allocation: budget_i = B * (1 + kappa * (s_i - mean s) / mean s); kappa = 0 is the fixed budget."""
    name = "allocate"

    def __init__(self, grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.5)):
        self.grid = list(grid)

    def stops(self, model, traces, caps=CAPS):
        s = self.score(model, traces)
        rel = (s - model["mean"]) / max(model["mean"], 1e-6)
        idx = np.zeros((len(self.grid), len(caps), len(traces)), dtype=np.int64)
        for i, tr in enumerate(traces):
            for a, kappa in enumerate(self.grid):
                idx[a, :, i] = _cap_index(tr, np.clip(caps * (1.0 + kappa * rel[i]), 0.0, None))
        return idx, np.zeros(idx.shape)


class Critic:
    """Ask an LLM at spend checkpoints; stop when its log-odds reach theta. The
    question's tokens count against the cap unless `charged` is False (which
    bounds the value of the signal)."""

    def __init__(self, critic: str, charged=True, grid=(-4, -2, -1, 0, 1, 2, 3, 4, 6), first_checkpoint=0, triage=False):
        self.critic, self.charged, self.grid, self.first, self.triage = critic, charged, list(grid), first_checkpoint, triage
        self.name = (f"critic:{critic}" + ("" if charged else ":free") + (f":from{first_checkpoint}" if first_checkpoint else "")
                     + (":triage" if triage else ""))      # triage: one question before any inspection, then no more

    def fit(self, train):
        return None

    def stops(self, model, traces, caps=CAPS):
        P, C, N = len(self.grid), len(caps), len(traces)
        idx, extra = np.zeros((P, C, N), dtype=np.int64), np.zeros((P, C, N))
        for i, tr in enumerate(traces):
            sp = tr["spent"]
            ts, cost, score = tr[f"ck_t_{self.critic}"], tr[f"ck_cost_{self.critic}"], tr[f"ck_score_{self.critic}"]
            keep = (sp[ts] >= self.first) & ((sp[ts] == 0) if self.triage else True)
            ts, cost, score = ts[keep], (cost[keep] if self.charged else np.zeros(int(keep.sum()))), score[keep]
            for a, theta in enumerate(self.grid):
                for c, cap in enumerate(caps):
                    paid, stop = 0.0, -1
                    for t, k, s in zip(ts, cost, score):
                        if sp[t] + paid + k > cap:        # this checkpoint, or its question, is not affordable
                            break
                        paid += k
                        if s >= theta:
                            stop = int(t)
                            break
                    if stop < 0:
                        stop = int(np.searchsorted(sp, cap - paid, side="right") - 1)
                    idx[a, c, i], extra[a, c, i] = stop, paid
        return idx, extra


def families(policy: str, critics=()) -> list:
    out = [Fixed(),
           Threshold("conf", lambda tr: tr["p1"], (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)),
           Skip(), Allocate(),
           Threshold("verdict", lambda tr: tr["max_read"], (-1, 0, 1, 2, 3, 4, 5, 6, 8)),
           Threshold("verdict_any", lambda tr: tr["max_any"], (-1, 0, 1, 2, 3, 4, 5, 6, 8))]
    if policy == "cars":      # stop when the best available expected belief change per token is below g
        out.insert(2, Threshold("gain", lambda tr: -tr["gain"], [-g for g in np.geomspace(3e-7, 3e-4, 10)]))
    # naive versions with the threshold fixed in advance (only the cap is chosen): what a hand-set rule does
    out += [Threshold("conf=0.9", lambda tr: tr["p1"], (0.9,)), Threshold("verdict=Yes", lambda tr: tr["max_read"], (0.0,))]
    for c in critics:
        out += [Critic(c), Critic(c, charged=False), Critic(c, triage=True), Critic(c, grid=(0.0,))]
        out[-1].name = f"critic:{c}=Yes"
    return out


# ----------------------------------------------------------------- evaluation
def gather(traces, idx, extra, cols=("mrr", "hit1", "acc10")) -> dict:
    """Outcome arrays [P, C, N] of a family: total tokens and metrics at the stop prefix."""
    out = {c: np.zeros(idx.shape) for c in cols}
    out["spend"] = np.zeros(idx.shape)
    for i, tr in enumerate(traces):
        j = idx[:, :, i]
        out["spend"][:, :, i] = tr["spent"][j] + extra[:, :, i]
        for c in cols:
            out[c][:, :, i] = tr[c][j]
    return out


def choose(o: dict, target: float = None, lam: float = None) -> tuple:
    """Parameters (p, c) with the best training MRR under a mean-spend target,
    or the best training net utility MRR - lam * tokens."""
    spend, q = o["spend"].mean(2), o["mrr"].mean(2)
    score = q - lam * spend if lam is not None else np.where(spend <= target, q, -1.0)
    return np.unravel_index(int(np.argmax(score)), score.shape)


def matched_fixed(fixed: dict, mean_spend: float, col="mrr") -> np.ndarray:
    """Per-issue metric of the fixed budget (a mix of two adjacent caps) whose mean spend equals `mean_spend`."""
    ms = fixed["spend"][0].mean(1)                     # increasing in the cap
    hi = int(np.searchsorted(ms, mean_spend, side="left"))
    if hi <= 0:
        return fixed[col][0, 0]
    if hi >= len(ms):
        return fixed[col][0, -1]
    lo = hi - 1
    w = (mean_spend - ms[lo]) / max(ms[hi] - ms[lo], 1e-9)
    return (1 - w) * fixed[col][0, lo] + w * fixed[col][0, hi]


def permuted(traces, budgets: np.ndarray, col="mrr", reps: int = 200, seed: int = 0) -> tuple:
    """Dispersion control: the same per-issue budgets, assigned to issues at
    random. Returns (mean spend, mean metric) over the permutations."""
    rng = np.random.default_rng(seed)
    n = len(traces)
    sp, q = np.zeros((reps, n)), np.zeros((reps, n))
    for r in range(reps):
        b = rng.permutation(budgets)
        for i, tr in enumerate(traces):
            j = int(np.searchsorted(tr["spent"], b[i] + 1e-9, side="right") - 1)
            sp[r, i], q[r, i] = tr["spent"][j], tr[col][j]
    return float(sp.mean()), q.mean(0)


def bounds(traces, caps=CAPS) -> dict:
    """Upper bounds per cap. hindsight: the best prefix within the cap (earliest
    if tied). triage: spend up to the cap only when that improves on zero tokens."""
    N, C = len(traces), len(caps)
    h_sp, h_q, t_sp, t_q = (np.zeros((C, N)) for _ in range(4))
    for i, tr in enumerate(traces):
        cap = _cap_index(tr, caps)
        for c, j in enumerate(cap):
            k = int(np.argmax(tr["mrr"][: j + 1]))
            h_sp[c, i], h_q[c, i] = tr["spent"][k], tr["mrr"][k]
            better = tr["mrr"][j] > tr["mrr"][0] + 1e-9
            t_sp[c, i], t_q[c, i] = (tr["spent"][j], tr["mrr"][j]) if better else (0.0, tr["mrr"][0])
    return dict(hindsight=dict(spend=h_sp, mrr=h_q), triage=dict(spend=t_sp, mrr=t_q))


def signal_auroc(traces, signal, checkpoint: float) -> float:
    """AUROC of a signal (higher = safer to stop) for "more reading does not
    raise the reciprocal rank", over issues that reach the checkpoint."""
    from sklearn.metrics import roc_auc_score

    s, y = [], []
    for tr in traces:
        hit = np.flatnonzero(tr["spent"] >= checkpoint)
        if not len(hit):
            continue
        t = int(hit[0])
        val = signal(tr, t)
        if val is None or not np.isfinite(val):
            continue
        s.append(val)
        y.append(float(tr["mrr"][-1] <= tr["mrr"][t] + 1e-9))
    y = np.array(y)
    return float(roc_auc_score(y, np.array(s))) if 0 < y.sum() < len(y) else float("nan")
