"""Trajectory evaluation, anytime curves and repository-clustered bootstrap."""
import numpy as np
import pandas as pd

from .belief import Belief, group_q
from .env import READ, SKIM, Episode, Session

MAX_BUDGET = 64_000
BUDGETS = np.unique(np.round(np.geomspace(500, MAX_BUDGET, 29)).astype(int))
METRICS = ["hit1", "hit5", "hit10", "mrr", "recall5", "recall10", "acc5", "acc10", "acc1"]


def metrics_from_scores(scores: np.ndarray, ep: Episode) -> dict:
    """Ranking metrics for one issue given a score per pool candidate. Gold
    targets outside the pool count as misses. acc@k is the LocAgent/SWERank
    definition: every gold target is inside the top k."""
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(ep.n, dtype=np.int64)
    rank[order] = np.arange(1, ep.n + 1)
    gr = np.sort(rank[ep.gold]) if ep.gold.any() else np.array([], dtype=np.int64)
    first = gr[0] if len(gr) else np.inf
    in5, in10 = int((gr <= 5).sum()), int((gr <= 10).sum())
    return dict(
        hit1=float(first <= 1), hit5=float(first <= 5), hit10=float(first <= 10),
        mrr=float(1.0 / first) if np.isfinite(first) else 0.0,
        recall5=in5 / ep.n_gold, recall10=in10 / ep.n_gold,
        acc5=float(in5 == ep.n_gold), acc10=float(in10 == ep.n_gold), acc1=float(ep.n_gold == 1 and first <= 1),
    )


def native_scores(has, score, base_rank):
    """Classic rerank scoring: read candidates by judge score, then candidates
    that only have a group outline, then everything else in first-stage order."""
    tier = np.where(has[:, READ], 2.0, np.where(has[:, SKIM], 1.0, 0.0))
    s = np.where(has[:, READ], score[:, READ], np.where(has[:, SKIM], score[:, SKIM], 0.0))
    s = np.where(tier > 0, 1.0 / (1.0 + np.exp(-s / 4.0)), 0.0) + 1e-3 / (2.0 + base_rank)  # ties: first-stage order
    return tier * 10.0 + s


def evaluate_actions(ep: Episode, actions, ranker: Belief, base_rank: np.ndarray = None) -> pd.DataFrame:
    """Metrics after every prefix of an action sequence, under two rankers:
    the shared belief model and the classic judge-sort ranker."""
    has_r, r_score = np.zeros(ep.n, dtype=bool), np.zeros(ep.n)
    has_g, g_score = np.zeros(ep.G, dtype=bool), np.zeros(ep.G)
    l0 = ranker.l0(ep.X)
    q = group_q(l0, ep.grp, ep.members)
    if base_rank is None:
        base_rank = np.argsort(np.argsort(-l0, kind="stable"))
    rows, spent = [], 0.0

    def snap(t):
        st = ranker.compute(l0, q, has_r, r_score, has_g, g_score, ep.grp, ep.A1, ep.A2)
        has = np.zeros((ep.n, 2), dtype=bool)
        score = np.zeros((ep.n, 2))
        has[:, READ], score[:, READ] = has_r, r_score
        m = ep.grp >= 0
        has[m, SKIM], score[m, SKIM] = has_g[ep.grp[m]], g_score[ep.grp[m]]
        r = dict(t=t, spent=spent)
        r.update({f"b_{k}": v for k, v in metrics_from_scores(st.logit, ep).items()})
        r.update({f"n_{k}": v for k, v in metrics_from_scores(native_scores(has, score, base_rank), ep).items()})
        rows.append(r)

    snap(0)
    for t, (view, i, c) in enumerate(actions, 1):
        if view == READ:
            has_r[i], r_score[i] = True, ep.robs[i]
        else:
            has_g[i], g_score[i] = True, ep.gobs[i]
        spent += c
        snap(t)
    return pd.DataFrame(rows)


def final_scores(ep: Episode, actions, ranker: Belief) -> np.ndarray:
    """Belief logits after an action sequence: the ranking a policy hands back."""
    has_r, r_score = np.zeros(ep.n, dtype=bool), np.zeros(ep.n)
    has_g, g_score = np.zeros(ep.G, dtype=bool), np.zeros(ep.G)
    for view, i, _ in actions:
        if view == READ:
            has_r[i], r_score[i] = True, ep.robs[i]
        else:
            has_g[i], g_score[i] = True, ep.gobs[i]
    l0 = ranker.l0(ep.X)
    return ranker.compute(l0, group_q(l0, ep.grp, ep.members), has_r, r_score, has_g, g_score, ep.grp, ep.A1, ep.A2).logit


def at_budgets(traj: pd.DataFrame, budgets=BUDGETS) -> pd.DataFrame:
    """State of a trajectory after spending at most B tokens, for each B."""
    idx = np.searchsorted(traj["spent"].to_numpy(), budgets, side="right") - 1
    out = traj.iloc[idx].reset_index(drop=True)
    out.insert(0, "budget", budgets)
    return out


def tokens_to_success(traj: pd.DataFrame, col: str = "b_acc5") -> float:
    """Tokens spent when all gold files first sit in the top 5 (inf if never)."""
    ok = np.flatnonzero(traj[col].to_numpy() >= 1.0)
    return float(traj["spent"].iloc[ok[0]]) if len(ok) else np.inf


def run_policy(ep: Episode, fn, selector: Belief, ranker: Belief, max_budget=MAX_BUDGET, with_trace=False, **params):
    sess = Session(ep, max_budget)
    fn(sess, selector, **params)
    return (sess.actions, sess.trace) if with_trace else sess.actions


# ----------------------------------------------------------------- statistics
def anytime_auc(df: pd.DataFrame, metric: str, lo: int = 1000, hi: int = MAX_BUDGET) -> pd.Series:
    """Per-issue mean of a metric over log-spaced budgets in [lo, hi]."""
    d = df[(df["budget"] >= lo) & (df["budget"] <= hi)]
    return d.groupby("instance_id")[metric].mean()


def cluster_bootstrap(values: pd.Series, clusters: pd.Series, n_boot: int = 2000, seed: int = 0):
    """Mean and 95% interval of per-issue values, resampling repositories."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"v": values.to_numpy(), "c": clusters.loc[values.index].to_numpy()})
    sums = g.groupby("c")["v"].agg(["sum", "count"]).to_numpy()
    k = len(sums)
    draws = rng.integers(0, k, size=(n_boot, k))
    means = sums[draws, 0].sum(1) / sums[draws, 1].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(g["v"].mean()), float(lo), float(hi)


def paired_bootstrap(a: pd.Series, b: pd.Series, clusters: pd.Series, n_boot: int = 2000, seed: int = 0):
    """Mean difference a - b with a 95% repository-clustered interval and the
    fraction of resamples in which a > b."""
    d = (a - b.loc[a.index])
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"v": d.to_numpy(), "c": clusters.loc[d.index].to_numpy()})
    sums = g.groupby("c")["v"].agg(["sum", "count"]).to_numpy()
    k = len(sums)
    draws = rng.integers(0, k, size=(n_boot, k))
    means = sums[draws, 0].sum(1) / sums[draws, 1].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((means > 0).mean())


BASELINES = ("rank_read", "rank_skim", "gar", "cascade", "cascade_m5", "cascade_m10", "cascade_m40", "cascade_all",
             "posterior_greedy", "posterior_per_token")


def credit_best_ranker(curves: pd.DataFrame, metrics=METRICS, rankers: dict = None) -> tuple:
    """Baselines are scored with two rankers: the shared belief model (b_*) and
    the classic judge-sort (n_*). Credit each baseline with whichever gives it
    the higher anytime MRR, by overwriting its b_* columns. CARS and its
    ablations always use the belief ranker. Returns (curves, {policy: ranker}).

    `rankers` fixes the choice instead of making it on these curves: on the test
    split it must be the choice made on the development pool."""
    c = curves.copy()
    used = {}
    for pol in BASELINES:
        m = (c["policy"] == pol)
        if not m.any():
            continue
        d = c[m & (c["budget"] >= 1000)]
        if rankers is not None:
            if pol not in rankers:
                raise KeyError(f"no development ranker choice for baseline {pol}")
            native = rankers[pol] == "judge-sort"
        else:
            native = d["n_mrr"].mean() > d["b_mrr"].mean()
        used[pol] = "judge-sort" if native else "belief"
        if native:
            for k in metrics:
                c.loc[m, f"b_{k}"] = c.loc[m, f"n_{k}"]
    return c, used
