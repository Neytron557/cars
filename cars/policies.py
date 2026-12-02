"""Evidence-selection policies. Each one acts on a `Session` until it runs out
of budget or of legal inspections. Policies see costs, structure, the free
prior and the judge scores they have paid for; never gold labels.

Two inspection types (see env.py): READ one candidate, SKIM one group outline.
"""
import numpy as np

from .belief import Belief, entropy, info_gain, utility_weights, voi_groups, voi_scores
from .env import READ, SKIM, Session


def _read(sess: Session, f: int) -> bool:
    if sess.has_r[f] or not np.isfinite(sess.rcost[f]) or sess.spent + sess.rcost[f] > sess.max_budget:
        return False
    sess.read(f)
    return True


def _skim(sess: Session, g: int) -> bool:
    if g < 0 or sess.has_g[g] or not np.isfinite(sess.gcost[g]) or sess.spent + sess.gcost[g] > sess.max_budget:
        return False
    sess.skim(g)
    return True


def base_order(sess: Session, belief: Belief, order: str) -> np.ndarray:
    if order == "bm25":
        return sess.bm25_order
    if order == "dense":
        return sess.dense_order
    return np.argsort(-belief.state(sess).l0, kind="stable")


# ------------------------------------------------------------------ baselines
def rank_order(sess, belief, view=READ, order="prior", **_):
    """Retrieve-then-rerank: inspect in first-stage order."""
    for f in base_order(sess, belief, order):
        if view == READ:
            _read(sess, int(f))
        else:
            _skim(sess, int(sess.grp[f]))


def posterior_greedy(sess, belief, beta=0.0, **_):
    """Always read the unread candidate with the highest current posterior
    (beta=1: highest posterior per token, the classic knapsack ratio)."""
    while True:
        ok = sess.can_read()
        if not ok.any():
            return
        p = belief.state(sess).p / np.power(np.where(ok, sess.rcost, 1.0), beta)
        sess.read(int(np.where(ok, p, -1.0).argmax()))


def cascade(sess, belief, M=20, order="prior", **_):
    """Fixed coarse-to-fine cascade: outline the groups of the top M candidates,
    then read by current posterior."""
    for f in base_order(sess, belief, order)[:M]:
        _skim(sess, int(sess.grp[f]))
    posterior_greedy(sess, belief)


def gar(sess, belief, batch=4, order="prior", **_):
    """Graph-based adaptive re-ranking (after MacAvaney et al., CIKM 2022):
    alternate batches between the first-stage frontier and the structural
    neighbours of the best-scored candidates read so far."""
    first = [int(f) for f in base_order(sess, belief, order)]
    graph = {}  # candidate -> priority (judge score of the neighbour that proposed it)
    use_graph = False

    def take(f):
        if _read(sess, f):
            s = sess.r_score[f]
            for g in np.flatnonzero(sess.A1[f]):
                graph[int(g)] = max(graph.get(int(g), -np.inf), s)
            return True
        return False

    while sess.can_read().any():
        took = 0
        if use_graph and graph:
            for f in sorted(graph, key=lambda g: -graph[g]):
                if took >= batch:
                    break
                took += take(f)
                graph.pop(f, None)
        if took == 0:
            for f in first:
                if took >= batch:
                    break
                if not sess.has_r[f]:
                    took += take(f)
            if took == 0:
                return
        use_graph = not use_graph
        graph = {f: pr for f, pr in graph.items() if not sess.has_r[f]}


# ----------------------------------------------------------------------- CARS
def cars(sess, belief, views=(SKIM, READ), beta=1.0, gain="move", eta=0.1, weights="dcg", K=5, **_):
    """Coverage-aware repository search: at every step buy the inspection with
    the largest estimated gain per token, score = gain / cost**beta.

    A READ informs one candidate. A SKIM (group outline) informs every
    candidate in the group at once, so its gain is summed over the group: cheap,
    broad evidence gets bought before narrow, expensive evidence whenever it
    covers more uncertain probability mass per token.

    gain = "move"  expected absolute belief change of the covered candidates
                   (default; an information-seeking rule)
           "info"  expected information gain in bits (Lindley, 1956); performs
                   the same within noise
           "voi"   myopic value of information for the rank-weighted top-K list,
                   plus eta * "move" as a tie-breaker on plateaus
    """
    w = utility_weights(weights, min(K, max(sess.n - 1, 1)))
    while True:
        can_r = sess.can_read() if READ in views else np.zeros(sess.n, dtype=bool)
        can_g = sess.can_skim() if SKIM in views else np.zeros(sess.G, dtype=bool)
        if can_g.any():  # an outline is pointless once every member has been read
            for g in np.flatnonzero(can_g):
                mem = sess.members[g]
                if len(mem) == 0 or sess.has_r[mem].all():
                    can_g[g] = False
        if not can_r.any() and not can_g.any():
            return
        st = belief.state(sess)
        best, act = -1.0, None
        if can_r.any():
            pnew, P = belief.lookahead(st, READ)
            if gain == "info":
                g_r = info_gain(st.p, P, pnew)
            else:
                voi, move = voi_scores(st.p, P, pnew, w)
                g_r = voi + eta * move if gain == "voi" else move
            score = np.where(can_r, g_r / np.power(sess.rcost, beta), -1.0)
            f = int(score.argmax())
            best, act = float(score[f]), (READ, f)
        if can_g.any():
            groups = np.flatnonzero(can_g)
            pnew, _ = belief.lookahead(st, SKIM)
            # probability that the group holds a relevant candidate
            pg = np.array([1.0 - np.prod(1.0 - st.p[sess.members[g]]) for g in groups])
            Pg = belief.group_predictive(pg)
            if gain == "info":
                g_g = np.array([float(Pg[i] @ (entropy(st.p[sess.members[g]])[:, None] - entropy(pnew[sess.members[g]])).sum(0))
                                for i, g in enumerate(groups)])
                g_g = np.maximum(g_g, 0.0)
            else:
                voi, move = voi_groups(st.p, Pg, pnew, sess.members, groups, w)
                g_g = voi + eta * move if gain == "voi" else move
            score = g_g / np.power(sess.gcost[groups], beta)
            i = int(score.argmax())
            if score[i] > best:
                best, act = float(score[i]), (SKIM, int(groups[i]))
        if act is None:
            return
        sess.trace.append(best)      # expected belief change per token of the inspection about to be bought
        if act[0] == READ:
            sess.read(act[1])
        else:
            sess.skim(act[1])


def oracle(sess, belief, gold=None, **_):
    """Reference for selection: read the gold candidates first, then prior order."""
    for f in np.flatnonzero(gold):
        _read(sess, int(f))
    rank_order(sess, belief, READ)


REGISTRY = {
    "rank_order": rank_order,
    "cascade": cascade,
    "posterior_greedy": posterior_greedy,
    "gar": gar,
    "cars": cars,
    "oracle": oracle,
}
