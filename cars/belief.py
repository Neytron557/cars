"""Belief model: a calibrated relevance probability for every candidate, given
the free prior and whatever judge evidence has been paid for so far.

  logit p(f) = c0 + c1 * own(f) + structural terms
  own(f)     = b0 + a * prior_logit(f)
               + absolute evidence: beta_v * LLR_v(score), a binned
                 log-likelihood ratio of the judge score under gold vs. non-gold
               + relative evidence: how the score compares with the other
                 scores bought for the same issue (difference from their mean,
                 gap to the best, rank). The judge is lenient on some issues
                 and strict on others, so the relative part matters a lot.

Evidence types: READ of the candidate, or the outline (SKIM) of its group. An
outline's evidence is shared out among the group's candidates. Structural terms
let evidence about one candidate move its neighbours and competitors.
Everything is fitted on training folds only, on randomly drawn inspection
states, so the fit does not depend on any one policy.
"""
from dataclasses import dataclass

import numpy as np

from .env import FEATURE_SETS, FEATURES, READ, SKIM

GOLD_QUANTILES = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)
REL_K = 2.0   # pseudo-count that shrinks an issue's mean score towards the global mean
OWN_NAMES = ["prior logit", "outline-only flag", "outline-only LLR", "read flag", "read LLR", "outline LLR given a read",
             "outline: score minus issue mean", "outline: gap to best", "outline: log rank",
             "read: score minus issue mean", "read: gap to best", "read: log rank"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _pav(y, w):
    """Weighted isotonic (non-decreasing) regression."""
    blocks = [[float(v), float(wt), 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-12:
            a, b = blocks[i], blocks[i + 1]
            wt = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wt, wt, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, k in blocks:
        out.extend([v] * k)
    return np.array(out)


def utility_weights(kind: str, K: int = 5) -> np.ndarray:
    j = np.arange(K)
    if kind == "flat":
        return np.ones(K)
    if kind == "rr":
        return 1.0 / (j + 1)
    return 1.0 / np.log2(j + 2)  # dcg


def group_q(l0: np.ndarray, grp: np.ndarray, members: list) -> np.ndarray:
    """For each candidate, the prior probability that *another* candidate of
    its group is relevant. An outline judged relevant is partly explained by
    those others, so its evidence for this candidate is diluted accordingly."""
    p0 = np.clip(sigmoid(l0), 1e-6, 1 - 1e-6)
    q = np.zeros(len(l0))
    for mem in members:
        if len(mem) > 1:
            log1m = np.log1p(-p0[mem])
            q[mem] = 1.0 - np.exp(log1m.sum() - log1m)
    return np.clip(q, 0.0, 1 - 1e-6)


def dilute(llr, q):
    """Candidate-level log-likelihood ratio of a group outline:
    log[ L / (q L + 1 - q) ] with L = exp(group LLR). q = 0 gives the plain LLR."""
    L = np.exp(np.clip(llr, -20, 20))
    return np.log(L / (q * L + 1.0 - q))


def relative(scores: np.ndarray, mu0: float):
    """Relative evidence for a set of scores bought for one issue:
    (score - shrunk mean, gap to the best, log rank)."""
    n = len(scores)
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    mu = (scores.sum() + REL_K * mu0) / (n + REL_K)
    rank = np.empty(n)
    rank[np.argsort(-scores, kind="stable")] = np.arange(n)
    return scores - mu, scores.max() - scores, np.log1p(rank)


def relative_if(scores: np.ndarray, mu0: float, new: np.ndarray):
    """The same three quantities for a hypothetical new score `new` [B] joining `scores`."""
    n = len(scores)
    mu = (scores.sum() + new + REL_K * mu0) / (n + 1 + REL_K)
    gap = np.maximum((scores.max() if n else -np.inf) - new, 0.0) if n else np.zeros_like(new)
    rank = np.log1p((scores[None, :] > new[:, None]).sum(1)) if n else np.zeros_like(new)
    return new - mu, gap, rank


@dataclass
class State:
    l0: np.ndarray
    q: np.ndarray          # [n] dilution of group evidence (0 for singleton groups)
    has: np.ndarray        # [n, 2] evidence available per candidate (SKIM = its group's outline)
    F: np.ndarray          # [n, 12] own-evidence features
    own: np.ndarray        # own-evidence logit
    struct: np.ndarray     # structural contribution to the logit
    logit: np.ndarray
    p: np.ndarray
    r_obs: np.ndarray      # read scores bought so far
    g_obs: np.ndarray      # outline scores bought so far


class Belief:
    def __init__(self, level: str = "file", feature_set: str = "full", use_struct: bool = True, seed: int = 0,
                 use_relative: bool = True):
        self.level, self.feature_set = level, feature_set
        self.cols = FEATURE_SETS[level][feature_set]
        self.use_struct = use_struct
        self.use_relative = use_relative
        self.seed = seed

    # ----------------------------------------------------------------- prior
    def l0(self, X: np.ndarray) -> np.ndarray:
        return ((X[:, self.cols] - self.mu) / self.sd) @ self.pw + self.pb

    def llr_of(self, scores: np.ndarray, v: int) -> np.ndarray:
        return self.llr[v][np.searchsorted(self.edges[v], scores, side="right")]

    # --------------------------------------------------------------- compute
    def own_features(self, l0, q, has_r, r_score, has_g, g_score, grp):
        n = len(l0)
        m = grp >= 0
        has_s = np.zeros(n, dtype=bool)
        has_s[m] = has_g[grp[m]]
        Ls, rel_s, gap_s, rank_s = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        g_idx = np.flatnonzero(has_g)
        if len(g_idx):
            a, b, c = relative(g_score[g_idx], self.mu0[SKIM])
            gl = np.zeros(len(has_g))
            ga, gb, gc = np.zeros(len(has_g)), np.zeros(len(has_g)), np.zeros(len(has_g))
            gl[g_idx] = self.llr_of(g_score[g_idx], SKIM)
            ga[g_idx], gb[g_idx], gc[g_idx] = a, b, c
            k = np.flatnonzero(has_s)
            Ls[k] = dilute(gl[grp[k]], q[k])
            rel_s[k], gap_s[k], rank_s[k] = ga[grp[k]], gb[grp[k]], gc[grp[k]]
        Lr, rel_r, gap_r, rank_r = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        r_idx = np.flatnonzero(has_r)
        if len(r_idx):
            Lr[r_idx] = self.llr_of(r_score[r_idx], READ)
            rel_r[r_idx], gap_r[r_idx], rank_r[r_idx] = relative(r_score[r_idx], self.mu0[READ])
        if not self.use_relative:
            rel_s = gap_s = rank_s = rel_r = gap_r = rank_r = np.zeros(n)
        s_only, both = has_s & ~has_r, has_s & has_r
        F = np.stack([l0, s_only, s_only * Ls, has_r, has_r * Lr, both * Ls,
                      rel_s, gap_s, rank_s, rel_r, gap_r, rank_r], axis=1).astype(np.float64)
        return F, np.stack([has_s, has_r], axis=1)

    @staticmethod
    def _struct_features(p_own, read, A1, A2):
        """Evidence from candidates that have been *read*: the strongest belief
        among structural neighbours, how many neighbours were read
        (redundancy), and the strongest belief anywhere else (explaining away:
        most issues have one or two targets)."""
        val = np.where(read, p_own, 0.0)
        if len(val) > 1:
            top2 = -np.partition(-val, 1)[:2]
            other = np.where(val >= top2[0], top2[1], top2[0])
        else:
            other = np.zeros_like(val)
        return np.stack(
            [
                np.where(A1, val[None, :], 0.0).max(1),
                np.where(A2, val[None, :], 0.0).max(1),
                np.log1p((A1 & read[None, :]).sum(1)),
                np.log1p((A2 & read[None, :]).sum(1)),
                other,
            ],
            axis=1,
        )

    def compute(self, l0, q, has_r, r_score, has_g, g_score, grp, A1, A2) -> State:
        F, has = self.own_features(l0, q, has_r, r_score, has_g, g_score, grp)
        own = self.ob + F @ self.ow
        if self.use_struct and len(l0) > 1:
            struct = self._struct_features(sigmoid(own), has_r, A1, A2) @ self.sw[1:]
        else:
            struct = np.zeros_like(own)
        logit = self.sb + self.sw[0] * own + struct
        return State(l0=l0, q=q, has=has, F=F, own=own, struct=struct, logit=logit, p=sigmoid(logit),
                     r_obs=r_score[has_r], g_obs=g_score[has_g])

    def state(self, sess) -> State:
        """Posterior for a live session (uses only scores the policy paid for)."""
        cache = sess.__dict__.setdefault("_l0_cache", {})
        if id(self) not in cache:
            l0 = self.l0(sess.X)
            cache[id(self)] = (l0, group_q(l0, sess.grp, sess.members))
        l0, q = cache[id(self)]
        return self.compute(l0, q, sess.has_r, sess.r_score, sess.has_g, sess.g_score, sess.grp, sess.A1, sess.A2)

    def lookahead(self, st: State, v: int):
        """If evidence v arrived for each candidate: its posterior under every
        outcome bin, pnew [n, B], and the probability of each bin, P [n, B].

        Each bin is represented by its median score, so both the absolute and
        the relative evidence of the hypothetical outcome are accounted for.
        The same effective likelihood ratio defines the predictive distribution,
        so imagined posteriors roughly average back to the current belief.
        Effects on other candidates are left out of the lookahead.
        """
        ow, F = self.ow, st.F
        has_s, has_r = st.has[:, SKIM], st.has[:, READ]
        med, llr = self.med[v], self.llr[v]
        if v == READ:
            rel, gap, rank = relative_if(st.r_obs, self.mu0[READ], med) if self.use_relative else (0 * med, 0 * med, 0 * med)
            new_terms = ow[3] + ow[4] * llr + ow[9] * rel + ow[10] * gap + ow[11] * rank       # [B]
            # a read turns "outline only" evidence into "outline given a read"
            keep = self.ob + ow[0] * st.l0 + has_s * (ow[5] * (F[:, 2] + F[:, 5]) + F[:, 6:9] @ ow[6:9])
            own_new = keep[:, None] + new_terms[None, :]
        else:
            rel, gap, rank = relative_if(st.g_obs, self.mu0[SKIM], med) if self.use_relative else (0 * med, 0 * med, 0 * med)
            Ls = dilute(llr[None, :], st.q[:, None])                                            # [n, B]
            rel_terms = (ow[6] * rel + ow[7] * gap + ow[8] * rank)[None, :]
            read_part = self.ob + ow[0] * st.l0 + ow[3] + F[:, 4] * ow[4] + F[:, 9:12] @ ow[9:12]
            unread_part = self.ob + ow[0] * st.l0 + ow[1]
            own_new = np.where(has_r[:, None], read_part[:, None] + ow[5] * Ls, unread_part[:, None] + ow[2] * Ls) + rel_terms
        delta = self.sw[0] * (own_new - st.own[:, None])
        lr = np.exp(np.clip(delta, -20, 20))
        f1 = self.f0[v][None, :] * lr
        f1 = f1 / f1.sum(1, keepdims=True)
        P = st.p[:, None] * f1 + (1 - st.p[:, None]) * self.f0[v][None, :]
        return sigmoid(st.logit[:, None] + delta), P

    def group_predictive(self, pg: np.ndarray) -> np.ndarray:
        """P(outline bin) for groups that hold a relevant candidate with probability pg."""
        lr = np.exp(np.clip(self.sw[0] * (self.ow[1] + self.ow[2] * self.llr[SKIM]), -20, 20))
        f1 = self.f0[SKIM] * lr
        f1 = f1 / f1.sum()
        return pg[:, None] * f1[None, :] + (1 - pg[:, None]) * self.f0[SKIM][None, :]

    # ------------------------------------------------------------------- fit
    def fit(self, episodes, n_subsets: int = 12):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(self.seed)
        X = np.concatenate([ep.X[:, self.cols] for ep in episodes])
        y = np.concatenate([ep.gold for ep in episodes])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=3000).fit((X - self.mu) / self.sd, y)
        self.pw, self.pb = lr.coef_[0].astype(np.float64), float(lr.intercept_[0])

        # binned likelihood ratios per evidence type; edges at quantiles of gold scores.
        # outlines are scored per group (does the group hold a gold candidate?), reads per candidate
        g_obs = np.concatenate([ep.gobs for ep in episodes])
        g_lab = np.concatenate([[bool(ep.gold[m].any()) if len(m) else False for m in ep.members] for ep in episodes])
        obs = {SKIM: (g_obs, g_lab), READ: (np.concatenate([ep.robs for ep in episodes]), y)}
        self.edges, self.f1, self.f0, self.llr, self.med, self.mu0 = {}, {}, {}, {}, {}, {}
        for v in (SKIM, READ):
            s, lab = obs[v]
            ok = np.isfinite(s)
            self.mu0[v] = float(s[ok].mean()) if ok.any() else 0.0
            if ok.sum() < 50 or lab[ok].sum() < 20:
                self.edges[v] = np.array([])
                self.f1[v] = self.f0[v] = np.ones(1)
                self.llr[v] = np.zeros(1)
                self.med[v] = np.array([self.mu0[v]])
                continue
            edges = np.unique(np.quantile(s[ok & lab], GOLD_QUANTILES))
            b = np.searchsorted(edges, s[ok], side="right")
            nb = len(edges) + 1
            c1 = np.bincount(b[lab[ok]], minlength=nb) + 0.5
            c0 = np.bincount(b[~lab[ok]], minlength=nb) + 0.5
            f0 = c0 / c0.sum()
            llr = _pav(np.log((c1 / c1.sum()) / f0), c1 + c0)
            f1 = f0 * np.exp(llr)
            self.edges[v], self.f0[v], self.f1[v], self.llr[v] = edges, f0, f1 / f1.sum(), llr
            self.med[v] = np.array([np.median(s[ok][b == k]) if (b == k).any() else self.mu0[v] for k in range(nb)])

        # random inspection states -> own-evidence weights, then structural weights
        states = []
        for ep in episodes:
            l0 = self.l0(ep.X)
            q = group_q(l0, ep.grp, ep.members)
            can_r, can_g = np.isfinite(ep.robs), np.isfinite(ep.gobs)
            r_score, g_score = np.nan_to_num(ep.robs), np.nan_to_num(ep.gobs)
            w = 1.0 / (np.argsort(np.argsort(-l0)) + 5.0)
            w /= w.sum()
            for _ in range(n_subsets):
                has_r, has_g = np.zeros(ep.n, dtype=bool), np.zeros(ep.G, dtype=bool)
                m = int(rng.integers(0, min(ep.n, 60) + 1))
                if m:
                    picks = rng.choice(ep.n, size=m, replace=False, p=w)
                    mode = rng.random(m)
                    has_r[picks[mode >= 0.35]] = True
                    g = ep.grp[picks[mode < 0.55]]
                    has_g[g[g >= 0]] = True       # an outline covers the whole group
                    has_r &= can_r
                    has_g &= can_g
                F, _ = self.own_features(l0, q, has_r, r_score, has_g, g_score, ep.grp)
                states.append((ep, has_r, F))
        Y = np.concatenate([ep.gold for ep, _, _ in states])
        lr = LogisticRegression(C=100.0, max_iter=5000).fit(np.concatenate([F for _, _, F in states]), Y)
        self.ow, self.ob = lr.coef_[0].astype(np.float64), float(lr.intercept_[0])
        self.sw, self.sb = np.array([1.0, 0, 0, 0, 0, 0]), 0.0
        if self.use_struct:
            G = []
            for ep, has_r, F in states:
                own = self.ob + F @ self.ow
                G.append(np.column_stack([own, self._struct_features(sigmoid(own), has_r, ep.A1, ep.A2)]))
            lr = LogisticRegression(C=100.0, max_iter=5000).fit(np.concatenate(G), Y)
            self.sw, self.sb = lr.coef_[0].astype(np.float64), float(lr.intercept_[0])
        return self

    def summary(self) -> dict:
        names = FEATURES[self.level]
        rel = ("import neighbour", "directory sibling") if self.level == "file" else ("same-file function", "same-class method")
        return dict(
            prior={names[c]: round(float(w), 3) for c, w in zip(self.cols, self.pw)},
            own=dict(zip(OWN_NAMES, np.round(self.ow, 3).tolist())),
            struct=dict(zip(["own", f"max belief of a read {rel[0]}", f"max belief of a read {rel[1]}",
                             f"log count of read {rel[0]}s", f"log count of read {rel[1]}s",
                             "max belief of any other read candidate"], np.round(self.sw, 3).tolist())),
            llr_outline=np.round(self.llr[SKIM], 2).tolist(),
            llr_read=np.round(self.llr[READ], 2).tolist(),
        )


def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def info_gain(p: np.ndarray, P: np.ndarray, pnew: np.ndarray) -> np.ndarray:
    """Expected information gain (bits) about each candidate's relevance:
    H(p) - E_o[H(p | o)]  (Lindley, 1956)."""
    return np.maximum(entropy(p) - (P * entropy(pnew)).sum(1), 0.0)


def top_k_utility(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """U for each row of P: sum_j w_j * (j-th largest entry)."""
    K = min(len(w), P.shape[1])
    top = -np.partition(-P, K - 1, axis=1)[:, :K]
    top = -np.sort(-top, axis=1)
    return top @ w[:K]


def voi_scores(p: np.ndarray, P: np.ndarray, pnew: np.ndarray, w: np.ndarray):
    """Myopic value of information of single-candidate evidence, closed form.

    U(beliefs) = sum_j w_j * (j-th largest belief). For every candidate, the
    expected increase in U if its belief moved to pnew[:, b] with probability
    P[:, b]. Also returns the expected absolute belief change (a smooth
    tie-breaker for plateaus where no single observation can change the top K).
    """
    n = len(p)
    K = min(len(w), n - 1)
    eac = (P * np.abs(pnew - p[:, None])).sum(1)
    if K < 1:
        return np.zeros(n), eac
    w = np.asarray(w[:K], dtype=np.float64)
    top = np.argsort(-p, kind="stable")[: K + 1]
    tv = p[top]
    others = np.tile(tv[:K], (n, 1))
    for r, f in enumerate(top):  # a candidate inside the top K+1 competes against the rest
        others[f] = np.delete(tv, r)
    wext = np.append(w, 0.0)
    cumA = np.concatenate([np.zeros((n, 1)), np.cumsum(others * w, axis=1)], axis=1)
    cumB = np.zeros((n, K + 1))
    if K > 1:
        shifted = others[:, :-1] * w[1:]
        cumB[:, : K - 1] = np.cumsum(shifted[:, ::-1], axis=1)[:, ::-1]
    rows = np.arange(n)[:, None]

    def U(x):
        pos = (others[:, None, :] > x[:, :, None]).sum(-1)
        return cumA[rows, pos] + wext[pos] * x + cumB[rows, pos]

    voi = (P * U(pnew)).sum(1) - U(p[:, None])[:, 0]
    return np.maximum(voi, 0.0), eac


def voi_groups(p: np.ndarray, Pg: np.ndarray, pnew: np.ndarray, members: list, groups: np.ndarray, w: np.ndarray):
    """Value of information of group outlines: one observation moves every
    member of the group. Returns (voi, eac) for the listed groups."""
    B = pnew.shape[1]
    base = top_k_utility(p[None, :], w)[0]
    voi, eac = np.zeros(len(groups)), np.zeros(len(groups))
    for i, g in enumerate(groups):
        mem = members[g]
        if len(mem) == 0:
            continue
        Q = np.tile(p, (B, 1))
        Q[:, mem] = pnew[mem].T
        voi[i] = max(float(Pg[i] @ top_k_utility(Q, w)) - base, 0.0)
        eac[i] = float(Pg[i] @ np.abs(pnew[mem] - p[mem, None]).sum(0))
    return voi, eac
