"""Protocol guarantees: exact token accounting, hard budgets, and no access to
gold labels or unpaid judge scores. Run with:  python3 -m pytest -q tests
"""
import copy

import numpy as np
import pytest

from cars import eval as ev
from cars import policies
from cars.belief import Belief, top_k_utility, utility_weights, voi_groups, voi_scores
from cars.env import READ, SKIM, Episode, Session


def make_episode(seed, n=60, grouped=False):
    """Synthetic issue. grouped=False: every candidate is its own group (file
    level). grouped=True: candidates share group outlines (function level)."""
    rng = np.random.default_rng(seed)
    gold = np.zeros(n, dtype=bool)
    gold[rng.choice(n, size=rng.integers(1, 3), replace=False)] = True
    F = 14 if grouped else 12
    X = rng.normal(size=(n, F)).astype(np.float32)
    X[:, 0] += 1.5 * gold
    X[:, 2] += 1.0 * gold
    if grouped:
        G = n // 4
        grp = rng.integers(0, G, n)
        grp[rng.random(n) < 0.1] = -1
        has_gold = np.array([gold[grp == g].any() for g in range(G)])
        gobs = rng.normal(size=G) + 1.5 * has_gold
        gcost = rng.integers(300, 900, G).astype(float)
    else:
        grp = np.arange(n)
        gobs = rng.normal(size=n) + 1.5 * gold
        gcost = rng.integers(300, 900, n).astype(float)
    robs = rng.normal(size=n) + 3.0 * gold
    rcost = rng.integers(600, 1700, n).astype(float)
    A = rng.random((n, n)) < 0.05
    A = A | A.T
    np.fill_diagonal(A, False)
    D = rng.integers(0, 6, n)
    A2 = D[:, None] == D[None, :]
    np.fill_diagonal(A2, False)
    return Episode(instance_id=f"syn{seed}", repo=f"r{seed % 7}", category="Bug Report",
                   level="fn" if grouped else "file", names=[f"c{i}" for i in range(n)], X=X,
                   rcost=rcost, robs=robs, grp=grp, gcost=gcost, gobs=gobs, A1=A, A2=A2,
                   gold=gold, n_gold=int(gold.sum()), bm25_order=np.argsort(-X[:, 0]), dense_order=np.argsort(-X[:, 2]))


@pytest.fixture(scope="module", params=[False, True], ids=["file-level", "function-level"])
def setup(request):
    g = request.param
    train = [make_episode(s, grouped=g) for s in range(40)]
    belief = Belief("fn" if g else "file", use_struct=True).fit(train, n_subsets=4)
    return belief, [make_episode(1000 + s, grouped=g) for s in range(6)]


NAMES = ["rank_order", "cascade", "posterior_greedy", "gar", "cars"]


@pytest.mark.parametrize("name", NAMES)
def test_budget_and_accounting(setup, name):
    belief, eps = setup
    for ep in eps:
        for budget in (1500, 7000, 30000):
            sess = Session(ep, budget)
            policies.REGISTRY[name](sess, belief)
            assert sess.spent <= budget
            assert sess.spent == pytest.approx(sum(c for _, _, c in sess.actions))
            assert len({(v, i) for v, i, _ in sess.actions}) == len(sess.actions)  # nothing paid twice
            for v, i, c in sess.actions:
                assert c == (ep.rcost[i] if v == READ else ep.gcost[i])


@pytest.mark.parametrize("name", NAMES)
def test_no_gold_access(setup, name):
    belief, eps = setup
    for ep in eps:
        a = ev.run_policy(ep, policies.REGISTRY[name], belief, belief, max_budget=20000)
        other = copy.deepcopy(ep)
        other.gold = ~ep.gold
        other.n_gold = int(other.gold.sum())
        assert a == ev.run_policy(other, policies.REGISTRY[name], belief, belief, max_budget=20000)


@pytest.mark.parametrize("name", NAMES)
def test_unpaid_scores_are_invisible(setup, name):
    belief, eps = setup
    for ep in eps:
        a = ev.run_policy(ep, policies.REGISTRY[name], belief, belief, max_budget=12000)
        other = copy.deepcopy(ep)
        paid_r = np.zeros(ep.n, dtype=bool)
        paid_g = np.zeros(ep.G, dtype=bool)
        for v, i, _ in a:
            (paid_r if v == READ else paid_g)[i] = True
        other.robs = np.where(paid_r, ep.robs, 99.0)   # scramble everything the policy never bought
        other.gobs = np.where(paid_g, ep.gobs, 99.0)
        assert a == ev.run_policy(other, policies.REGISTRY[name], belief, belief, max_budget=12000)


def test_session_has_no_gold(setup):
    _, eps = setup
    sess = Session(eps[0], 1000)
    assert not any("gold" in k for k in vars(sess))
    with pytest.raises(ValueError):
        sess.read(0)
        sess.read(0)


def test_voi_matches_brute_force():
    rng = np.random.default_rng(0)
    for K in (1, 3, 5):
        w = utility_weights("dcg", K)
        p = rng.random(30) * 0.6
        P = rng.dirichlet(np.ones(8), size=30)
        pnew = rng.random((30, 8))
        voi, eac = voi_scores(p, P, pnew, w)

        def U(vec):
            return float((np.sort(vec)[::-1][:K] * w).sum())

        for f in range(30):
            exp = 0.0
            for b in range(8):
                q = p.copy()
                q[f] = pnew[f, b]
                exp += P[f, b] * U(q)
            assert voi[f] == pytest.approx(max(exp - U(p), 0.0), abs=1e-9)
        assert (eac >= 0).all()
        assert top_k_utility(p[None, :], w)[0] == pytest.approx(U(p))
        # singleton groups must reproduce the single-candidate value
        gv, _ = voi_groups(p, P, pnew, [np.array([i]) for i in range(30)], np.arange(30), w)
        assert np.allclose(gv, voi, atol=1e-9)


def test_voi_zero_without_information():
    p = np.linspace(0.05, 0.5, 20)
    P = np.full((20, 8), 1 / 8)
    voi, eac = voi_scores(p, P, np.tile(p[:, None], (1, 8)), utility_weights("dcg", 5))
    assert np.allclose(voi, 0) and np.allclose(eac, 0)


def test_metrics_and_oracle(setup):
    belief, eps = setup
    ep = eps[0]
    m = ev.metrics_from_scores(ep.gold.astype(float), ep)
    assert m["hit1"] == 1 and m["acc5"] == 1 and m["mrr"] == 1
    traj = ev.evaluate_actions(ep, ev.run_policy(ep, policies.oracle, belief, belief, gold=ep.gold), belief)
    assert traj["spent"].is_monotonic_increasing
    assert len(ev.at_budgets(traj)) == len(ev.BUDGETS)
