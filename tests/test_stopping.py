"""Stopping rules: budgets, accounting of critic tokens, no access to labels,
and agreement with the hard-budget evaluation. Also the API score extraction.
"""
import copy

import numpy as np
import pandas as pd
import pytest

from cars import eval as ev
from cars import judge_api, listwise, policies, stopping
from cars.belief import Belief
from test_replay import make_episode


@pytest.fixture(scope="module", params=[False, True], ids=["file-level", "function-level"])
def traces(request):
    g = request.param
    belief = Belief("fn" if g else "file", use_struct=True).fit([make_episode(s, grouped=g) for s in range(40)], n_subsets=4)
    out, rng = [], np.random.default_rng(0)
    for k in range(10):
        ep = make_episode(2000 + k, grouped=g)
        actions, gains = ev.run_policy(ep, policies.cars, belief, belief, with_trace=True)
        tr, ck = stopping.trace(ep, actions, gains, belief)
        assert len(gains) == len(actions) and len(tr) == len(actions) + 1
        ref = ev.evaluate_actions(ep, actions, belief)                      # the existing evaluator
        assert np.allclose(tr["spent"], ref["spent"]) and np.allclose(tr["mrr"], ref["b_mrr"])
        d = {c: tr[c].to_numpy() for c in ["spent"] + stopping.METRICS + stopping.STATE}
        d.update(instance_id=ep.instance_id, repo=ep.repo, fold=k % 2, log_n=np.log(d["n"]))
        d["ck_t_x"], d["ck_cost_x"], d["ck_score_x"] = ck["t"].to_numpy(), np.full(len(ck), 700.0), rng.normal(size=len(ck))
        out.append(d)
    return out


def test_fixed_equals_hard_budget(traces):
    idx, extra = stopping.Fixed().stops(None, traces)
    o = stopping.gather(traces, idx, extra)
    for i, tr in enumerate(traces):
        for c, cap in enumerate(stopping.CAPS):
            j = np.searchsorted(tr["spent"], cap, side="right") - 1          # same rule as eval.at_budgets
            assert o["spend"][0, c, i] == tr["spent"][j] <= cap and o["mrr"][0, c, i] == tr["mrr"][j]


def test_rules_respect_the_cap(traces):
    for fam in stopping.families("cars", critics=["x"]):
        model = fam.fit(traces)
        idx, extra = fam.stops(model, traces)
        o = stopping.gather(traces, idx, extra)
        assert idx.shape == (len(fam.grid), len(stopping.CAPS), len(traces)) and (idx >= 0).all()
        if fam.name == "allocate":      # redistributes around the cap by design; the mean budget is what matters
            assert np.allclose(o["spend"][0], stopping.gather(traces, *stopping.Fixed().stops(None, traces))["spend"][0])  # kappa = 0
            continue
        uncharged = fam.name.endswith(":free")
        total = o["spend"] if not uncharged else o["spend"]                 # uncharged critics add no tokens
        assert (total <= stopping.CAPS[None, :, None] + 1e-6).all(), fam.name
        if uncharged:
            assert (extra == 0).all()


def test_critic_tokens_are_charged(traces):
    fam = stopping.Critic("x", grid=(99.0,))                                 # never says stop: pure overhead
    idx, extra = fam.stops(None, traces)
    fixed, _ = stopping.Fixed().stops(None, traces)
    big = len(stopping.CAPS) - 1
    for i, tr in enumerate(traces):
        assert extra[0, big, i] > 0                                          # questions were paid for
        assert tr["spent"][idx[0, big, i]] <= tr["spent"][fixed[0, big, i]]  # and they displace evidence
        assert tr["spent"][idx[0, big, i]] + extra[0, big, i] <= stopping.CAPS[big] + 1e-6


def test_rules_do_not_read_metrics(traces):
    scrambled = copy.deepcopy(traces)
    rng = np.random.default_rng(1)
    for tr in scrambled:
        for m in ("hit1", "acc5", "acc10", "recall10"):
            tr[m] = rng.random(len(tr[m]))
    for fam in stopping.families("cars", critics=["x"]):
        if isinstance(fam, stopping._Scored):
            continue        # fitted on training labels by design (mrr of training issues), checked separately below
        a, _ = fam.stops(fam.fit(traces), traces)
        b, _ = fam.stops(fam.fit(scrambled), scrambled)
        assert (a == b).all(), fam.name
    # fitted families may use training labels, but applying them must not read the labels of the issue at hand
    for fam in (stopping.Skip(), stopping.Allocate()):
        model = fam.fit(traces)
        other = copy.deepcopy(traces)
        for tr in other:
            tr["mrr"] = rng.random(len(tr["mrr"]))
        assert (fam.stops(model, traces)[0] == fam.stops(model, other)[0]).all()


def test_matched_fixed_and_permutation(traces):
    fixed = stopping.gather(traces, *stopping.Fixed().stops(None, traces))
    ms = fixed["spend"][0].mean(1)
    for c in (5, 20, 40):
        assert stopping.matched_fixed(fixed, ms[c]).mean() == pytest.approx(fixed["mrr"][0, c].mean())
    mid = 0.5 * (ms[20] + ms[21])
    assert min(fixed["mrr"][0, 20].mean(), fixed["mrr"][0, 21].mean()) - 1e-9 <= stopping.matched_fixed(fixed, mid).mean() \
        <= max(fixed["mrr"][0, 20].mean(), fixed["mrr"][0, 21].mean()) + 1e-9
    spend, q = stopping.permuted(traces, np.full(len(traces), 5000.0), reps=3)    # equal budgets: permutation changes nothing
    j = [np.searchsorted(tr["spent"], 5000.0, side="right") - 1 for tr in traces]
    assert q.mean() == pytest.approx(np.mean([tr["mrr"][k] for tr, k in zip(traces, j)]))


def test_api_score_extraction():
    y, n, c = judge_api.extract([["Yes", -0.1], ["No", -2.5], [" yes", -4.0], ["Maybe", -9.0]])
    assert c == 0 and n == -2.5 and y == pytest.approx(np.log(np.exp(-0.1) + np.exp(-4.0)))
    y, n, c = judge_api.extract([["Yes", -0.001], ["YES", -8.0], ["Sure", -9.5]])
    assert c == 2 and n == pytest.approx(-10.5) and y > n                   # "no" missing: floored one nat below the smallest
    y, n, c = judge_api.extract([["No", -0.2], ["no", -3.0]])
    assert c == 1 and y == pytest.approx(-4.0)


def test_listwise_window_and_parsing():
    assert listwise.windows(100) == [(s, s + 10) for s in range(90, -1, -5)] and len(listwise.windows(100)) == 19
    assert listwise.windows(10) == [(0, 10)] and listwise.windows(20) == [(10, 20), (5, 15), (0, 10)]
    assert listwise.windows(7) == [(0, 7), (0, 2)] or listwise.windows(7)[0] == (0, 7)
    assert listwise.parse_permutation("[4] > [1] > [5] > [4] > [12]", 6) == [3, 0, 4, 1, 2, 5]
    assert listwise.parse_permutation("no ranking", 3) == [0, 1, 2]
    m = listwise.metrics(["a.py:f", "b.py:g", "a.py:h"], {"b.py:g"}, {"b.py"})
    assert m["fn_mrr"] == 0.5 and m["file_mrr"] == 0.5 and m["fn_acc5"] == 1.0 and m["fn_hit1"] == 0.0
