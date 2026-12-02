"""Stopping study: every rule family against a fixed budget at matched mean spend.

  python3 scripts/12_stop_eval.py --stem fn_qwen7b_lexical --policy cars [--critics qwen7b_a,gpt_a]

Development (default): rule parameters for a fold are chosen on the traces of
the other folds, then applied to the held-out fold; results are pooled.
Test (--eval-stem fn_qwen7b_lexical_test, after the freeze): parameters are
chosen on all development traces and applied once.

For each rule family and each target mean budget the script reports
  spend, MRR          realized on held-out issues
  delta               MRR minus the fixed budget with the same mean spend
                      (a mix of two adjacent caps), repository-clustered 95% CI
  dispersion          what the same per-issue budgets earn when dealt to issues
                      at random, minus the matched fixed budget
  selection           delta - dispersion: the value of sending tokens to the
                      right issues
and, without any matching, the net utility MRR - lambda * tokens. It also prints
upper bounds (hindsight best prefix, perfect triage) and the AUROC of each stop
signal for "more reading will not raise the reciprocal rank".
Writes results/stopping_{stem}_{policy}.json.
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd

from cars import data, stopping
from cars import eval as ev
from cars.stopping import CAPS, LAMBDAS, TARGETS

RES = data.ROOT / "results"


def _boot(a, b, ids, clusters, n_boot=2000):
    d = ev.paired_bootstrap(pd.Series(a, index=ids), pd.Series(b, index=ids), clusters, n_boot=n_boot)
    return dict(diff=d[0], lo=d[1], hi=d[2])


def run(stem: str, policy: str, critics=(), eval_stem: str = "", reps: int = 200) -> dict:
    dev = stopping.load_traces(RES / f"trace_{stem}.parquet", policy)
    test = stopping.load_traces(RES / f"trace_{eval_stem}.parquet", policy) if eval_stem else None
    for name in critics:
        stopping.attach_critic(dev, pd.read_parquet(RES / f"critic_{stem}_{policy}_{name}.parquet"), name)
        if test is not None:
            stopping.attach_critic(test, pd.read_parquet(RES / f"critic_{eval_stem}_{policy}_{name}.parquet"), name)
    if test is not None:
        splits = [(dev, test)]
    else:
        folds = sorted({t["fold"] for t in dev})
        splits = [([t for t in dev if t["fold"] != k], [t for t in dev if t["fold"] == k]) for k in folds]
    ev_all = [t for _, e in splits for t in e]
    ids = pd.Index([t["instance_id"] for t in ev_all])
    clusters = pd.Series([t["repo"] for t in ev_all], index=ids)
    fams = stopping.families(policy, critics)

    # ---- choose on the training part, apply to the held-out part
    res, score_fix = {}, []
    for train, held in splits:
        for fam in fams:
            model = fam.fit(train)
            o_tr = stopping.gather(train, *fam.stops(model, train))
            o_ev = stopping.gather(held, *fam.stops(model, held))
            if fam.name == "skip":      # cross-fitted "reading will help" score, for the signal table
                score_fix.append(fam.score(model, held))
            for kind, vals in (("T", TARGETS), ("L", LAMBDAS)):
                for v in vals:
                    p, c = stopping.choose(o_tr, target=v) if kind == "T" else stopping.choose(o_tr, lam=v)
                    slot = res.setdefault((fam.name, kind, v), dict(spend=[], mrr=[], hit1=[], acc10=[], param=[]))
                    for k in ("spend", "mrr", "hit1", "acc10"):
                        slot[k].append(o_ev[k][p, c])
                    slot["param"].append([None if fam.grid[p] is None else float(fam.grid[p]), float(CAPS[c])])
    for slot in res.values():
        for k in ("spend", "mrr", "hit1", "acc10"):
            slot[k] = np.concatenate(slot[k])
    fixed = stopping.gather(ev_all, *stopping.Fixed().stops(None, ev_all))

    out = dict(stem=stem, eval_stem=eval_stem, policy=policy, issues=len(ev_all), targets=list(TARGETS), families={})
    for fam in fams:
        rows, dmean, ref_mean = {}, [], []
        for T in TARGETS:
            s = res[(fam.name, "T", T)]
            m = float(s["spend"].mean())
            ref = stopping.matched_fixed(fixed, m)
            row = dict(spend=m, mrr=float(s["mrr"].mean()), hit1=float(s["hit1"].mean()), acc10=float(s["acc10"].mean()),
                       fixed_mrr=float(ref.mean()), fixed_hit1=float(stopping.matched_fixed(fixed, m, "hit1").mean()),
                       delta=_boot(s["mrr"], ref, ids, clusters), stop_at_zero=float((s["spend"] == 0).mean()), param=s["param"])
            if fam.name != "fixed":
                pm, pq = stopping.permuted(ev_all, s["spend"], reps=reps)
                row["dispersion"] = float(pq.mean() - stopping.matched_fixed(fixed, pm).mean())
                row["selection"] = row["delta"]["diff"] - row["dispersion"]
            rows[str(T)] = row
            dmean.append(s["mrr"])
            ref_mean.append(ref)
        entry = dict(by_target=rows, mean_delta=_boot(np.mean(dmean, 0), np.mean(ref_mean, 0), ids, clusters))
        if fam.name != "fixed":
            entry["mean_dispersion"] = float(np.mean([rows[str(T)]["dispersion"] for T in TARGETS]))
            entry["mean_selection"] = float(np.mean([rows[str(T)]["selection"] for T in TARGETS]))
        entry["utility"] = {}
        for lam in LAMBDAS:
            s, f = res[(fam.name, "L", lam)], res[("fixed", "L", lam)]
            entry["utility"][f"{lam:g}"] = dict(
                spend=float(s["spend"].mean()), mrr=float(s["mrr"].mean()),
                delta_utility=_boot(s["mrr"] - lam * s["spend"], f["mrr"] - lam * f["spend"], ids, clusters))
        out["families"][fam.name] = entry

    # ---- upper bounds: best mean MRR among caps whose mean spend fits the target
    out["bounds"] = {}
    for name, b in stopping.bounds(ev_all).items():
        out["bounds"][name] = {}
        for T in TARGETS:
            ms, mq = b["spend"].mean(1), b["mrr"].mean(1)
            ok = np.flatnonzero(ms <= T)
            c = int(ok[np.argmax(mq[ok])])
            out["bounds"][name][str(T)] = dict(spend=float(ms[c]), mrr=float(mq[c]),
                                               delta=float(mq[c] - stopping.matched_fixed(fixed, ms[c]).mean()))

    # ---- how well does each signal say "more reading will not help"?
    fix = dict(zip(ids, -np.concatenate(score_fix))) if score_fix else {}
    signals = {"top belief": lambda tr, t: tr["p1"][t], "margin": lambda tr, t: tr["margin"][t],
               "judge verdict (read)": lambda tr, t: tr["max_read"][t] if tr["max_read"][t] > -90 else None,
               "fitted score at 0 tokens": lambda tr, t: fix.get(tr["instance_id"])}
    if policy == "cars":
        signals["controller gain"] = lambda tr, t: -tr["gain"][t]
    for name in critics:
        def sig(tr, t, name=name):
            j = np.flatnonzero(tr[f"ck_t_{name}"] == t)
            return float(tr[f"ck_score_{name}"][j[0]]) if len(j) else None
        signals[f"critic {name}"] = sig
    out["signal_auroc"] = {name: {str(c): stopping.signal_auroc(ev_all, fn, c) for c in (0, 2000, 8000)}
                           for name, fn in signals.items()}
    # share of issues whose reciprocal rank is the same at zero tokens and at the end
    out["unchanged_by_reading"] = float(np.mean([abs(t["mrr"][-1] - t["mrr"][0]) < 1e-9 for t in ev_all]))
    (RES / f"stopping_{eval_stem or stem}_{policy}.json").write_text(json.dumps(out, indent=1))
    return out


def show(out: dict):
    pc = lambda x: f"{x * 100:+.1f}"
    print(f"\n=== {out['eval_stem'] or out['stem']} / {out['policy']}: {out['issues']} issues; "
          f"reciprocal rank unchanged by reading for {out['unchanged_by_reading'] * 100:.0f}% of issues")
    head = "family".ljust(22) + "".join(f"T={int(T / 1000)}k tok/MRR/delta".rjust(26) for T in TARGETS) + "   mean delta [95% CI]   dispersion selection"
    print(head)
    for name, e in out["families"].items():
        line = name.ljust(22)
        for T in TARGETS:
            r = e["by_target"][str(T)]
            line += f"{r['spend']:8.0f} {r['mrr'] * 100:5.1f} {pc(r['delta']['diff']):>6}".rjust(26)
        m = e["mean_delta"]
        line += f"   {pc(m['diff']):>5} [{pc(m['lo'])}, {pc(m['hi'])}]"
        if "mean_dispersion" in e:
            line += f"   {pc(e['mean_dispersion']):>6}   {pc(e['mean_selection']):>6}"
        print(line)
    for name, b in out["bounds"].items():
        print(f"bound: {name}".ljust(22) + "".join(
            f"{b[str(T)]['spend']:8.0f} {b[str(T)]['mrr'] * 100:5.1f} {pc(b[str(T)]['delta']):>6}".rjust(26) for T in TARGETS))
    print("net utility vs the fixed budget chosen the same way (MRR - lambda * tokens, in MRR points):")
    for name, e in out["families"].items():
        if name != "fixed":
            print("  " + name.ljust(26) + "  ".join(
                f"lambda={k}: {pc(u['delta_utility']['diff'])} [{pc(u['delta_utility']['lo'])}, {pc(u['delta_utility']['hi'])}]"
                for k, u in e["utility"].items()))
    print("AUROC for 'more reading will not help' at 0 / 2k / 8k tokens:")
    for name, a in out["signal_auroc"].items():
        print("  " + name.ljust(26) + "  ".join("  n/a" if np.isnan(v) else f"{v:.3f}" for v in a.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="fn_qwen7b_lexical")
    ap.add_argument("--policy", default="cars")
    ap.add_argument("--critics", default="")
    ap.add_argument("--eval-stem", default="")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()
    if args.eval_stem:
        data.require_freeze("test")
    show(run(args.stem, args.policy, [c for c in args.critics.split(",") if c], args.eval_stem, args.reps))


if __name__ == "__main__":
    main()
