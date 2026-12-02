"""One real issue, step by step: what CARS buys and what reading in rank order buys.

  python3 scripts/23_example_trace.py --list              # development issues with a clear contrast, to choose from
  python3 scripts/23_example_trace.py --issue <id>        # figures/final_example.png, results/example_trace.json

Development pool only (function level, weak prior, Qwen2.5-Coder-7B judge). The
belief is the cross-fitted one of the issue's fold, as in the replays. The
example is an illustration chosen by hand from the list; the claims of the
slides rest on the aggregate results, not on it.
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cars import data, env, plots, policies
from cars import eval as ev
from cars.belief import Belief
from cars.env import READ
from cars.plots import AXIS, GRID, INK, INK2, MUTED, save

RES, FIG = data.ROOT / "results", data.ROOT / "figures"
LEVEL, TAG, FEATS = "fn", "qwen7b", "lexical"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def titles() -> dict:
    inst = pd.read_parquet(data.ROOT / "data" / "instances.parquet", columns=["instance_id", "problem_statement"])
    return {r.instance_id: " ".join(str(r.problem_statement).strip().splitlines()[0].split())[:110] for r in inst.itertuples()}


def candidates(n=25):
    """Issues where CARS puts a gold function first within 3k tokens while rank-order reads are still far away."""
    t = pd.read_parquet(RES / f"trace_{LEVEL}_{TAG}_{FEATS}.parquet", columns=["instance_id", "policy", "t", "spent", "mrr"])
    rows = []
    for iid, g in t.groupby("instance_id"):
        c, r = g[g.policy == "cars"].sort_values("t"), g[g.policy == "rank_read"].sort_values("t")
        start = c["mrr"].iloc[0]
        hit = c[c["mrr"] >= 1.0 - 1e-9]
        if not len(hit) or not (0 < start <= 0.2):
            continue
        tok = float(hit["spent"].iloc[0])
        at = r[r["spent"] <= tok]["mrr"].iloc[-1]
        r_hit = r[r["mrr"] >= 1.0 - 1e-9]
        rows.append(dict(instance_id=iid, start_rank=round(1 / start), cars_tokens=tok, cars_steps=int(hit["t"].iloc[0]),
                         reads_rank_then=round(1 / at) if at > 0 else None,
                         reads_tokens=float(r_hit["spent"].iloc[0]) if len(r_hit) else None))
    df = pd.DataFrame(rows)
    df = df[(df.cars_tokens <= 3000) & (df.cars_steps <= 5) & (df.reads_rank_then >= 5)].sort_values("cars_tokens")
    tt = titles()
    for r in df.head(n).itertuples():
        print(f"{r.instance_id:42s} start rank {r.start_rank:3d}  CARS: rank 1 after {r.cars_steps} steps / {r.cars_tokens:5.0f} tok   "
              f"reads only then at rank {r.reads_rank_then:3d}, rank 1 after {r.reads_tokens}  | {tt.get(r.instance_id, '')[:70]}")
    print(f"{len(df)} issues match; {t['instance_id'].nunique()} in the pool")


def trace(iid: str) -> dict:
    eps, _ = env.load_packed("dev", LEVEL, TAG)
    inst = pd.read_parquet(data.ROOT / "data" / "instances.parquet", columns=["instance_id", "fold"]).set_index("instance_id")["fold"]
    ep = next(e for e in eps if e.instance_id == iid)
    k = int(inst[iid])
    bel = Belief(LEVEL, FEATS, use_struct=True, seed=k).fit([e for e in eps if int(inst[e.instance_id]) != k])
    out = dict(instance_id=iid, title=titles()[iid], pool=ep.n, gold=[n for n, g in zip(ep.names, ep.gold) if g])
    for name, fn, params in (("cars", policies.cars, {}), ("rank_read", policies.rank_order, dict(view=READ))):
        actions = ev.run_policy(ep, fn, bel, bel, max_budget=16000, **params)
        tr = ev.evaluate_actions(ep, actions, bel)
        steps = [dict(step=0, what="first stage only", tokens=0, rank=int(round(1 / tr["b_mrr"].iloc[0])) if tr["b_mrr"].iloc[0] > 0 else None)]
        for j, (view, i, *_) in enumerate(actions, 1):
            if view == READ:
                path, qual = ep.names[i].split(":", 1)
                what, score, covered = f"read {qual}", float(ep.robs[i]), 1
            else:
                path = ep.names[ep.members[i][0]].split(":", 1)[0]
                what, score, covered = f"outline of {path}", float(ep.gobs[i]), int(len(ep.members[i]))
            rr = tr["b_mrr"].iloc[j]
            steps.append(dict(step=j, what=what, path=path, covered=covered, verdict="Yes" if score > 0 else "No", score=round(score, 1),
                              tokens=int(tr["spent"].iloc[j]), rank=int(round(1 / rr)) if rr > 0 else None,
                              is_gold=bool(view == READ and ep.gold[i])))
        out[name] = steps
    return out


def figure(tr: dict, max_tokens=8000):
    plots.setup()
    fig, ax = plt.subplots(figsize=(4.3, 2.35), layout="constrained")
    ax.tick_params(labelsize=8.6, pad=2)
    for name, color, label in (("rank_read", ORANGE, "Reads only, rank order"), ("cars", BLUE, "CARS")):
        st = [s for s in tr[name] if s["rank"] is not None and s["tokens"] <= max_tokens]
        x, y = [s["tokens"] for s in st], [s["rank"] for s in st]
        ax.step(x + [max_tokens], y + [y[-1]], where="post", color=color, lw=2.2 if name == "cars" else 1.6, label=label,
                zorder=4 if name == "cars" else 3)
        ax.plot(x, y, ls="", marker="o", ms=2.8, color=color, zorder=5)
    ax.set_yscale("log")
    top = max(s["rank"] for n in ("cars", "rank_read") for s in tr[n] if s["rank"] and s["tokens"] <= max_tokens)
    ticks = [v for v in (1, 2, 3, 5, 10, 20, 50, 100) if v <= top * 1.3]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_ylim(top * 1.35, 0.85)
    ax.set_xlim(-max_tokens * 0.02, max_tokens)
    ax.set_xticks(range(0, max_tokens + 1, 2000))
    ax.set_xticklabels(["0"] + [f"{v // 1000}k" for v in range(2000, max_tokens + 1, 2000)])
    ax.set_xlabel("LLM tokens spent on this issue", fontsize=9.2, labelpad=3)
    ax.set_ylabel("Rank of the gold function", fontsize=9.2, labelpad=3)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=8.8, frameon=False, handlelength=1.8)
    save(fig, str(FIG / "final_example.png"), tight=False)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--issue", default="")
    args = ap.parse_args()
    if args.list or not args.issue:
        candidates()
        return
    tr = trace(args.issue)
    (RES / "example_trace.json").write_text(json.dumps(tr, indent=1))
    figure(tr)
    print(tr["instance_id"], "|", tr["title"], "| pool", tr["pool"], "| gold", tr["gold"])
    for name in ("cars", "rank_read"):
        print(name)
        for s in tr[name][:9]:
            print("  ", s)


if __name__ == "__main__":
    main()
