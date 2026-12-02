"""Compare two curve files policy by policy (used by the notebook to check a reproduced replay).

  python3 scripts/19_compare.py results/curves_fn_qwen7b_lexical.parquet results/curves_repro_fn_qwen7b_lexical.parquet

Prints one line per ranking and a verdict. A replay is deterministic, so a difference of exactly zero is expected
in every per-issue value (metrics and tokens spent). If anything differs, it also prints how much the reported
numbers moved (MRR at the largest budget and anytime MRR, in points) and how many issues are affected.
"""
import sys

import numpy as np
import pandas as pd

a, b = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
cols = [c for c in a.columns if c.startswith(("b_", "n_")) or c == "spent"]


def headline(df):
    last = df[df["budget"] == df["budget"].max()]
    anytime = df[df["budget"] >= 1000]["b_mrr"].mean() if (df["budget"] >= 1000).any() else float("nan")
    return 100 * last["b_mrr"].mean(), 100 * anytime


worst, rows, moved, n_diff = 0.0, [], 0.0, 0
for pol in sorted(set(a["policy"]) & set(b["policy"])):
    x = a[a["policy"] == pol].sort_values(["instance_id", "budget"]).reset_index(drop=True)
    y = b[b["policy"] == pol].sort_values(["instance_id", "budget"]).reset_index(drop=True)
    if len(x) != len(y):
        raise SystemExit(f"{pol}: {len(x)} shipped rows, {len(y)} reproduced rows")
    xa, ya = x[cols].to_numpy(dtype=float), y[cols].to_numpy(dtype=float)
    diff = np.where(np.isnan(xa) & np.isnan(ya), 0.0, np.abs(xa - ya))   # NaN on both sides counts as equal
    diff = np.where(np.isnan(diff), np.inf, diff)                       # NaN on one side only counts as different
    d = float(diff.max()) if diff.size else 0.0
    worst = max(worst, d)
    (m1, a1), (m2, a2) = headline(x), headline(y)
    line = f"  {pol:20s} MRR at the largest budget {m2:5.1f}   anytime {a2:5.1f}   max |shipped - reproduced| = {d:.1e}"
    if d >= 1e-9:
        n_diff += 1
        issues = x.loc[(diff >= 1e-9).any(axis=1), "instance_id"].nunique()
        both = [v for v in (abs(m1 - m2), abs(a1 - a2)) if np.isfinite(v)]
        moved = max([moved] + both)
        line += (f"   <- shipped {m1:.2f} / {a1:.2f}, reproduced {m2:.2f} / {a2:.2f} (MRR at the largest budget / anytime); "
                 f"{issues} of {x['instance_id'].nunique()} issues differ")
    rows.append(line)
print("\n".join(rows))
if worst < 1e-9:
    print(f"REPRODUCED: identical to the shipped results for {len(rows)} rankings")
else:
    print(f"DIFFERENT from the shipped results for {n_diff} of {len(rows)} rankings: the reported numbers moved by up to "
          f"{moved:.2f} MRR points (largest per-issue difference {worst:.2e})")
    sys.exit(1)
