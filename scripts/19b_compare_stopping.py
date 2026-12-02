"""Compare two stopping-result files rule by rule (used by the notebook to check a reproduced stopping study).

  python3 scripts/19b_compare_stopping.py results/shipped/stopping_fn_qwen7b_lexical_cars.json results/stopping_fn_qwen7b_lexical_cars.json
"""
import json
import sys

a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
worst, rows = 0.0, []
for name in a["families"]:
    if name not in b["families"]:
        raise SystemExit(f"{name}: missing in the reproduced file")
    x, y = a["families"][name], b["families"][name]
    vals = [(x["mean_delta"][k], y["mean_delta"][k]) for k in ("diff", "lo", "hi")]
    vals += [(x["by_target"][t][m], y["by_target"][t][m]) for t in x["by_target"] for m in ("spend", "mrr")]
    d = max(abs(u - v) for u, v in vals)
    worst = max(worst, d)
    m = y["mean_delta"]
    line = (f"  {name:24s} against a fixed budget of equal spend: {100 * m['diff']:+5.1f} [{100 * m['lo']:+5.1f}, {100 * m['hi']:+5.1f}]"
            f"   max |shipped - reproduced| = {d:.1e}")
    if d >= 1e-9:
        s = x["mean_delta"]
        line += f"   <- shipped {100 * s['diff']:+.2f} [{100 * s['lo']:+.2f}, {100 * s['hi']:+.2f}] MRR points"
    rows.append(line)
print("\n".join(rows))
print(("REPRODUCED: identical to the shipped results" if worst < 1e-9 else f"DIFFERENT from the shipped results (max {worst:.2e})")
      + f" for {len(rows)} stop rules")
if worst >= 1e-9:
    sys.exit(1)
