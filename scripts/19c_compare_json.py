"""Compare every number in two result files (JSON), e.g. a shipped reranker table and its re-scored copy.

  python3 scripts/19c_compare_json.py results/listwise_dev.json results/listwise_dev_repro.json
"""
import json
import math
import sys

worst, n, missing = 0.0, 0, []


def walk(x, y, at):
    global worst, n
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in y:
                missing.append(f"{at}/{k}")
            else:
                walk(v, y[k], f"{at}/{k}")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        n += 1
        if not (isinstance(x, float) and math.isnan(x) and math.isnan(y)):
            worst = max(worst, abs(x - y))


walk(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), "")
if missing:
    print("missing in the reproduced file:", missing[:10])
ok = worst < 1e-9 and not missing
print(("REPRODUCED: identical to the shipped results" if ok else f"DIFFERENT from the shipped results (max {worst:.2e})") + f" ({n} numbers)")
sys.exit(0 if ok else 1)
