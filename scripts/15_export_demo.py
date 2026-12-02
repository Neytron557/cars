"""Pick three development issues for the notebook's live GPU demo and write the
ingredients of their prompts to release/demo/ (see cars/demo.py).

Chosen for a quick demo, not for a favourable outcome: the three prompt-dev
issues with the fewest judge tokens among those whose gold function is in the pool.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

from cars import data, demo, env

inst = data.load_instances("dev")
eps = dict(zip(inst["instance_id"], env.load_episodes(inst, "qwen3b", "yesno", "fn", workers=32)))
cand = []
for r in inst[inst["prompt_dev"]].itertuples():
    e = eps[r.instance_id]
    if e.gold.any():
        cand.append((float(np.nansum(np.where(np.isfinite(e.rcost), e.rcost, 0)) + np.nansum(np.where(np.isfinite(e.gcost), e.gcost, 0))), r.instance_id))
ids = [i for _, i in sorted(cand)[:3]]
demo.export(ids)
for i in ids:
    print(i, f"{(demo.DEMO / (i + '.json')).stat().st_size / 1e3:.0f} kB", "functions", eps[i].n, "groups", eps[i].G)
