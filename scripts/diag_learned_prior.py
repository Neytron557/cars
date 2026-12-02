"""Gate G1: how strong is the learned zero-token prior (5-fold, repo-grouped)?"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cars import data, env
from cars import eval as ev
from cars.env import FEATURE_SETS

inst = data.load_instances("dev")
eps = env.load_episodes(inst, tag="", workers=32)
folds = inst["fold"].to_numpy()
rows = []
for fs in ("lexical", "full"):
    cols = FEATURE_SETS[fs]
    for k in sorted(set(folds)):
        tr = [e for e, f in zip(eps, folds) if f != k]
        X = np.concatenate([e.X[:, cols] for e in tr]); y = np.concatenate([e.gold for e in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
        for e, f in zip(eps, folds):
            if f == k:
                s = ((e.X[:, cols] - mu) / sd) @ lr.coef_[0]
                rows.append(dict(prior=fs, category=e.category, multi=e.n_gold > 1, **ev.metrics_from_scores(s, e)))
    for name, order in (("bm25", "bm25_order"), ("dense", "dense_order")):
        if fs == "full":
            for e in eps:
                s = np.empty(e.n); s[getattr(e, order)] = -np.arange(e.n)
                rows.append(dict(prior=name, category=e.category, multi=e.n_gold > 1, **ev.metrics_from_scores(s, e)))
df = pd.DataFrame(rows)
print((df.groupby("prior")[["hit1", "hit5", "mrr", "recall5", "acc5", "recall10"]].mean() * 100).round(1).to_string())
print("\nby single/multi-file (acc5, hit1):")
print((df.groupby(["prior", "multi"])[["acc5", "hit1", "mrr"]].mean() * 100).round(1).to_string())
print("\npool ceiling: acc5 if every gold file in the pool were ranked first:",
      round(100 * np.mean([e.gold.sum() == e.n_gold and e.n_gold <= 5 for e in eps]), 1))
