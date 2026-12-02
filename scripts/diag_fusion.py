"""How much can the judge add at full information? Cross-validated rankers that
see the free prior plus every judgment in the pool (an upper bound for what any
evidence-selection policy can reach with this judge and a given fusion)."""
import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from cars import data, env, judge
from cars import eval as ev
from cars.env import FEATURE_SETS

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen7b")
ap.add_argument("--variant", default="yesno")
ap.add_argument("--features", default="full")
ap.add_argument("--level", default="file")
args = ap.parse_args()
inst = data.load_instances("dev")
if args.level == "fn":
    have = [judge.fn_out_path(args.tag, i).exists() and judge.out_path(args.tag, args.variant, i).exists() for i in inst["instance_id"]]
else:
    have = [judge.out_path(args.tag, args.variant, i).exists() for i in inst["instance_id"]]
inst = inst[have].reset_index(drop=True)
eps = env.load_episodes(inst, args.tag, args.variant, args.level, workers=32)
folds = inst["fold"].to_numpy()
cols = FEATURE_SETS[args.level][args.features]


def feats(e, kind):
    X = e.X[:, cols]
    r, s = np.nan_to_num(e.robs, nan=-10.0), np.nan_to_num(e.skim_obs(), nan=-10.0)
    zr, zs = (r - r.mean()) / (r.std() + 1e-6), (s - s.mean()) / (s.std() + 1e-6)
    rr = np.log1p(np.argsort(np.argsort(-r)))
    rs = np.log1p(np.argsort(np.argsort(-s)))
    top_gap = r.max() - r
    parts = {"prior": [X], "prior+read": [X, r[:, None]], "prior+skim": [X, s[:, None]],
             "prior+read+skim": [X, r[:, None], s[:, None]],
             "prior+read+skim+relative": [X, r[:, None], s[:, None], zr[:, None], zs[:, None], rr[:, None], rs[:, None], top_gap[:, None]],
             "read only": [r[:, None]], "read+relative": [r[:, None], zr[:, None], rr[:, None], top_gap[:, None]]}
    return np.concatenate(parts[kind], axis=1)


rows = []
for kind in ("prior", "read only", "read+relative", "prior+skim", "prior+read", "prior+read+skim", "prior+read+skim+relative"):
    for model in ("lr", "gbdt"):
        if model == "gbdt" and kind in ("read only",):
            continue
        for k in sorted(set(folds)):
            tr = [e for e, f in zip(eps, folds) if f != k]
            X = np.concatenate([feats(e, kind) for e in tr]); y = np.concatenate([e.gold for e in tr])
            if model == "lr":
                mu, sd = X.mean(0), X.std(0) + 1e-6
                m = LogisticRegression(C=1.0, max_iter=3000).fit((X - mu) / sd, y)
                score = lambda e: ((feats(e, kind) - mu) / sd) @ m.coef_[0]
            else:
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                                   random_state=0).fit(X, y)
                score = lambda e: m.predict_proba(feats(e, kind))[:, 1]
            for e, f in zip(eps, folds):
                if f == k:
                    rows.append(dict(ranker=f"{kind} [{model}]", multi=e.n_gold > 1, **ev.metrics_from_scores(score(e), e)))
df = pd.DataFrame(rows)
print(f"[{args.level}] {args.tag}/{args.variant}, {len(eps)} issues, prior features: {args.features}")
print((df.groupby("ranker", sort=False)[["hit1", "hit5", "mrr", "recall5", "acc5", "acc10"]].mean() * 100).round(1).to_string())
