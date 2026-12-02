"""Replay environment.

An `Episode` holds everything cached for one issue: the candidate pool, free
prior features, the token cost and (hidden) judge score of every inspection,
and the gold labels. Two kinds of inspection exist:

  READ  one candidate (a file excerpt, or a function body)
  SKIM  one *group* outline that says something about every candidate in the
        group. At file level each file is its own group; at function level the
        group is the file and its outline covers all of the file's functions.

A `Session` is the only object a policy touches. It exposes costs, structure
and prior features, reveals a judge score only once the policy has paid for it,
and holds no gold labels.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data, dense, fnlevel, judge, repo_index, views

SKIM, READ = 0, 1
VIEW_NAMES = ("skim", "read")
FILE_FEATURES = [
    "bm25_rel", "bm25_logrank", "dense", "dense_gap", "dense_logrank",
    "mention_any", "mention_strong", "mention_sym", "log_chars", "is_init", "depth", "log_defs",
]
FEATURES = {"file": FILE_FEATURES, "fn": fnlevel.FEATURES}
FEATURE_SETS = {
    "file": {"full": list(range(12)), "lexical": [0, 1, 5, 6, 7, 8, 9, 10, 11]},
    "fn": {"full": list(range(14)), "lexical": [3, 4, 6, 7, 8, 9, 10, 11, 12, 13]},
}


@dataclass
class Episode:
    instance_id: str
    repo: str
    category: str
    level: str
    names: list             # pool candidates, fused-prior order
    X: np.ndarray           # [n, F] raw prior features
    rcost: np.ndarray       # [n] tokens to read a candidate (inf if not judged)
    robs: np.ndarray        # [n] judge log-odds for the read (nan if not judged)
    grp: np.ndarray         # [n] group of each candidate, -1 if its group has no outline
    gcost: np.ndarray       # [G] tokens to skim a group
    gobs: np.ndarray        # [G] judge log-odds for the group outline
    A1: np.ndarray          # [n, n] bool, primary structural relation
    A2: np.ndarray          # [n, n] bool, secondary structural relation
    gold: np.ndarray        # [n] bool (evaluator / training folds only)
    n_gold: int             # gold targets in the whole repository
    bm25_order: np.ndarray  # pool indices sorted by raw BM25
    dense_order: np.ndarray
    members: list = field(default_factory=list)

    def __post_init__(self):
        self.members = [np.flatnonzero(self.grp == g) for g in range(len(self.gcost))]

    @property
    def n(self):
        return len(self.names)

    @property
    def G(self):
        return len(self.gcost)

    def skim_obs(self) -> np.ndarray:
        """Group outline score seen from each candidate (nan if none)."""
        out = np.full(self.n, np.nan)
        m = self.grp >= 0
        out[m] = self.gobs[self.grp[m]]
        return out


def _ranks(scores: np.ndarray) -> np.ndarray:
    r = np.empty(len(scores), dtype=np.int64)
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


def load_file_episode(row, tag: str, variant: str = "yesno") -> Episode:
    iid = row["instance_id"]
    idx = repo_index.load_index(iid)
    dense_file, _ = dense.load_dense(iid)
    v = pd.read_parquet(views.VIEWS / f"{iid}.parquet", columns=["file_idx", "view"])
    pool = np.array(list(dict.fromkeys(v["file_idx"].tolist())), dtype=np.int64)
    n = len(pool)
    pos = {int(f): i for i, f in enumerate(pool)}
    bm25, rb, rd = idx["bm25"], _ranks(idx["bm25"]), _ranks(dense_file)
    paths = [idx["paths"][f] for f in pool]
    X = np.stack(
        [
            bm25[pool] / max(float(bm25.max()), 1e-6),
            np.log1p(rb[pool]),
            dense_file[pool],
            float(dense_file.max()) - dense_file[pool],
            np.log1p(rd[pool]),
            (idx["mention_path"][pool] >= 1).astype(float),
            (idx["mention_path"][pool] >= 2).astype(float),
            np.minimum(idx["mention_sym"][pool], 3.0),
            np.log1p(idx["n_chars"][pool]),
            np.array([p.endswith("__init__.py") for p in paths], dtype=float),
            np.array([p.count("/") for p in paths], dtype=float),
            np.log1p(np.array([len(idx["defs"][f]) for f in pool])),
        ],
        axis=1,
    ).astype(np.float32)
    rcost, robs = np.full(n, np.inf), np.full(n, np.nan)
    gcost, gobs = np.full(n, np.inf), np.full(n, np.nan)
    if tag:  # tag="" loads the free prior only (no judgments)
        jd = judge.load_judgments(tag, variant, iid)
        for f, vw, c, s in zip(jd["file_idx"], jd["view"], jd["cost"], jd["score"]):
            i = pos[int(f)]
            if vw == "skim":
                gcost[i], gobs[i] = c, s
            else:
                rcost[i], robs[i] = c, s
    A_imp = np.zeros((n, n), dtype=bool)
    for a, b in idx["edges"]:
        ia, ib = pos.get(int(a)), pos.get(int(b))
        if ia is not None and ib is not None:
            A_imp[ia, ib] = A_imp[ib, ia] = True
    dirs = np.array([p.rsplit("/", 1)[0] if "/" in p else "" for p in paths])
    A_dir = dirs[:, None] == dirs[None, :]
    np.fill_diagonal(A_dir, False)
    np.fill_diagonal(A_imp, False)
    gold_set = set(row["gold"])
    return Episode(
        instance_id=iid, repo=row["repo"], category=row["category"], level="file", names=paths, X=X,
        rcost=rcost, robs=robs, grp=np.arange(n), gcost=gcost, gobs=gobs, A1=A_imp, A2=A_dir,
        gold=np.array([p in gold_set for p in paths], dtype=bool), n_gold=len(gold_set),
        bm25_order=np.argsort(-bm25[pool], kind="stable"), dense_order=np.argsort(-dense_file[pool], kind="stable"),
    )


def load_fn_episode(row, tag: str, variant: str = "yesno") -> Episode:
    """Function-level episode. Group = file; the group outline is the cached
    file-level `skim` judgment of the same judge model."""
    iid = row["instance_id"]
    p = pd.read_parquet(fnlevel.FN / f"{iid}.parquet")
    n = len(p)
    X = p[fnlevel.FEATURES].to_numpy(dtype=np.float32)
    rcost, robs = np.full(n, np.inf), np.full(n, np.nan)
    files = list(dict.fromkeys(p["path"].tolist()))
    gid = {f: g for g, f in enumerate(files)}
    grp = np.array([gid[f] for f in p["path"]], dtype=np.int64)
    gcost, gobs = np.full(len(files), np.inf), np.full(len(files), np.nan)
    if tag:
        jd = judge.load_fn_judgments(tag, iid).set_index("key")
        rcost[:] = jd["cost"].reindex(p["key"]).to_numpy(dtype=float, na_value=np.inf)
        robs[:] = jd["score"].reindex(p["key"]).to_numpy(dtype=float, na_value=np.nan)
        fj = judge.load_judgments(tag, variant, iid)
        fj = fj[fj["view"] == "skim"].set_index("path")
        for f, g in gid.items():
            if f in fj.index:
                gcost[g], gobs[g] = float(fj.at[f, "cost"]), float(fj.at[f, "score"])
    grp = np.where(np.isfinite(gcost[grp]), grp, -1)
    same_file = p["path"].to_numpy()[:, None] == p["path"].to_numpy()[None, :]
    cls = np.where(p["kind"] == "method", p["path"] + ":" + p["qual"].str.rsplit(".", n=1).str[0], "")
    same_cls = (cls[:, None] == cls[None, :]) & (cls[:, None] != "")
    np.fill_diagonal(same_file, False)
    np.fill_diagonal(same_cls, False)
    gold_set = set(data.load_gold_functions()[iid])
    return Episode(
        instance_id=iid, repo=row["repo"], category=row["category"], level="fn", names=p["key"].tolist(), X=X,
        rcost=rcost, robs=robs, grp=grp, gcost=gcost, gobs=gobs, A1=same_file, A2=same_cls,
        gold=p["key"].isin(gold_set).to_numpy(), n_gold=len(gold_set),
        bm25_order=np.argsort(p["bm25_rank"].to_numpy(), kind="stable"),
        dense_order=np.argsort(p["dense_rank"].to_numpy(), kind="stable"),
    )


class Session:
    """What a policy is allowed to see and do for one issue."""

    def __init__(self, ep: Episode, max_budget: float):
        self.n, self.G, self.level = ep.n, ep.G, ep.level
        self.X, self.rcost, self.gcost, self.grp, self.members = ep.X, ep.rcost, ep.gcost, ep.grp, ep.members
        self.A1, self.A2 = ep.A1, ep.A2
        self.bm25_order, self.dense_order = ep.bm25_order, ep.dense_order
        self.max_budget = float(max_budget)
        self.has_r = np.zeros(ep.n, dtype=bool)
        self.r_score = np.zeros(ep.n)
        self.has_g = np.zeros(ep.G, dtype=bool)
        self.g_score = np.zeros(ep.G)
        self.spent = 0.0
        self.actions = []            # (view, id, cost): id is a candidate for READ, a group for SKIM
        self.trace = []              # optional, one number per action: the policy's own score for it (CARS: gain per token)
        self.__robs, self.__gobs = ep.robs, ep.gobs   # name-mangled: revealed only by read()/skim()

    # evidence as seen from each candidate: column SKIM is its group's outline
    def has2(self) -> np.ndarray:
        out = np.zeros((self.n, 2), dtype=bool)
        out[:, READ] = self.has_r
        m = self.grp >= 0
        out[m, SKIM] = self.has_g[self.grp[m]]
        return out

    def score2(self) -> np.ndarray:
        out = np.zeros((self.n, 2))
        out[:, READ] = self.r_score
        m = self.grp >= 0
        out[m, SKIM] = self.g_score[self.grp[m]]
        return out

    def can_read(self) -> np.ndarray:
        return (~self.has_r) & np.isfinite(self.rcost) & (self.spent + self.rcost <= self.max_budget)

    def can_skim(self) -> np.ndarray:
        return (~self.has_g) & np.isfinite(self.gcost) & (self.spent + self.gcost <= self.max_budget)

    def read(self, f: int) -> float:
        c = self.rcost[f]
        if self.has_r[f] or not np.isfinite(c) or self.spent + c > self.max_budget:
            raise ValueError(f"illegal read {f}")
        self.spent += c
        self.has_r[f] = True
        self.r_score[f] = self.__robs[f]
        self.actions.append((READ, int(f), float(c)))
        return self.r_score[f]

    def skim(self, g: int) -> float:
        c = self.gcost[g]
        if self.has_g[g] or not np.isfinite(c) or self.spent + c > self.max_budget:
            raise ValueError(f"illegal skim {g}")
        self.spent += c
        self.has_g[g] = True
        self.g_score[g] = self.__gobs[g]
        self.actions.append((SKIM, int(g), float(c)))
        return self.g_score[g]


def _load(args):
    row, tag, variant, level = args
    return (load_fn_episode if level == "fn" else load_file_episode)(row, tag, variant)


def load_episodes(inst: pd.DataFrame, tag: str, variant: str = "yesno", level: str = "file", workers: int = 32):
    from multiprocessing import Pool

    jobs = [(row, tag, variant, level) for row in inst.to_dict("records")]
    with Pool(workers) as pool:
        return pool.map(_load, jobs, chunksize=4)


def load_split(split: str, level: str, tag: str, variant: str = "yesno", packed: bool = False, workers: int = 32,
               allow_missing: bool = False) -> tuple:
    """(meta, episodes) of one split for one judge, from the judge caches or
    from a packed release file. Issues without judgments are an error unless
    `allow_missing` (never silently dropped)."""
    if packed:
        eps, meta = load_packed(split, level, tag)
        return meta.reset_index(drop=True), eps
    inst = data.load_instances(split)
    if level == "fn":
        done = lambda i: judge.fn_out_path(tag, i).exists() and judge.out_path(tag, variant, i).exists()
    else:
        done = lambda i: judge.out_path(tag, variant, i).exists()
    ok = np.array([done(i) for i in inst["instance_id"]], dtype=bool)
    if not ok.all() and not allow_missing:
        raise SystemExit(f"{int((~ok).sum())} {split} issues have no {tag} judgments (e.g. {inst['instance_id'][~ok].tolist()[:3]})")
    inst = inst[ok].reset_index(drop=True)
    return inst, load_episodes(inst, tag, variant, level, workers)


# ------------------------------------------------------------ packed episodes
PACK = data.ROOT / "release" / "episodes"
_STATIC = ["instance_id", "repo", "category", "level", "names", "X", "grp", "gold", "n_gold", "bm25_order", "dense_order"]
_JUDGED = ["rcost", "robs", "gcost", "gobs"]


def pack_path(split: str, level: str):
    return PACK / f"{split}_{level}.pkl.gz"


def pack_episodes(inst: pd.DataFrame, split: str, level: str, tags: list, workers: int = 32):
    """Write everything a replay needs for one split and level into one file:
    candidates, prior features, structure, gold labels, and for every judge the
    token cost and score of every inspection. The replay then needs neither the
    repository snapshots nor the indexes (which are hundreds of MB)."""
    import gzip
    import pickle

    static, judged = None, {}
    for tag in tags:
        eps = load_episodes(inst, tag, "yesno", level, workers=workers)
        if static is None:
            static = [dict({k: getattr(e, k) for k in _STATIC}, A1=np.packbits(e.A1), A2=np.packbits(e.A2)) for e in eps]
        assert [e.names for e in eps] == [s["names"] for s in static], "candidate pools differ between judges"
        judged[tag] = [{k: getattr(e, k).astype(np.float64) for k in _JUDGED} for e in eps]   # float64: API scores are not float32-exact
    meta = inst[[c for c in ("instance_id", "repo", "category", "split", "fold", "prompt_dev") if c in inst.columns]].reset_index(drop=True)
    issues = views.load_issues()            # shared prompt prefix per issue, for the cached-prefix cost model
    meta["prefix_tokens"] = [views.prefix_tokens(issues[i]) for i in meta["instance_id"]]
    PACK.mkdir(parents=True, exist_ok=True)
    with gzip.open(pack_path(split, level), "wb", compresslevel=6) as f:
        pickle.dump(dict(meta=meta, static=static, judged=judged), f, protocol=4)
    return pack_path(split, level)


_PACKS = {}


def load_packed(split: str, level: str, tag: str) -> tuple:
    """(episodes, meta) from a packed file; the counterpart of `load_episodes`."""
    import gzip
    import pickle

    key = (split, level)
    if key not in _PACKS:
        with gzip.open(pack_path(split, level), "rb") as f:
            _PACKS[key] = pickle.load(f)
    d = _PACKS[key]
    if tag not in d["judged"]:
        raise KeyError(f"judge {tag} is not in {pack_path(split, level).name}; available: {sorted(d['judged'])}")
    eps = []
    for s, j in zip(d["static"], d["judged"][tag]):
        n = len(s["names"])
        A1 = np.unpackbits(s["A1"])[: n * n].reshape(n, n).astype(bool)
        A2 = np.unpackbits(s["A2"])[: n * n].reshape(n, n).astype(bool)
        eps.append(Episode(**{k: s[k] for k in _STATIC}, A1=A1, A2=A2, **{k: j[k].astype(np.float64) for k in _JUDGED}))
    return eps, d["meta"]
