"""Static analysis of one repository snapshot: definitions, import graph, BM25
and issue-mention features. Uses only the issue text and the snapshot; never
the reference patch.
"""
import ast
import math
import os
import pickle
import re
import warnings
from collections import defaultdict

import numpy as np

from . import data

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SUB_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = set(
    """a an the and or of to in is it this that for on with as at by be are was were not
    if else then from import def class return self none true false we i you can will would
    should when which have has had do does did but so than there here what how why also
    any all some no yes use used using get set new one two see may just like been into""".split()
)


def code_tokens(text: str) -> list:
    """Identifier-aware tokens: `getUserName` -> getusername, get, user, name."""
    out = []
    for tok in TOKEN_RE.findall(text):
        low = tok.lower()
        if len(low) < 2 or low in STOP:
            continue
        out.append(low)
        if "_" in tok or (tok != low and tok != tok.upper()):
            for part in SUB_RE.findall(tok.replace("_", " ")):
                p = part.lower()
                if len(p) > 1 and p != low and p not in STOP:
                    out.append(p)
    return out


# ---------------------------------------------------------------- definitions
def _first_line(doc, n=110):
    if not doc:
        return ""
    line = doc.strip().split("\n", 1)[0].strip()
    return line[:n]


def _sig(node) -> str:
    try:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            return f"class {node.name}({bases})" if bases else f"class {node.name}"
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{prefix} {node.name}({ast.unparse(node.args)})"
    except Exception:
        return getattr(node, "name", "?")


def _start(node) -> int:
    decos = [d.lineno for d in getattr(node, "decorator_list", [])]
    return min([node.lineno] + decos)


FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def analyze_file(src: str) -> dict:
    """Definitions, imports and module docstring for one file.

    defs: list of dict(kind, qual, start, end, sig, doc) with 1-based inclusive
    line spans. Falls back to regexes when `ast` cannot parse the file
    (Python-2 syntax, templates).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return _analyze_regex(src)
    defs, imports = [], []

    def visit_class(node, prefix):
        qual = prefix + node.name
        defs.append(
            dict(kind="class", qual=qual, start=_start(node), end=node.end_lineno,
                 sig=_sig(node), doc=_first_line(ast.get_docstring(node, clean=False)))
        )
        for ch in node.body:
            if isinstance(ch, FUNC):
                defs.append(
                    dict(kind="method", qual=f"{qual}.{ch.name}", start=_start(ch),
                         end=ch.end_lineno, sig=_sig(ch),
                         doc=_first_line(ast.get_docstring(ch, clean=False)))
                )
            elif isinstance(ch, ast.ClassDef) and prefix.count(".") < 1:
                visit_class(ch, qual + ".")

    for node in tree.body:
        if isinstance(node, FUNC):
            defs.append(
                dict(kind="func", qual=node.name, start=_start(node), end=node.end_lineno,
                     sig=_sig(node), doc=_first_line(ast.get_docstring(node, clean=False)))
            )
        elif isinstance(node, ast.ClassDef):
            visit_class(node, "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append((a.name, (), 0))
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.module or "", tuple(a.name for a in node.names), node.level))
    try:
        mdoc = _first_line(ast.get_docstring(tree, clean=False), 160)
    except Exception:
        mdoc = ""
    return dict(defs=defs, imports=imports, doc=mdoc, parsed=True)


_DEF_RE = re.compile(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_]\w*)\s*(\(.*)?")
_IMP_RE = re.compile(r"^\s*(?:from\s+(\.*)([\w.]*)\s+import\s+(.+)|import\s+([\w., ]+))")


def _analyze_regex(src: str) -> dict:
    lines = src.split("\n")
    heads, imports = [], []
    for i, line in enumerate(lines, 1):
        m = _DEF_RE.match(line)
        if m and len(m.group(1).expandtabs(4)) <= 4:
            heads.append((i, len(m.group(1).expandtabs(4)), m.group(2), m.group(3), line.strip()))
            continue
        m = _IMP_RE.match(line)
        if m:
            if m.group(4):
                for name in m.group(4).split(","):
                    name = name.strip().split(" as ")[0].strip()
                    if name:
                        imports.append((name, (), 0))
            else:
                names = tuple(
                    n.strip().split(" as ")[0].strip(" ()\\") for n in m.group(3).split(",")
                )
                imports.append((m.group(2), tuple(n for n in names if n), len(m.group(1))))
    defs, cls = [], None
    for k, (ln, ind, kw, name, text) in enumerate(heads):
        end = len(lines)
        for ln2, ind2, *_ in heads[k + 1:]:
            if ind2 <= ind:
                end = ln2 - 1
                break
        if kw == "class":
            kind, qual = "class", name
            if ind == 0:
                cls = (name, end)
        elif ind > 0 and cls and ln <= cls[1]:
            kind, qual = "method", f"{cls[0]}.{name}"
        else:
            kind, qual = "func", name
        defs.append(dict(kind=kind, qual=qual, start=ln, end=end, sig=text.rstrip(":")[:160], doc=""))
    return dict(defs=defs, imports=imports, doc="", parsed=False)


# --------------------------------------------------------------- import graph
def _dotted(path: str) -> str:
    mod = path[:-3].replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


class ModuleMap:
    """Resolve dotted module names to repository files by path suffix."""

    def __init__(self, paths):
        self.paths = paths
        self.suffix = defaultdict(list)
        for i, p in enumerate(paths):
            parts = _dotted(p).split(".")
            for k in range(len(parts)):
                self.suffix[".".join(parts[k:])].append(i)
        self.by_path = {p: i for i, p in enumerate(paths)}

    def resolve(self, module: str, importer: int = -1, max_amb: int = 3):
        cands = self.suffix.get(module)
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        if importer >= 0:
            d = self.paths[importer].rsplit("/", 1)[0] if "/" in self.paths[importer] else ""
            same = [c for c in cands if self.paths[c].startswith(d + "/")] if d else []
            if len(same) == 1:
                return same[0]
        if len(cands) > max_amb:
            return None
        return min(cands, key=lambda c: (self.paths[c].count("/"), len(self.paths[c])))

    def resolve_relative(self, importer: int, level: int, module: str):
        base = self.paths[importer].split("/")[:-1]
        if level - 1 > len(base):
            return None
        base = base[: len(base) - (level - 1)]
        stem = "/".join(base + (module.split(".") if module else []))
        for cand in (stem + ".py", stem + "/__init__.py"):
            if cand in self.by_path:
                return self.by_path[cand]
        return None


def import_edges(paths, analyses):
    """Directed edges importer -> imported, as an int32 array [E, 2]."""
    mm = ModuleMap(paths)
    edges = set()
    for i, an in enumerate(analyses):
        for module, names, level in an["imports"]:
            targets = []
            if level > 0:
                for n in names:
                    targets.append(mm.resolve_relative(i, level, f"{module}.{n}" if module else n))
                targets.append(mm.resolve_relative(i, level, module))
            else:
                for n in names:
                    targets.append(mm.resolve(f"{module}.{n}", i))
                targets.append(mm.resolve(module, i))
                if not names and "." in module:  # `import a.b.c` also binds a.b
                    targets.append(mm.resolve(module.rsplit(".", 1)[0], i))
            for t in targets:
                if t is not None and t != i:
                    edges.add((i, t))
    return np.array(sorted(edges), dtype=np.int32).reshape(-1, 2), mm


# ------------------------------------------------------------ issue mentions
_PY_PATH_RE = re.compile(r"[\w\-./\\]+\.py\b")
_DOTTED_RE = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")
_BACKTICK_RE = re.compile(r"`([^`\n]{2,80})`")


def mention_features(issue: str, paths, analyses, mm: ModuleMap):
    """Zero-cost evidence that the issue text names a file or its symbols.

    path_level: 0 none, 1 basename.py, 2 two or more trailing path components
    (also dotted module names). sym: sum over issue identifiers that the file
    defines, weighted by 1/sqrt(number of files defining that name).
    """
    n = len(paths)
    path_level = np.zeros(n, dtype=np.int8)
    by_base = defaultdict(list)
    for i, p in enumerate(paths):
        by_base[p.rsplit("/", 1)[-1]].append(i)
    for m in set(_PY_PATH_RE.findall(issue)):
        parts = [x for x in m.replace("\\", "/").split("/") if x not in ("", ".", "..")]
        if not parts:
            continue
        for i in by_base.get(parts[-1], ()):
            fp = paths[i].split("/")
            k = 0
            while k < min(len(fp), len(parts)) and fp[-1 - k] == parts[-1 - k]:
                k += 1
            path_level[i] = max(path_level[i], 2 if k >= 2 else 1)
    for m in set(_DOTTED_RE.findall(issue)):
        parts = m.split(".")
        for cut in range(len(parts), 1, -1):
            cands = mm.suffix.get(".".join(parts[:cut]))
            if cands and len(cands) <= 3:
                for i in cands:
                    path_level[i] = max(path_level[i], 2)
                break

    defined = defaultdict(set)
    for i, an in enumerate(analyses):
        for d in an["defs"]:
            defined[d["qual"].rsplit(".", 1)[-1]].add(i)
    idents = set()
    for tok in TOKEN_RE.findall(issue):
        if len(tok) >= 4 and ("_" in tok.strip("_") or (tok != tok.lower() and tok != tok.upper() and not tok.istitle()) or tok.istitle() and len(tok) >= 6):
            idents.add(tok)
    for span in _BACKTICK_RE.findall(issue):
        idents.update(t for t in TOKEN_RE.findall(span) if len(t) >= 3)
    for m in re.findall(r"\b([A-Za-z_]\w{2,})\s*\(", issue):
        idents.add(m)
    sym = np.zeros(n, dtype=np.float32)
    for name in idents:
        files = defined.get(name)
        if files and len(files) <= 25:
            w = 1.0 / math.sqrt(len(files))
            for i in files:
                sym[i] += w
    return path_level, sym


# --------------------------------------------------------------------- BM25
def bm25_scores(paths, contents, issue: str) -> np.ndarray:
    # bm25s optionally imports JAX, which would grab GPU memory in every worker.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import bm25s

    corpus = []
    for p, c in zip(paths, contents):
        ptoks = code_tokens(p.replace("/", " ").replace(".py", ""))
        corpus.append(ptoks * 3 + code_tokens(c))
    query = list(dict.fromkeys(code_tokens(issue)))
    if not query or not corpus:
        return np.zeros(len(paths), dtype=np.float32)
    bm = bm25s.BM25()
    bm.index(corpus, show_progress=False)
    vocab = bm.vocab_dict
    query = [q for q in query if q in vocab]
    if not query:
        return np.zeros(len(paths), dtype=np.float32)
    return np.asarray(bm.get_scores(query), dtype=np.float32)


# -------------------------------------------------------------------- driver
def index_path(instance_id: str):
    return data.INDEX / f"{instance_id}.pkl"


def build_index(instance_id: str, issue: str, force: bool = False) -> dict:
    """Index one snapshot (non-test .py files only) and cache the result."""
    out = index_path(instance_id)
    if out.exists() and not force:
        return {"instance_id": instance_id, "status": "cached"}
    snap = data.load_snapshot(instance_id)
    keep = ~snap["path"].map(data.is_test_path)
    n_test = int((~keep).sum())
    snap = snap[keep].sort_values("path").reset_index(drop=True)
    paths = snap["path"].tolist()
    contents = snap["content"].tolist()
    analyses = [analyze_file(c) for c in contents]
    edges, mm = import_edges(paths, analyses)
    path_level, sym = mention_features(issue, paths, analyses, mm)
    bm25 = bm25_scores(paths, contents, issue)
    idx = dict(
        instance_id=instance_id,
        paths=paths,
        n_chars=np.array([len(c) for c in contents], dtype=np.int32),
        n_lines=np.array([c.count("\n") + 1 for c in contents], dtype=np.int32),
        parsed=np.array([a["parsed"] for a in analyses], dtype=bool),
        defs=[a["defs"] for a in analyses],
        mod_doc=[a["doc"] for a in analyses],
        edges=edges,
        bm25=bm25,
        mention_path=path_level,
        mention_sym=sym,
        n_test_files=n_test,
    )
    data.INDEX.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(out)
    return {"instance_id": instance_id, "status": "ok", "files": len(paths),
            "edges": int(len(edges)), "unparsed": int((~idx["parsed"]).sum())}


def load_index(instance_id: str) -> dict:
    with open(index_path(instance_id), "rb") as f:
        return pickle.load(f)


def neighbors(idx: dict):
    """Undirected import adjacency: list of int arrays, one per file."""
    n = len(idx["paths"])
    adj = [[] for _ in range(n)]
    for a, b in idx["edges"]:
        adj[a].append(int(b))
        adj[b].append(int(a))
    return [np.array(sorted(set(x)), dtype=np.int32) for x in adj]


# -------------------------------------------------------------------- chunks
def file_chunks(path: str, src: str, defs: list, max_chars: int = 2400) -> list:
    """Function-level chunks of one file, used for dense retrieval and for
    building issue-focused `read` views.

    Returns dicts(kind, qual, start, end, text). Kinds: func, method, class
    (class header up to its first method) and module (code outside all defs).
    """
    lines = src.split("\n")
    out = []
    covered = np.zeros(len(lines) + 2, dtype=bool)
    methods_by_class = defaultdict(list)
    for d in defs:
        if d["kind"] == "method":
            methods_by_class[d["qual"].rsplit(".", 1)[0]].append(d)
    for d in defs:
        s, e = max(1, d["start"]), min(len(lines), d["end"])
        if d["kind"] in ("func", "method"):
            body = "\n".join(lines[s - 1:e])
            out.append(dict(kind=d["kind"], qual=d["qual"], start=s, end=e, text=body[:max_chars]))
            if d["kind"] == "func":
                covered[s:e + 1] = True
        else:
            ms = methods_by_class.get(d["qual"], [])
            head_end = min([m["start"] - 1 for m in ms] + [e, s + 40])
            body = "\n".join(lines[s - 1:max(s, head_end)])
            out.append(dict(kind="class", qual=d["qual"], start=s, end=max(s, head_end), text=body[:max_chars]))
            if "." not in d["qual"]:
                covered[s:e + 1] = True
    rest = [ln for i, ln in enumerate(lines, 1) if not covered[i] and ln.strip()]
    if rest:
        out.append(dict(kind="module", qual="<module>", start=1, end=len(lines),
                        text="\n".join(rest[:60])[:max_chars]))
    return out


def chunk_doc(path: str, ch: dict) -> str:
    """Text fed to the dense retriever for one chunk."""
    return f"{path}\n{ch['qual']}\n{ch['text']}"
