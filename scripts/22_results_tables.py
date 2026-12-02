"""Markdown tables of every reported number, development and test side by side, read from results/.

  python3 scripts/22_results_tables.py             # writes docs/results.md
  python3 scripts/22_results_tables.py --readme    # also replaces the block between the result markers in README.md

Nothing is typed by hand: the README and the slides show what the result files contain.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(os.environ.get("CARS_ROOT", Path(__file__).resolve().parents[1]))
import sys

sys.path.insert(0, str(ROOT))
from cars.report import Numbers, ci, pct, pm, tok  # noqa: E402

POL = [("rank_read", "Reads only, rank order (pointwise rerank)"), ("rank_skim", "Outlines only, rank order"),
       ("cascade", "Outline the files of the top 20 candidates, then read"), ("cascade_all", "Outline everything, then read"),
       ("gar", "Graph-adaptive reranking"), ("cars", "**CARS**")]
SETTINGS = [("fn", "lexical", "functions, weak prior"), ("fn", "full", "functions, strong prior"),
            ("file", "lexical", "files, weak prior"), ("file", "full", "files, strong prior")]
JUDGES = [("qwen1.5b", "Qwen2.5-Coder-1.5B"), ("qwen3b", "Qwen2.5-Coder-3B"), ("qwen7b", "Qwen2.5-Coder-7B"), ("gpt41mini", "GPT-4.1-mini")]
STOP = [("conf", "Belief: stop when the top probability reaches a threshold"), ("allocate", "Belief: budget from a fitted score"),
        ("skip", "Belief: skip the issue or spend the budget"), ("verdict=Yes", "LLM: stop at the judge's first Yes"),
        ("critic:qwen7b_a", "LLM critic (Qwen 7B), tokens charged"), ("critic:qwen7b_a:free", "LLM critic (Qwen 7B), if it were free"),
        ("critic:gpt_a", "LLM critic (GPT-4.1-mini), tokens charged"), ("critic:gpt_a:free", "LLM critic (GPT-4.1-mini), if it were free"),
        ("critic:gpt_a:triage", "LLM critic (GPT-4.1-mini), one question before any inspection")]
SPLIT = {"dev": "dev", "test": "test"}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build(N: Numbers) -> str:
    sp = N.splits
    L = []
    w = L.append
    s0 = {s: N.summary("fn_qwen7b_lexical", s) for s in sp}
    w("All numbers are MRR in percent (differences in MRR points) unless stated otherwise. \"dev\" is the development pool "
      f"({s0['dev']['issues']} issues, {s0['dev']['repos']} repositories, 5-fold cross-validation by repository)"
      + (f"; \"test\" is the held-out split ({s0['test']['issues']} issues, {s0['test']['repos']} repositories), scored once after the "
         "analysis was frozen (`FREEZE.md`)." if N.has_test else "; the test split has not been scored yet.")
      + " Intervals are 95% paired bootstrap intervals over repositories. \"Anytime\" is the mean over the hard budgets from 1k to 64k "
        "judge tokens per issue.\n")

    w("#### 1. Policies with the Qwen2.5-Coder-7B judge: anytime MRR / MRR at 64k tokens\n")
    for level, name in (("fn", "Function level"), ("file", "File level")):
        head = [name] + [f"{pr} prior, {SPLIT[s]}" for pr in ("weak", "strong") for s in sp]
        rows = []
        cells = lambda f: [f(N.summary(f"{level}_qwen7b_{feats}", s)) for feats in ("lexical", "full") for s in sp]
        rows.append(["First stage only (0 tokens)"] + cells(lambda sm: pct(sm["prior_zero_token"]["mrr"])))
        for key, label in POL:
            rows.append([label] + cells(lambda sm: f"{pct(sm['anytime_auc'][key])} / {pct(sm['final_64k'][key])}"))
        w(table(head, rows) + "\n")

    w("Other metrics after 64k judge tokens, function level (Hit@1 / Acc@5 / Acc@10; Acc@k = every gold function within the top k):\n")
    head = ["Function level"] + [f"{pr} prior, {SPLIT[s]}" for pr in ("weak", "strong") for s in sp]
    rows = []
    for key, label in [("prior", "First stage only (0 tokens)")] + POL:
        row = [label]
        for feats in ("lexical", "full"):
            for s in sp:
                sm = N.summary(f"fn_qwen7b_{feats}", s)
                if key == "prior":
                    z = sm["prior_zero_token"]
                    row.append(f"{pct(z['hit1'])} / {pct(z['acc5'])} / {pct(z['acc10'])}")
                else:
                    o = sm.get("other_metrics", {}).get(key)
                    row.append(f"{pct(o['hit1']['final'])} / {pct(o['acc5']['final'])} / {pct(o['acc10']['final'])}" if o else "n/a")
        rows.append(row)
    w(table(head, rows) + "\n")

    w("#### 2. CARS minus each fixed schedule (anytime MRR, paired)\n")
    for tag, jname, settings in (("qwen7b", "Qwen2.5-Coder-7B judge", SETTINGS), ("gpt41mini", "GPT-4.1-mini judge", SETTINGS[:2])):
        head = [jname] + [f"{name}, {SPLIT[s]}" for _, _, name in settings for s in sp]
        rows = []
        for key, label in POL[:4] + [("cascade_m5", "Outline the files of the top 5 candidates, then read"), ("cascade_m10", "Outline the files of the top 10 candidates, then read"),
                                     ("cascade_m40", "Outline the files of the top 40 candidates, then read"), ("gar", "Graph-adaptive reranking")]:
            row = [f"CARS − {label.lower()}"]
            for level, feats, _ in settings:
                for s in sp:
                    sm = N.summary(f"{level}_{tag}_{feats}", s)
                    row.append(ci(sm["paired_auc_vs_cars"][key]) if sm and key in sm["paired_auc_vs_cars"] else "n/a")
            rows.append(row)
        w(table(head, rows) + "\n")

    w("#### 3. Evidence type and ablations (Qwen2.5-Coder-7B judge, anytime MRR, paired)\n")
    head = ["Contrast"] + [f"{name}, {SPLIT[s]}" for _, _, name in SETTINGS for s in sp]
    rows = []
    for key, label in (("rank_skim - rank_read", "Outlines only − reads only"), ("cascade_all - rank_read", "Outline everything, then read − reads only")):
        row = [label]
        for level, feats, _ in SETTINGS:
            for s in sp:
                sm = N.summary(f"{level}_qwen7b_{feats}", s)
                row.append(ci(sm["paired_auc_pairs"][key]) if sm and key in sm.get("paired_auc_pairs", {}) else "n/a")
        rows.append(row)
    for key, label in (("cars_read_only", "CARS − CARS without outlines"), ("cars_no_rel", "CARS − CARS without relative evidence"),
                       ("cars_no_struct", "CARS − CARS without structure terms"), ("cars_no_cost", "CARS − CARS without cost normalisation"),
                       ("cars_voi", "CARS − CARS with a top-k value-of-information gain")):
        row = [label]
        for level, feats, _ in SETTINGS:
            for s in sp:
                sm = N.summary(f"{level}_qwen7b_{feats}", s)
                row.append(ci(sm["paired_auc_vs_cars"][key]) if sm and key in sm["paired_auc_vs_cars"] else "n/a")
        rows.append(row)
    w(table(head, rows) + "\n")

    w("#### 4. Stopping rules on the CARS trajectories: MRR minus a fixed budget with the same mean spend\n")
    w("Mean over the target budgets 1k, 2k, 4k, 8k and 16k tokens; rule parameters are chosen on development issues only.\n")
    for tag, jname, settings in (("qwen7b", "Judge: Qwen2.5-Coder-7B", SETTINGS), ("gpt41mini", "Judge: GPT-4.1-mini", SETTINGS[:2])):
        outs = {(level, feats, s): N.stopping(f"{level}_{tag}_{feats}", s) for level, feats, _ in settings for s in sp}
        if not any(outs.values()):
            continue
        head = [jname] + [f"{name}, {SPLIT[s]}" for _, _, name in settings for s in sp]
        rows = []
        for key, label in STOP:
            row = [label]
            for level, feats, _ in settings:
                for s in sp:
                    o = outs[(level, feats, s)]
                    row.append(ci(o["families"][key]["mean_delta"]) if o and key in o["families"] else "n/a")
            if any(c != "n/a" for c in row[1:]):
                rows.append(row)
        for key, label in (("triage", "Upper bound: perfect skip-or-spend decisions"), ("hindsight", "Upper bound: best prefix in hindsight")):
            row = [label]
            for level, feats, _ in settings:
                for s in sp:
                    o = outs[(level, feats, s)]
                    row.append(pm(sum(v["delta"] for v in o["bounds"][key].values()) / len(o["bounds"][key])) if o else "n/a")
            rows.append(row)
        row = ["Issues whose first gold rank no reading changes (%)"]
        for level, feats, _ in settings:
            for s in sp:
                o = outs[(level, feats, s)]
                row.append(pct(o["unchanged_by_reading"], 0) if o else "n/a")
        rows.append(row)
        w(table(head, rows) + "\n")
    outs = {(level, feats, s): N.stopping(f"{level}_qwen7b_{feats}", s) for level, feats, _ in SETTINGS for s in sp}
    head = ["AUROC for \"more reading will not help\", before any inspection"] + [f"{name}, {SPLIT[s]}" for _, _, name in SETTINGS for s in sp]
    rows = []
    for key, label in (("top belief", "Belief: top probability"), ("fitted score at 0 tokens", "Belief: fitted score"),
                       ("critic qwen7b_a", "LLM critic, Qwen 7B"), ("critic gpt_a", "LLM critic, GPT-4.1-mini")):
        row = [label]
        for level, feats, _ in SETTINGS:
            for s in sp:
                o = outs[(level, feats, s)]
                v = o["signal_auroc"].get(key, {}).get("0") if o else None
                row.append(f"{v:.2f}" if v is not None and v == v else "n/a")
        rows.append(row)
    w(table(head, rows) + "\n")

    w("#### 5. Judge strength, function level: MRR at 64k judge tokens\n")
    head = ["Judge"] + [f"{pr} prior, {SPLIT[s]}: {what}" for pr in ("weak", "strong") for s in sp for what in ("reads only", "CARS", "CARS − first stage")]
    rows = []
    for tag, label in JUDGES:
        row = [label]
        for feats in ("lexical", "full"):
            for s in sp:
                sm = N.summary(f"fn_{tag}_{feats}", s)
                if sm is None or "cars" not in sm["final_64k"]:
                    row += ["n/a"] * 3
                else:
                    row += [pct(sm["final_64k"]["rank_read"]), pct(sm["final_64k"]["cars"]),
                            ci(sm["paired_final_vs_prior"]) if "paired_final_vs_prior" in sm else "n/a"]
        rows.append(row)
    w(table(head, rows) + "\n")
    w("First stage only: " + "; ".join(f"{pr} prior, {SPLIT[s]} {pct(N.summary(f'fn_qwen7b_{feats}', s)['prior_zero_token']['mrr'])}"
                                       for pr, feats in (("weak", "lexical"), ("strong", "full")) for s in sp) + ".\n")

    w("#### 6. Published reranker (SweRankLLM-Small, fine-tuned, listwise) and the hybrid, function level\n")
    lw = {s: N.listwise(s) for s in sp}
    if any(lw.values()):
        head = ["First stage, candidates reranked"] + [f"{SPLIT[s]}: {what}" for s in sp for what in ("tokens", "MRR", "Hit@1", "Acc@10", "file Acc@5")]
        rows = []
        names = {"dense": "Dense retriever over all functions (published setup)", "prior_lexical": "Our weak prior", "prior_full": "Our strong prior",
                 "cars_lexical_4000": "Hybrid: CARS 4k tokens on the weak prior", "cars_lexical_8000": "Hybrid: CARS 8k tokens on the weak prior",
                 "cars_full_4000": "Hybrid: CARS 4k tokens on the strong prior", "cars_full_8000": "Hybrid: CARS 8k tokens on the strong prior"}
        for src, label in names.items():
            for top in (0, 10, 20, 50, 100):
                key = f"{src}/top{top}"
                if not any(l and key in l for l in lw.values()):
                    continue
                what = "no reranking" if top == 0 else (f"top {top}" if not src.startswith("cars") else "one window over the top 10")
                if src.startswith("cars") and top == 0:
                    what = "before the reranker window"
                row = [f"{label}, {what}"]
                for s in sp:
                    e = lw[s].get(key) if lw[s] else None
                    row += ([tok(e["tokens"]) if e["tokens"] else "0", f"{e['fn_mrr']:.1f}", f"{e['fn_hit1']:.1f}", f"{e['fn_acc10']:.1f}",
                             f"{e['file_acc5']:.1f}"] if e else ["n/a"] * 5)
                rows.append(row)
        w(table(head, rows) + "\n")
        head = ["Hybrid − reranker alone at the same mean tokens"] + [f"{SPLIT[s]}: {what}" for s in sp for what in ("tokens", "MRR", "Hit@1")]
        rows = []
        for key, label in (("lexical_4000", "Weak prior, CARS budget 4k (pre-declared)"), ("lexical_8000", "Weak prior, CARS budget 8k"),
                           ("full_4000", "Strong prior, CARS budget 4k (pre-declared)"), ("full_8000", "Strong prior, CARS budget 8k")):
            row = [label]
            for s in sp:
                h = lw[s]["hybrid_vs_reranker"].get(key) if lw[s] else None
                row += [tok(h["tokens"]), ci(h["fn_mrr"]), ci(h["fn_hit1"])] if h else ["n/a"] * 3
            rows.append(row)
        w(table(head, rows) + "\n")

    w("#### 7. Robustness of the function-level result (Qwen2.5-Coder-7B judge, anytime MRR, paired)\n")
    head = ["CARS minus"] + [f"{name}, {SPLIT[s]}" for _, _, name in SETTINGS for s in sp]
    rows = []
    for kw, tag in ((dict(), "as measured"), (dict(cached=True), "issue prefix billed once (cached prefix)"),
                    (dict(recent=True), "only issues created after 2024-10-31")):
        for key, label in (("rank_read", "reads only"), ("cascade_all", "outline everything, then read")):
            row = [f"{label}, {tag}"]
            for level, feats, _ in SETTINGS:
                for s in sp:
                    sm = N.summary(f"{level}_qwen7b_{feats}", s, **kw)
                    row.append(ci(sm["paired_auc_vs_cars"][key]) if sm and key in sm["paired_auc_vs_cars"] else "n/a")
            rows.append(row)
    w(table(head, rows) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", action="store_true", help="replace the block between the result markers in README.md")
    ap.add_argument("--test-root", default="", help="layout test only: another project root holding stand-in test results")
    ap.add_argument("--out", default="docs/results.md")
    args = ap.parse_args()
    N = Numbers(ROOT, Path(args.test_root) if args.test_root else ROOT)
    text = build(N)
    out = ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Results\n\n" + text)
    print(f"wrote {out} ({len(text.splitlines())} lines; test split included: {N.has_test})")
    if args.readme:
        if args.test_root:
            raise SystemExit("--readme writes real numbers only")
        p = ROOT / "README.md"
        s = p.read_text()
        a, b = "<!-- results:start -->", "<!-- results:end -->"
        if a not in s or b not in s:
            raise SystemExit("README.md has no result markers")
        p.write_text(s[: s.index(a) + len(a)] + "\n" + text + "\n" + s[s.index(b):])
        print("README.md updated")


if __name__ == "__main__":
    main()
