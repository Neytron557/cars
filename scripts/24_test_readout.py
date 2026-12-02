"""The pre-registered contrasts of docs/test_plan.md, read with its rules on the scored test split.

  python3 scripts/24_test_readout.py          -> docs/test_readout.md

Written after the test split was scored; it changes no analysis. It takes every
contrast listed in docs/test_plan.md (fixed before scoring, FREEZE.md) from the
result files and applies the reading rules stated there:
  - "confirmed": the 95% interval on the test split excludes zero in the direction seen on development;
  - "about zero, as expected": for a contrast expected to be about zero, the test interval contains zero
    or the difference is below one MRR point;
  - "not confirmed": everything else (both numbers are shown).
Contrasts for which the plan states no expectation are shown as "reported".
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CARS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from cars.report import Numbers, ci  # noqa: E402

N = Numbers(ROOT, ROOT)
SCHED = [("rank_read", "reads only"), ("rank_skim", "outlines only"), ("cascade", "outline the files of the top 20 candidates, then read"),
         ("cascade_all", "outline everything, then read")]


def verdict(dev, test, kind):
    """kind: 'dir' (direction of the development difference expected), 'zero' (about zero expected), 'report' (no expectation)."""
    if test is None:
        return "missing"
    if kind == "report":
        return "reported"
    side = " (test interval above zero)" if test["lo"] > 0 else " (test interval below zero)" if test["hi"] < 0 else ""
    if kind == "zero":
        return "about zero, as expected" if (test["lo"] <= 0 <= test["hi"] or abs(test["diff"]) < 0.01) else "not confirmed" + side
    up = dev["diff"] > 0
    return "confirmed" if (test["lo"] > 0 if up else test["hi"] < 0) else "not confirmed" + side


ROWS = []


def row(group, label, dev, test, kind):
    ROWS.append((group, label, ci(dev) if dev else "n/a", ci(test) if test else "n/a",
                 {"dir": "same sign as dev", "zero": "about zero", "report": "none stated"}[kind], verdict(dev, test, kind)))


def vs_cars(stem, pol, sp, **kw):
    sm = N.summary(stem, sp, **kw)
    return sm["paired_auc_vs_cars"].get(pol) if sm else None


def pair(stem, key, sp, **kw):
    sm = N.summary(stem, sp, **kw)
    return sm["paired_auc_pairs"].get(key) if sm else None


def fam(stem, key, sp):
    o = N.stopping(stem, sp)
    return o["families"][key]["mean_delta"] if o and key in o["families"] else None


def build():
    # C1-C4: evidence type and coverage-aware control (Qwen-7B judge, anytime MRR)
    row("C1", "files, weak prior: outlines only − reads only", pair("file_qwen7b_lexical", "rank_skim - rank_read", "dev"),
        pair("file_qwen7b_lexical", "rank_skim - rank_read", "test"), "dir")
    for p, name in SCHED[::-1]:
        row("C2", f"functions, weak prior: CARS − {name}", vs_cars("fn_qwen7b_lexical", p, "dev"), vs_cars("fn_qwen7b_lexical", p, "test"), "dir")
    row("C3", "files, strong prior: outlines only − reads only", pair("file_qwen7b_full", "rank_skim - rank_read", "dev"),
        pair("file_qwen7b_full", "rank_skim - rank_read", "test"), "zero")
    for p, name in SCHED[::-1]:
        row("C3", f"functions, strong prior: CARS − {name}", vs_cars("fn_qwen7b_full", p, "dev"), vs_cars("fn_qwen7b_full", p, "test"), "zero")
    for p, name in (("rank_skim", "outlines only"), ("cascade_all", "outline everything, then read")):
        row("C4", f"files, weak prior: CARS − {name}", vs_cars("file_qwen7b_lexical", p, "dev"), vs_cars("file_qwen7b_lexical", p, "test"), "zero")
    # S1: stop rules on the Qwen-7B CARS trajectories
    rules = [("conf", "belief: top probability", "zero"), ("allocate", "belief: budget from a fitted score", "zero"),
             ("skip", "belief: skip or spend", "zero"), ("critic:qwen7b_a", "critic Qwen 7B, charged", "zero"),
             ("critic:gpt_a", "critic GPT-4.1-mini, charged", "zero"), ("critic:qwen7b_a:free", "critic Qwen 7B, if free", "dir"),
             ("critic:gpt_a:free", "critic GPT-4.1-mini, if free", "dir"), ("critic:qwen7b_a:triage", "critic Qwen 7B, one question at 0 tokens", "report"),
             ("critic:gpt_a:triage", "critic GPT-4.1-mini, one question at 0 tokens", "report"),
             ("verdict=Yes", "naive: the judge's first Yes", None), ("critic:qwen7b_a=Yes", "naive: Qwen critic says Yes", None),
             ("critic:gpt_a=Yes", "naive: GPT critic says Yes", None)]
    for stem, setting in (("fn_qwen7b_lexical", "functions, weak prior"), ("fn_qwen7b_full", "functions, strong prior"),
                          ("file_qwen7b_lexical", "files, weak prior"), ("file_qwen7b_full", "files, strong prior")):
        for key, name, kind in rules:
            if kind is None:      # the plan expects the naive rules below a fixed budget at function level with the weak prior
                kind = "dir" if stem == "fn_qwen7b_lexical" else "report"
            if key == "critic:gpt_a" and stem == "fn_qwen7b_full":
                kind = "dir"      # the development reading: a stronger critic helps here (+0.9 [+0.2, +1.7])
            row("S1", f"{setting}: {name} − fixed budget", fam(stem, key, "dev"), fam(stem, key, "test"), kind)
    # S3: GPT-4.1-mini as judge and critic
    for stem, setting in (("fn_gpt41mini_lexical", "weak prior"), ("fn_gpt41mini_full", "strong prior")):
        for key, name in (("critic:gpt_a", "critic GPT-4.1-mini, charged"), ("conf", "belief: top probability")):
            row("S3", f"GPT judge, functions, {setting}: {name} − fixed budget", fam(stem, key, "dev"), fam(stem, key, "test"), "zero")
    # J1: judge strength; J2: C2 with the GPT judge
    for feats, prior in (("lexical", "weak"), ("full", "strong")):
        for tag, name in (("qwen1.5b", "Qwen 1.5B"), ("qwen3b", "Qwen 3B"), ("qwen7b", "Qwen 7B"), ("gpt41mini", "GPT-4.1-mini")):
            g = lambda sp: (N.summary(f"fn_{tag}_{feats}", sp) or {}).get("paired_final_vs_prior")
            row("J1", f"functions, {prior} prior, {name}: CARS at 64k − first stage", g("dev"), g("test"), "dir")
    for p, name in SCHED[::-1]:
        row("J2", f"GPT judge, functions, weak prior: CARS − {name}", vs_cars("fn_gpt41mini_lexical", p, "dev"),
            vs_cars("fn_gpt41mini_lexical", p, "test"), "dir")
    row("J2", "GPT judge, functions, strong prior: CARS − reads only", vs_cars("fn_gpt41mini_full", "rank_read", "dev"),
        vs_cars("fn_gpt41mini_full", "rank_read", "test"), "zero")
    # B2: hybrid against the reranker alone at equal tokens
    lw = {sp: N.listwise(sp) for sp in ("dev", "test")}
    for key, name, kind in (("lexical_4000", "weak prior, CARS 4k (declared)", "dir"), ("lexical_8000", "weak prior, CARS 8k (sensitivity)", "dir"),
                            ("full_4000", "strong prior, CARS 4k (declared)", "zero"), ("full_8000", "strong prior, CARS 8k (sensitivity)", "zero")):
        h = lambda sp: lw[sp]["hybrid_vs_reranker"][key]["fn_mrr"] if lw[sp] else None
        row("B2", f"hybrid − reranker alone, {name}", h("dev"), h("test"), kind)
    # R1, R2: C1 and C2 under the cached-prefix cost model and on recent issues
    for grp, kw, what in (("R1", dict(cached=True), "cached prefix"), ("R2", dict(recent=True), "issues after 2024-10-31")):
        row(grp, f"{what}: files, weak prior: outlines only − reads only", pair("file_qwen7b_lexical", "rank_skim - rank_read", "dev", **kw),
            pair("file_qwen7b_lexical", "rank_skim - rank_read", "test", **kw), "dir")
        for p, name in SCHED[::-1]:
            row(grp, f"{what}: functions, weak prior: CARS − {name}", vs_cars("fn_qwen7b_lexical", p, "dev", **kw),
                vs_cars("fn_qwen7b_lexical", p, "test", **kw), "dir")
    # ablations
    for p, name, kind in (("cars_read_only", "without outlines", "dir"), ("cars_no_rel", "without relative evidence", "dir"),
                          ("cars_no_struct", "without structure terms", "zero"), ("cars_no_cost", "without cost normalisation", "zero")):
        row("Ablation", f"functions, weak prior: CARS − CARS {name}", vs_cars("fn_qwen7b_lexical", p, "dev"), vs_cars("fn_qwen7b_lexical", p, "test"), kind)


def main():
    build()
    order = ["confirmed", "about zero, as expected", "not confirmed", "reported", "missing"]
    counts = {v: sum(r[5].startswith(v) for r in ROWS) for v in order}
    lines = ["# Test split: the pre-registered contrasts", "",
             "Generated by `scripts/24_test_readout.py` from the files in `results/` after the single scoring run "
             "(`docs/test_run.log`). The contrasts, their expected direction and the reading rules are those of "
             "`docs/test_plan.md`, fixed before the test split was scored (`FREEZE.md`):", "",
             "- **confirmed**: the 95% interval on the test split excludes zero in the direction seen on development;",
             "- **about zero, as expected**: for a contrast expected to be about zero, the test interval contains zero or the "
             "difference is below one MRR point;",
             "- **not confirmed**: everything else; **reported**: the plan states no expectation.", "",
             "Differences in MRR points with 95% paired bootstrap intervals over repositories; Qwen2.5-Coder-7B judge unless stated.", "",
             "Summary: " + ", ".join(f"{counts[v]} {v}" for v in order if counts[v]) + ".", "",
             "| | Contrast | Development | Test | Expected | Reading |", "|---|---|---:|---:|---|---|"]
    for grp, label, d, t, exp, v in ROWS:
        lines.append(f"| {grp} | {label} | {d} | {t} | {exp} | {'**' + v + '**' if v.startswith('not confirmed') else v} |")
    order_j1 = []
    for feats, prior in (("lexical", "weak"), ("full", "strong")):
        for sp in ("dev", "test"):
            v = [N.summary(f"fn_{tag}_{feats}", sp)["paired_final_vs_prior"]["diff"] for tag in ("qwen1.5b", "qwen3b", "qwen7b", "gpt41mini")]
            order_j1.append(f"{prior} prior, {sp}: {'yes' if v == sorted(v) else 'no'}")
    lines += ["", "J1, ordering of the four judges (1.5B < 3B < 7B < GPT-4.1-mini): " + "; ".join(order_j1) + "."]
    out = ROOT / "docs" / "test_readout.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}: " + ", ".join(f"{counts[v]} {v}" for v in order if counts[v]))
    for grp, label, d, t, exp, v in ROWS:
        if v.startswith("not confirmed"):
            print(f"  {v}: {grp} {label}: dev {d}, test {t}")


if __name__ == "__main__":
    main()
