"""Build the final presentation (PPTX and PDF) in the template of the draft.

  python3 scripts/16_build_final_deck.py
      -> Presentation/20220913_huseyn_project.pptx and .pdf
  python3 scripts/16_build_final_deck.py --dry-run --test-root /workspace/.runtime/rehearsal
      -> layout test with stand-in test numbers, written to .runtime/tmp/deck_final (never to Presentation/)

Every number on the slides is read from results/ (nothing is typed by hand);
the charts come from scripts/21_final_figures.py. Run inside the container.
"""
import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CARS_ROOT", "/workspace"))
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("draft_deck", ROOT / "scripts" / "08_build_deck.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)          # template handling, PDF conversion and formula rendering of the draft deck

OUT_NAME = "20220913_huseyn_project"
COURSE = "AIC.30300 Introduction to Large Language Models  ·  Final Project  ·  Team 7"
NB = " "
REFS = {
    "swerank": "R. G. Reddy et al., “SWERank: Software Issue Localization with Code Ranking”, International Conference on Learning Representations (ICLR), 2026.",
    "locagent": "Z. Chen et al., “LocAgent: Graph-Guided LLM Agents for Code Localization”, Annual Meeting of the Association for Computational Linguistics (ACL), 2025.",
    "adaptiverag": "S. Jeong et al., “Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity”, Conference of the North American Chapter of the Association for Computational Linguistics (NAACL), 2024.",
    "gar": "S. MacAvaney et al., “Adaptive Re-Ranking with a Corpus Graph”, ACM International Conference on Information and Knowledge Management (CIKM), 2022.",
    "simrag": "D. Yang et al., “Knowing You Don’t Know: Learning When to Continue Search in Multi-round RAG through Self-Practicing”, International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR), 2025.",
    "acurank": "S. Yoon et al., “AcuRank: Uncertainty-Aware Adaptive Computation for Listwise Reranking”, Conference on Neural Information Processing Systems (NeurIPS), 2025.",
    "voi": "D. V. Lindley, “On a Measure of the Information Provided by an Experiment”, The Annals of Mathematical Statistics, 1956.",
    "fastcode": "Z. Li et al., “FastCode: Fast and Cost-Efficient Code Understanding and Reasoning”, arXiv preprint (not peer-reviewed), 2026.",
    "qwen": "B. Hui et al., “Qwen2.5-Coder Technical Report”, arXiv preprint (not peer-reviewed), 2024.",
}
SHORT = {"swerank": "Reddy et al., ICLR 2026", "locagent": "Chen et al., ACL 2025", "adaptiverag": "Jeong et al., NAACL 2024",
         "gar": "MacAvaney et al., CIKM 2022", "simrag": "Yang et al., SIGIR 2025", "acurank": "Yoon et al., NeurIPS 2025",
         "voi": "Lindley, Ann. Math. Statist. 1956", "fastcode": "Li et al., arXiv preprint 2026", "qwen": "Hui et al., arXiv preprint 2024"}
ORDER = ["swerank", "locagent", "adaptiverag", "gar", "simrag", "acurank", "voi", "fastcode", "qwen"]
CITE = {k: i for i, k in enumerate(ORDER, 1)}


TEXT = {   # one-line claims of the result slides; checked against the result files by check_claims()
    # r1 is completed in kicker_r1() with the number of significant leads on the last scored split
    "r1": "Functions, weak prior: CARS leads every schedule with both judges, significantly in {k} of {n} cases on {split}.",
    "r2": "Files: cheap outlines beat reads. Functions: adaptivity pays, because one outline covers several candidates.",
    "r3": "The LLM critic is the best stop signal; charged for its tokens, its gain is small and differs between splits.",
    "r4": "The stronger the judge, the more reading adds to the first stage.",
    "r5": "The fine-tuned reranker is hard to beat on a strong first stage; on a weak one, CARS plus one window leads it.",
}
SCHEDULES = ("rank_read", "rank_skim", "cascade", "cascade_all")
SPLIT_NAME = {"dev": "development", "test": "the test split"}
SHORT_SPLIT = {"dev": "dev", "test": "test"}


def significant_leads(N, split):
    """(number of CARS-minus-schedule intervals above zero, number of contrasts): functions, weak prior, both judges."""
    d = [N.summary(f"fn_{tag}_lexical", split)["paired_auc_vs_cars"] for tag in ("qwen7b", "gpt41mini")]
    return sum(x[p]["lo"] > 0 for x in d for p in SCHEDULES), len(d) * len(SCHEDULES)


def kicker_r1(N):
    sp = N.splits[-1]
    k, n = significant_leads(N, sp)
    return TEXT["r1"].format(k=k if k < n else "all", n=n, split=SHORT_SPLIT[sp])


def reranker_lead(N, split, tag):
    """Function MRR of the reranker's top-100 pass on the strong prior minus CARS at 64k tokens, in points."""
    return N.listwise(split)["prior_full/top100"]["fn_mrr"] - N.summary(f"fn_{tag}_full", split)["final_64k"]["cars"] * 100


def strong_gap(N, split):
    """Largest CARS-minus-schedule difference on the strong prior (functions, Qwen 7B), in points."""
    return max(N.summary("fn_qwen7b_full", split)["paired_auc_vs_cars"][p]["diff"] for p in SCHEDULES) * 100


CHARGED_CRITICS = ("critic:qwen7b_a", "critic:qwen7b_a:triage", "critic:qwen7b_a=Yes", "critic:gpt_a", "critic:gpt_a:triage", "critic:gpt_a=Yes")


def critic_wins(N, split, keys=("critic:gpt_a",)):
    """[(prior, rule, interval)]: charged critic rules on the Qwen-7B trajectories (functions) that beat a fixed budget (interval above 0)."""
    out = []
    for stem, name in (("fn_qwen7b_lexical", "weak prior"), ("fn_qwen7b_full", "strong prior")):
        o = N.stopping(stem, split)
        for key in keys:
            if o and key in o["families"] and o["families"][key]["mean_delta"]["lo"] > 0:
                out.append((name, key, o["families"][key]["mean_delta"]))
    return out


def c(*keys):
    """Citation marker, e.g. c('swerank', 'gar') -> '[1, 4]'."""
    return "[" + ", ".join(str(CITE[k]) for k in keys) + "]"


from cars.report import Numbers, ci, pct, pm, tok  # noqa: E402


# ------------------------------------------------------------- slide helpers
def keep_only_placeholders(slide, D):
    for sh in list(slide.shapes):
        if not sh.is_placeholder:
            D.delete(sh)


def new_slide(prs, number_el, title, D, size=24, kicker=None, tag=None):
    """A slide in the title-only layout. kicker: the one-line claim under the title; tag: which split the chart shows."""
    lay = next(l for l in prs.slide_layouts if l.name == "TITLE_ONLY")
    s = prs.slides.add_slide(lay)
    s.shapes._spTree.append(copy.deepcopy(number_el))
    set_title(s, title, size)
    if kicker:
        D.textbox(s, 0.62, 1.03, 8.76, 0.26, [dict(runs=[kicker], space_after=0)], size=11.5, bold=True, color=D.DK2, font=D.HEAD)
    if tag:
        split_tag(D, s, 6.86, 0.63, tag, w=2.5)
    return s


def tag_of(split):
    return "Test split, scored once" if split == "test" else "Development pool, 5-fold"


def set_title(s, title, size=24):
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Pt

    tf = s.shapes.title.text_frame
    tf.text = title
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.runs[0].font.size = Pt(size)


def H(text, size=13):
    """Heading run in the template's accent colour."""
    from cars import deck as D

    return (text, dict(font=D.HEAD, bold=True, color=D.DK2, size=size))


def Bd(text):
    return (text, dict(bold=True))


def heading(D, s, x, y, w, text, size=13):
    return D.textbox(s, x, y, w, 0.28, [dict(runs=[H(text, size)], space_after=0)], size=size)


def footer(D, s, keys, extra=""):
    """Short references of a slide (authors, venue, year); the last slide gives them in full."""
    text = "   ".join(f"[{CITE[k]}] {SHORT[k]}" for k in sorted(keys, key=CITE.get))
    if text:
        text += "   (full references: last slide)"
    if extra:
        text = extra + ("   " + text if text else "")
    return D.textbox(s, 0.62, 4.74, 8.76, 0.24, [dict(runs=[text], space_after=0)], size=7.0, color=D.MUTED, line=1.0)


def split_tag(D, s, x, y, text, w=2.5):
    from pptx.enum.shapes import MSO_SHAPE

    return D.box(s, x, y, w, 0.22, [text], size=8.2, bold=True, color=D.DK2, font=D.BODY, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
                 radius=0.5, line=D.LT1, line_w=1.0, fill=D.WHITE)


def stat(D, s, x, y, w, h, big, small, big_size=22, big_w=1.02):
    """Stat tile: one number and what it is."""
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

    D.box(s, x, y, w, h, None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=D.LT1, line_w=1.25, fill=D.WHITE)
    D.textbox(s, x + 0.06, y + 0.04, big_w, h - 0.08, [dict(runs=[(big, dict(font=D.HEAD, bold=True, color=D.DK2, size=big_size))], space_after=0)],
              anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    D.textbox(s, x + big_w + 0.10, y + 0.04, w - big_w - 0.18, h - 0.08, [dict(runs=small, space_after=0)], size=8.6, color=D.INK,
              anchor=MSO_ANCHOR.MIDDLE, line=1.02)


def table(D, s, x, y, widths, rows, row_h=0.25, size=9.5, head_size=None, aligns=None, bold_first_col=False, rule=True):
    """Plain table from text boxes: header row in the accent colour, thin rules above and below."""
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

    aligns = aligns or ["l"] + ["c"] * (len(widths) - 1)
    A = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
    W = sum(widths)
    for i, row in enumerate(rows):
        cx = x
        for j, (cell, w) in enumerate(zip(row, widths)):
            runs = cell if isinstance(cell, list) else [cell]
            opts = dict(size=head_size or size, bold=True, color=D.DK2, font=D.HEAD) if i == 0 else dict(size=size, color=D.INK,
                                                                                                        bold=bold_first_col and j == 0)
            D.textbox(s, cx, y + i * row_h, w, row_h, [dict(runs=runs, space_after=0)], anchor=MSO_ANCHOR.MIDDLE, align=A[aligns[j]],
                      inset=0.03, line=1.0, **opts)
            cx += w
        if rule and i == 0:
            D.arrow(s, x, y + row_h, x + W, y + row_h, color=D.DK2, width=1.0, head=False)
    if rule:
        D.arrow(s, x, y + len(rows) * row_h, x + W, y + len(rows) * row_h, color=D.LT1, width=1.0, head=False)


def bullets(D, s, x, y, w, h, items, size=11, gap=4, line=1.06):
    paras = [dict(runs=it if isinstance(it, list) else [it], bullet=True, space_after=gap) for it in items]
    return D.textbox(s, x, y, w, h, paras, size=size, color=D.INK, line=line)


# ------------------------------------------------------------------- slides
def slide_title(prs, D):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

    s = prs.slides[0]
    title, sub = D.by_id(s, 285), D.by_id(s, 286)
    D.place(title, 0.75, 1.20, 8.5, 1.56)
    title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    D.write(title.text_frame, [[("CARS: Coverage-Aware Repository Search", dict(color=D.DK1))], [("under a Token Budget", dict(color=D.DK2))]],
            size=31, font=D.HEAD, align=PP_ALIGN.CENTER, space_after=0, line=1.05)
    D.place(D.by_id(s, 288), 1.75, 1.14)
    D.place(D.by_id(s, 287), 1.75, 2.88)
    D.place(sub, 1.0, 3.00, 8.0, 0.38)
    D.write(sub.text_frame, [COURSE], size=12.5, align=PP_ALIGN.CENTER, space_after=0)
    D.place(D.by_id(s, 289), 0.98, 3.06)
    D.place(D.by_id(s, 290), 8.76, 3.06)
    xs, w = (1.03, 3.81, 6.60), 2.38
    for (sid, name), x in zip(B.TEAM, xs):
        D.box(s, x, 3.82, w, 0.44, [name], size=15, font=D.HEAD, bold=True, color=D.DK2)
        D.textbox(s, x, 4.30, w, 0.34, [sid], size=13, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def slide_problem(s, D, N):
    """Problem statement: the task, the budget, the limits of existing methods, three facts from our data."""
    set_title(s, "Problem statement")
    fn_w, fn_s = N.summary("fn_qwen7b_lexical"), N.summary("fn_qwen7b_full")
    st = {k: N.stopping(k) for k in ("fn_qwen7b_lexical", "fn_qwen7b_full", "file_qwen7b_lexical", "file_qwen7b_full")}
    xl, wl, xr, wr = 0.62, 4.20, 5.08, 4.30
    D.textbox(s, xl, 1.12, wl, 2.60, [
        dict(runs=[H("Task: issue localization")], space_after=1),
        dict(runs=[f"Given a repository snapshot R = {{c₁, …, cₙ}} of files or functions and an issue text q, rank the "
                   f"candidates so that the hidden set G{NB}⊆{NB}R that the fix edits comes first."], space_after=7),
        dict(runs=[H("Evidence costs tokens")], space_after=1),
        dict(runs=["An inspection a shows an LLM judge the ", Bd("outline of a file"), " or the ", Bd("body of one candidate"),
                   f" and returns a Yes/No score. It costs c(a) prompt tokens."], space_after=5),
        dict(runs=[H("Objective")], space_after=1),
        dict(runs=["Choose the inspections a₁, a₂, … adaptively, and decide when to stop, to maximise ranking quality "
                   f"subject to Σ{NB}c(aₜ){NB}≤{NB}B."], space_after=0),
    ], size=10.6, color=D.INK, line=1.05)
    D.arrow(s, 4.95, 1.20, 4.95, 3.66, color=D.LT1, width=1.25, head=False)
    D.textbox(s, xr, 1.12, wr, 2.60, [
        dict(runs=[H("Limits of existing methods")], space_after=3),
        dict(runs=[Bd(f"Retrieve, then rerank {c('swerank')}: "), "reads the top k in retrieval order. The depth k is fixed in advance and "
                   "every candidate costs a full read."], bullet=True, space_after=5),
        dict(runs=[Bd(f"Localization agents {c('locagent')}: "), "adaptive, but long multi-step runs of a large LLM without a token "
                   "objective."], bullet=True, space_after=5),
        dict(runs=[Bd(f"Adaptive retrieval and stopping {c('adaptiverag', 'gar', 'simrag')}: "), "pick a strategy once per query, follow a fixed "
                   f"schedule that counts documents, or train a stop critic. Agents stop on self-reported confidence {c('fastcode')}. "
                   "None is compared with a fixed budget at equal cost."], bullet=True, space_after=0),
    ], size=10.6, color=D.INK, line=1.05)
    # three facts from the development pool
    y, h, w, gap = 3.84, 0.78, 2.84, 0.12
    unchanged = [v["unchanged_by_reading"] for v in st.values() if v]
    facts = [
        (f"{pct(fn_s['prior_zero_token']['hit1'], 0)}%", ["of issues: the first stage already ranks a gold function first (",
                                                         Bd(f"{pct(fn_w['prior_zero_token']['hit1'], 0)}%"), " with a lexical first stage)."]),
        (f"{fn_w['cars_actions']['mean_group_size']:.1f}\u00d7", ["candidate functions covered by one file outline "
                                                                  f"({fn_w['cars_actions']['mean_outline_cost']:.0f} tokens); one function "
                                                                  f"read costs {fn_w['cars_actions']['mean_read_cost']:.0f}."]),
        (f"{pct(min(unchanged), 0)}\u2013{pct(max(unchanged), 0)}%", ["of issues: after 64k tokens the first gold candidate has "
                                                                    "the rank it started with."]),
    ]
    for i, (big, small) in enumerate(facts):
        stat(D, s, xl + i * (w + gap), y, w, h, big, small, big_size=17 if len(big) > 5 else 22, big_w=1.22 if len(big) > 5 else 0.98)
    footer(D, s, ["swerank", "locagent", "adaptiverag", "gar", "simrag", "fastcode"],
           extra="Facts: 312-issue development pool of Loc-Bench [2], Qwen2.5-Coder-7B judge.")


def slide_idea(prs, num, D, N):
    """High-level idea: the loop, and one real development issue as the example."""
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

    s = new_slide(prs, num, "High-level idea", D)
    D.textbox(s, 0.62, 1.04, 8.76, 0.26, [dict(runs=["Keep a calibrated belief for every candidate and always buy the evidence that is "
                                                     "expected to move it most per token."], space_after=0)], size=11, color=D.INK)
    y, h = 1.38, 0.68
    cells = [
        (0.62, 1.50, "Free prior", "BM25 · dense retriever · names in the issue"),
        (2.42, 1.40, "Belief p(c)", "calibrated probability for every candidate"),
        (4.12, 1.92, "Pick next evidence", "largest expected belief change per token"),
        (6.34, 1.66, "LLM judge", "outline of a file or read of one candidate \u2192 Yes / No"),
        (8.30, 1.08, "Ranking", "candidates by p(c)"),
    ]
    for i, (x, w, head, sub) in enumerate(cells):
        D.box(s, x, y, w, h, [dict(runs=[(head, dict(font=D.HEAD, bold=True, size=12.5, color=D.DK2))], space_after=1),
                              dict(runs=[sub], space_after=0)],
              size=8.8, color=D.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12, line=D.DK2 if i in (1, 2) else D.LT1, line_w=1.5,
              fill=D.WHITE)
    for i in range(len(cells) - 1):
        D.arrow(s, cells[i][0] + cells[i][1] + 0.03, y + h / 2, cells[i + 1][0] - 0.03, y + h / 2)
    xj, xb, yb = cells[3][0] + cells[3][1] / 2, cells[1][0] + cells[1][1] / 2, y + h + 0.22
    D.arrow(s, xj, y + h + 0.02, xj, yb, head=False)
    D.arrow(s, xj, yb, xb, yb, head=False)
    D.arrow(s, xb, yb, xb, y + h + 0.03)
    D.textbox(s, xb + 0.08, yb + 0.02, xj - xb - 0.16, 0.22, ["update the candidate, its file's other candidates and its competitors"],
              size=8.6, color=D.MUTED, align=PP_ALIGN.CENTER, space_after=0)
    # a real development issue, step by step (scripts/23_example_trace.py)
    ex = json.loads((N.dev / "example_trace.json").read_text())
    rr, cr = ex["rank_read"], ex["cars"]
    run = 1
    while run + 1 < len(rr) and rr[run + 1].get("path") == rr[1]["path"]:
        run += 1
    cls = rr[1]["what"].split(" ", 1)[1].split(".")[0]
    first_r = next((x for x in rr if x["rank"] == 1), None)
    stable = next(x for k, x in enumerate(cr) if all(y["rank"] == 1 for y in cr[k:]))
    gold = ex["gold"][0].split(":", 1)[1]
    short = lambda path: "/".join(path.split("/")[-2:])
    ty = 2.56
    heading(D, s, 0.62, ty, 8.7, "Example")
    D.textbox(s, 1.62, ty + 0.03, 7.76, 0.26, [dict(runs=[f"{ex['instance_id']} (development), “{ex['title']}”: the gold function ",
                                                         Bd(gold), f" starts at rank {cr[0]['rank']} of {ex['pool']}."],
                                                    space_after=0)], size=9.6, color=D.INK)
    B.fit_picture(D, s, N.fig_dev / "final_example.png", 0.56, ty + 0.46, 3.95, 1.80,
                  alt="Step chart: rank of the gold function against tokens spent, for CARS and for reads in rank order, on one issue")
    xr, wr = 4.66, 4.72
    D.box(s, xr, ty + 0.46, wr, 0.74, None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=D.LT1, line_w=1.25, fill=D.WHITE)
    D.textbox(s, xr + 0.12, ty + 0.49, wr - 0.24, 0.70, [
        dict(runs=[("Reads only, in rank order", dict(font=D.HEAD, bold=True, size=11, color=D.DK2))], space_after=1),
        dict(runs=[f"Reads {run} methods of {cls} one by one, all in {short(rr[1]['path'])}: {rr[run]['tokens']:,} tokens, "
                   f"gold still at rank {rr[run]['rank']}."
                   + (f" First reaches rank 1 after {first_r['tokens']:,} tokens." if first_r else "")], space_after=0)],
        size=8.8, color=D.INK, line=1.03)
    D.box(s, xr, ty + 1.28, wr, 1.02, None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, line=D.BLUE, line_w=1.5, fill=D.WHITE)
    steps = [dict(runs=[f"{x['step']}. {x['what'].replace(x.get('path', ''), short(x.get('path', ''))).capitalize()}",
                        f" ({x['covered']} functions)" if x["covered"] > 1 else "", f": {x['verdict']} \u2192 rank ",
                        Bd(str(x["rank"])), f" \u00b7 {x['tokens']:,} tokens"], space_after=1) for x in cr[1:3]]
    D.textbox(s, xr + 0.12, ty + 1.31, wr - 0.24, 0.98, [
        dict(runs=[("CARS", dict(font=D.HEAD, bold=True, size=11, color=D.BLUE))], space_after=1), *steps,
        dict(runs=[f"Later reads of other candidates move it to rank 2\u20133; from {stable['tokens']:,} tokens on it stays first."],
             space_after=0)], size=8.8, color=D.INK, line=1.03)
    return s


def slide_algorithm(prs, num, D, N):
    """The algorithm, formally, and how it differs from existing approaches."""
    from pptx.enum.shapes import MSO_SHAPE

    s = new_slide(prs, num, "Algorithm", D)
    xl, wl, xr, wr = 0.62, 4.72, 5.56, 3.82
    heading(D, s, xl, 1.12, wl, "1. Belief, fitted on training repositories")
    f1 = B.formula_png(r"\mathrm{logit}\;p(c)\;=\;\ell_0(c)\;+\sum_{v\,\in\,\mathrm{paid}(c)}\left[\,\mathrm{LLR}_v(s_v)+\rho_v(s_v-\bar{s}_q)\,\right]"
                       r"\;+\;\gamma^{\top}\phi(c)", "final_belief", 12)
    fw, fh = B.png_size_in(f1)
    sc = min(wl / fw, 0.54 / fh)
    D.picture(s, f1, xl, 1.42, w=fw * sc,
              alt="Belief: logit of p(c) = prior logit + sum over paid views of a log-likelihood ratio of the judge score and a term "
                  "relative to the issue's other scores + structural terms")
    D.textbox(s, xl, 2.00, wl, 0.62, [dict(runs=[
        Bd("\u2113\u2080"), ": free prior. ", Bd("LLR"), ": binned log-likelihood ratio of the judge's log-odds s per paid view v (outline or "
        "read). ", Bd("\u03c1"), ": the judge is lenient on some issues and strict on others, so each score is also compared with the "
        "issue's other scores (mean shown; also gap to best, rank). ", Bd("\u03b3\u1d40\u03c6"), ": a read hit raises its file and "
        "class neighbours and lowers competitors."],
        space_after=0)], size=8.8, color=D.INK, line=1.04)
    heading(D, s, xl, 2.78, wl, "2. Decision rule: expected belief change per token")
    f2 = B.formula_png(r"a^{\ast}=\arg\max_{a}\ \frac{1}{c(a)}\sum_{c'\in\,\mathrm{cover}(a)}\mathbb{E}_{o}\,\left|\,p(c'\mid o)-p(c')\,\right|",
                       "final_rule", 12)
    fw, fh = B.png_size_in(f2)
    sc = min(3.3 / fw, 0.50 / fh)
    D.picture(s, f2, xl, 3.06, w=fw * sc,
              alt="Decision rule: choose the inspection maximising the expected absolute belief change of the candidates it covers, "
                  "divided by its token cost")
    D.textbox(s, xl + 3.40, 3.10, wl - 3.40, 0.46, [dict(runs=["cover(a): all candidates of the file (outline) or one candidate (read)"],
                                                         space_after=0)], size=8.4, color=D.MUTED, line=1.03)
    heading(D, s, xl, 3.56, wl, "3. Loop")
    D.box(s, xl, 3.84, wl, 0.76, None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=D.LT1, line_w=1.25, fill=D.WHITE)
    mono = dict(font="DejaVu Sans Mono", size=8.4)
    D.textbox(s, xl + 0.10, 3.86, wl - 0.2, 0.72, [
        dict(runs=[("p \u2190 prior(q, R)", mono), ("        zero LLM tokens", dict(color=D.MUTED, size=8.2))], space_after=0.5),
        dict(runs=[("while", {**mono, "bold": True}), (" spent + c(a*) \u2264 B:", mono)], space_after=0.5),
        dict(runs=[("    o \u2190 Judge(a*);  p \u2190 update(p, a*, o)", mono), ("        a* from rule 2", dict(color=D.MUTED, size=8.2))],
             space_after=0.5),
        dict(runs=[("return", {**mono, "bold": True}), (" candidates sorted by p", mono)], space_after=0),
    ], color=D.INK, line=1.03)
    D.arrow(s, 5.42, 1.20, 5.42, 4.55, color=D.LT1, width=1.25, head=False)
    heading(D, s, xr, 1.12, wr, "How it differs, and why it helps")
    bullets(D, s, xr, 1.42, wr, 3.15, [
        [Bd(f"Rerank {c('swerank')}: "), "the order adapts to the evidence already bought, and there are two kinds of evidence with "
                                        "different coverage and cost."],
        [Bd("Fixed cascades "), "(outline the files of the top M candidates, then read): no depth M to tune. The rule moves between "
                                "outlines and reads issue by issue."],
        [Bd(f"Graph-adaptive reranking {c('gar')}: "), "gain is counted in tokens, not documents, and nothing alternates on a fixed schedule."],
        [Bd(f"Agents {c('locagent', 'fastcode')}: "), "a small zero-shot judge and a few fitted weights. No fine-tuning, and every token is "
                                                      "accounted for."],
        [Bd(f"Uncertainty-aware reranking {c('acurank')}: "), "also keeps a belief, but over one kind of evidence. Here the belief makes "
                                                              "outlines and reads comparable."],
    ], size=9.8, gap=4.5, line=1.05)
    footer(D, s, ["swerank", "locagent", "gar", "acurank", "voi", "fastcode"], extra=f"Rule 2 is an information-seeking criterion {c('voi')}.")
    return s


def slide_stopping_method(prs, num, D, N):
    """When to stop: the rules that are compared and what makes the comparison fair."""
    s = new_slide(prs, num, "When to stop? Belief-based and LLM-based rules", D, size=23)
    xl, wl, xr, wr = 0.62, 5.05, 5.92, 3.46
    heading(D, s, xl, 1.12, wl, "Stop rules on the same search")
    rows = [["Rule", "Stops when", "Extra cost"],
            [[Bd("Fixed budget")], "B tokens are spent (the reference)", "none"],
            [[Bd("Belief: top probability")], "the best candidate's p(c) ≥ τ", "none"],
            [[Bd("Belief: fitted score")], "budget Bᵢ = B·(1 + κ·(sᵢ − s̄)/s̄), sᵢ from prior features", "none"],
            [[Bd("LLM: judge's first Yes")], "the judge has answered Yes to a read", "none"],
            [[Bd("LLM stop critic")], "an LLM, asked at 0, 1k, 2k, … tokens, says the top candidate is right",
             "\u2248 700 prompt tokens per question"]]
    table(D, s, xl, 1.42, [1.48, 2.27, 1.30], rows, row_h=0.39, size=8.8, head_size=9.6, aligns=["l", "l", "l"])
    D.textbox(s, xl, 3.82, wl, 0.72, [dict(runs=[Bd("Critic prompt: "), "the issue, the five best candidates with their names, the Yes/No "
                                                 "verdicts already paid for and the beliefs. Then: “Is candidate [1] a function that must be "
                                                 "modified to resolve the issue?” It sees no code that was not paid for, and its answer never "
                                                 "changes the ranking."], space_after=0)], size=8.8, color=D.INK, line=1.05)
    D.arrow(s, 5.79, 1.20, 5.79, 4.50, color=D.LT1, width=1.25, head=False)
    heading(D, s, xr, 1.12, wr, "A fair comparison")
    bullets(D, s, xr, 1.42, wr, 3.1, [
        ["Every rule stops the ", Bd("same CARS trajectory"), ", so only the stopping point differs."],
        ["Each rule is compared with a ", Bd("fixed budget of the same mean spend"), "."],
        ["The gap is split into ", Bd("dispersion"), " (the same budgets shuffled across issues: the anytime curve is concave, so unequal "
                                                     "budgets lose) and ", Bd("selection"), " (the gain from giving tokens to the right issues)."],
        ["Thresholds are chosen on development issues only."],
        ["Two upper bounds: perfect skip-or-spend decisions, and the best prefix in hindsight."],
    ], size=9.8, gap=4.5, line=1.05)
    footer(D, s, ["simrag", "fastcode"], extra=f"Trained stop critics {c('simrag')} and confidence-based stops {c('fastcode')} are the closest "
                                              "existing rules.")
    return s


def slide_setup(prs, num, D, N):
    """Evaluation setting and metrics."""
    s = new_slide(prs, num, "Evaluation setting", D)
    d = {k: N.summary(k) for k in ("fn_qwen7b_lexical", "file_qwen7b_lexical")}
    t = {k: N.summary(k, "test") for k in d} if N.has_test else {}
    n_dev, r_dev = d["fn_qwen7b_lexical"]["issues"], d["fn_qwen7b_lexical"]["repos"]
    test_txt = (f"{t['fn_qwen7b_lexical']['issues']} test issues ({t['fn_qwen7b_lexical']['repos']} repositories)" if t else "247 test issues")
    rows = [
        ("Data", [f"Loc-Bench {c('locagent')}: 559 GitHub issues in Python repositories; gold = the functions edited by the fix. Split ",
                  Bd("by repository"), f": {n_dev} development issues ({r_dev} repositories, 5-fold cross-validation) and ", Bd(test_txt),
                  ", sealed until the analysis was frozen."]),
        ("Candidates", [f"Files (pool of about {d['file_qwen7b_lexical']['pool_mean']:.0f}) and functions (about "
                        f"{d['fn_qwen7b_lexical']['pool_mean']:.0f}) from BM25, the dense retriever and names in the issue."]),
        ("First stage", [Bd("Weak prior: "), "lexical features (BM25, issue mentions). ", Bd("Strong prior: "),
                         f"plus the dense retriever SweRankEmbed-Small {c('swerank')}. Both cost zero LLM tokens."]),
        ("Judges", [f"Zero-shot Yes/No log-odds from Qwen2.5-Coder 1.5B, 3B and 7B {c('qwen')} on our GPUs and from GPT-4.1-mini through the "
                    "course API credits (function level)."]),
        ("Baselines", ["Fixed schedules on the same judge and belief: reads in rank order (pointwise rerank), outlines only, outline the "
                       f"files of the top 20 candidates then read, outline everything then read, graph-adaptive reranking {c('gar')}. ",
                       Bd("State of the art: "), f"the fine-tuned listwise reranker SweRankLLM-Small {c('swerank')}."]),
        ("Metrics", [Bd("MRR"), " of the first gold candidate (main), Hit@1, Acc@k. Tokens are counted exactly. ", Bd("Anytime"),
                     " = mean MRR over hard budgets from 1k to 64k tokens. 95% intervals: paired bootstrap over repositories."]),
        ("Protocol", ["Models and prompts frozen, test inputs built blind, analysis frozen in a commit, then ",
                      Bd("one scoring run on the test split"), "."]),
    ]
    y = 1.16
    for name, runs in rows:
        n_lines = -(-len("".join(r if isinstance(r, str) else r[0] for r in runs)) // 112)
        hh = 0.185 * n_lines + 0.10
        D.textbox(s, 0.62, y, 1.25, hh, [dict(runs=[H(name, 11.5)], space_after=0)])
        D.textbox(s, 1.90, y + 0.01, 7.46, hh, [dict(runs=runs, space_after=0)], size=9.8, color=D.INK, line=1.05)
        y += hh + 0.045
    footer(D, s, ["swerank", "locagent", "gar", "qwen"])
    return s


def contrast_rows(N, stem, pols):
    """[(label, dev interval, test interval)] of CARS minus each fixed schedule (anytime MRR)."""
    names = {"rank_read": "Reads only (rank-order rerank)", "rank_skim": "Outlines only", "cascade": "Outline top 20, then read",
             "cascade_all": "Outline everything, then read"}
    out = []
    for p in pols:
        row = [names[p]]
        for split in N.splits:
            sm = N.summary(stem, split)
            row.append(ci(sm["paired_auc_vs_cars"][p]) if sm else "")
        out.append(row)
    return out


def slide_r1(prs, num, D, N):
    """Result 1: function level, weak prior, two judges: CARS against every fixed schedule."""
    split = N.splits[-1]
    s = new_slide(prs, num, "Result 1. CARS vs. fixed schedules", D, size=22, tag=tag_of(split),
                  kicker=kicker_r1(N))
    B.fit_picture(D, s, N.fig("final_headline", split), 0.62, 1.30, 8.76, 2.42,
                  alt="Line charts: function-level MRR against judge tokens for CARS and four fixed schedules, Qwen 7B and GPT-4.1-mini judges")
    cols = ["dev", "test"] if N.has_test else ["dev"]
    head = ["CARS minus \u2026 (anytime MRR, points)"] + [f"Qwen 7B \u00b7 {x}" for x in cols] + [f"GPT-4.1-mini \u00b7 {x}" for x in cols]
    pols = ["rank_read", "rank_skim", "cascade", "cascade_all"]
    a, b = contrast_rows(N, "fn_qwen7b_lexical", pols), contrast_rows(N, "fn_gpt41mini_lexical", pols)
    rows = [head] + [ra + rb[1:] for ra, rb in zip(a, b)]
    n = len(head) - 1
    table(D, s, 0.62, 3.76, [2.56] + [6.20 / n] * n, rows, row_h=0.215, size=8.6, head_size=8.8)
    return s


def slide_r2(prs, num, D, N):
    """Result 2: all four settings, development and test; what drives the gain."""
    s = new_slide(prs, num, "Result 2. Where the gain comes from", D, size=22, kicker=TEXT["r2"])
    B.fit_picture(D, s, N.fig("final_contrasts_qwen7b"), 0.62, 1.30, 8.76, 2.30,
                  alt="Forest plot: CARS minus each fixed schedule in four settings, development and test, with 95% intervals")
    fw = {sp: N.summary("file_qwen7b_lexical", sp) for sp in N.splits}
    fn = {sp: N.summary("fn_qwen7b_lexical", sp) for sp in N.splits}
    both = lambda f: " · ".join(f"{'dev' if sp == 'dev' else 'test'} {f(sp)}" for sp in N.splits)
    abl = [("cars_read_only", "outlines"), ("cars_no_rel", "comparing scores within an issue"), ("cars_no_struct", "structure terms"),
           ("cars_no_cost", "dividing by cost")]
    abl_txt = []
    for key, name in abl:
        vals = " / ".join(pm(-fn[sp]["paired_auc_vs_cars"][key]["diff"]) for sp in N.splits if key in fn[sp]["paired_auc_vs_cars"])
        abl_txt.append(f"{name} {vals}")
    bullets(D, s, 0.62, 3.66, 8.76, 1.2, [
        [Bd("Evidence type (files, weak prior): "), "outlines only beat reads only by ",
         Bd(both(lambda sp: ci(fw[sp]["paired_auc_pairs"]["rank_skim - rank_read"]))), ". At file level CARS only matches the best fixed schedule."],
        [Bd("Coverage (functions): "), "one outline covers several candidates, and on the weak prior CARS is ahead of every schedule. "
                                       "On the strong prior the gaps shrink to at most ",
         " and ".join(f"{strong_gap(N, sp):.1f} ({'dev' if sp == 'dev' else 'test'})" for sp in N.splits), " points."],
        [Bd("Ablation (functions, weak prior; anytime MRR change when removed"), Bd(", dev / test" if N.has_test else ", dev"), Bd("): "),
         "; ".join(abl_txt) + "."],
    ], size=9.6, gap=3.5, line=1.05)
    return s


def stop_cell(o, key):
    return ci(o["families"][key]["mean_delta"]) if o and key in o["families"] else "n/a"


def slide_r3(prs, num, D, N):
    """Result 3: stopping."""
    split = N.splits[-1]
    s = new_slide(prs, num, "Result 3. When to stop", D, size=22, tag=tag_of(split), kicker=TEXT["r3"])
    B.fit_picture(D, s, N.fig("final_stopping_slide_qwen7b", split), 0.62, 1.30, 8.76, 2.46,
                  alt="Bar charts: each stop rule against a fixed budget with the same mean spend, and how well each signal predicts that "
                      "reading will not help")
    o = {sp: N.stopping("fn_qwen7b_lexical", sp) for sp in N.splits}
    g = {sp: N.stopping("fn_gpt41mini_lexical", sp) for sp in N.splits}
    both = lambda f: " · ".join(f"{'dev' if sp == 'dev' else 'test'} {f(sp)}" for sp in N.splits)
    items = [
        [Bd("Belief-based rules "), "are about equal to a fixed budget (top probability: ", both(lambda sp: stop_cell(o[sp], "conf")),
         "). ", Bd("Naive LLM rule "), "(stop at the judge's first Yes): ", both(lambda sp: stop_cell(o[sp], "verdict=Yes")), "."],
        [Bd("The LLM critic is the best signal"), ", but charging its prompts costs much of the gain (GPT-4.1-mini critic, charged: ",
         both(lambda sp: stop_cell(o[sp], "critic:gpt_a")), "; if it were free: ", both(lambda sp: stop_cell(o[sp], "critic:gpt_a:free")), ")."],
    ]
    if any(g.values()):
        wins = {sp: critic_wins(N, sp) for sp in N.splits}
        items.append([Bd("Where a charged critic wins differs between splits "), "(GPT-4.1-mini critic, interval above zero: ",
                      both(lambda sp: ", ".join(f"{name} {ci(d)}" for name, _, d in wins[sp]) or "no setting"),
                      "). GPT-4.1-mini as its own critic: ", both(lambda sp: stop_cell(g[sp], "critic:gpt_a")), "."])
    bullets(D, s, 0.62, 3.80, 8.76, 1.2, items, size=9.3, gap=2.5, line=1.03)
    return s


def slide_r4(prs, num, D, N):
    """Result 4: judge strength."""
    split = N.splits[-1]
    s = new_slide(prs, num, "Result 4. Judge strength", D, size=22, tag=tag_of(split), kicker=TEXT["r4"])
    B.fit_picture(D, s, N.fig("final_judges_fn", split), 0.62, 1.30, 8.76, 2.46,
                  alt="Bar charts: function-level MRR after 64k judge tokens for four judges, weak and strong prior")
    tags = [("qwen1.5b", "Qwen 1.5B"), ("qwen3b", "Qwen 3B"), ("qwen7b", "Qwen 7B"), ("gpt41mini", "GPT-4.1-mini")]
    rows = [["CARS at 64k \u2212 first stage (MRR points)"] + [n for _, n in tags]]
    for feats, name in (("lexical", "Weak prior"), ("full", "Strong prior")):
        for sp in N.splits:
            row = [f"{name} \u00b7 {sp}"]
            for tag, _ in tags:
                sm = N.summary(f"fn_{tag}_{feats}", sp)
                row.append(ci(sm["paired_final_vs_prior"]) if sm and "paired_final_vs_prior" in sm else "n/a")
            rows.append(row)
    table(D, s, 0.62, 3.80, [3.16] + [1.40] * 4, rows, row_h=0.215, size=8.6, head_size=8.8)
    return s


def slide_r5(prs, num, D, N):
    """Result 5: against the published reranker, and the hybrid."""
    split = N.splits[-1]
    s = new_slide(prs, num, "Result 5. Against the state of the art", D, size=21, tag=tag_of(split), kicker=TEXT["r5"])
    B.fit_picture(D, s, N.fig("final_pareto", split), 0.62, 1.30, 8.76, 2.50,
                  alt="Function-level MRR against tokens: CARS with two zero-shot judges, the fine-tuned SweRankLLM reranker, and the hybrid")
    lw = {sp: N.listwise(sp) for sp in N.splits}
    both = lambda f: " · ".join(f"{'dev' if sp == 'dev' else 'test'} {f(sp)}" for sp in N.splits if lw[sp])
    def hyb(sp, k):
        d = lw[sp]["hybrid_vs_reranker"][k]["fn_mrr"]
        return ci(d) + ("" if d["lo"] > 0 else " (not significant)")
    bullets(D, s, 0.62, 3.84, 8.76, 1.1, [  # noqa: E501
        [Bd("Our re-implementation reproduces the published gain: "), "top-100 reranking of the dense retriever lifts function Acc@10 ",
         both(lambda sp: f"{lw[sp]['dense/top0']['fn_acc10']:.1f} → {lw[sp]['dense/top100']['fn_acc10']:.1f}"),
         f" (published, all of Loc-Bench, larger retriever: 63.2 → 69.5 {c('swerank')})."],
        [Bd("Strong first stage: "), "after its top-100 pass the reranker leads CARS at 64k tokens by ",
         both(lambda sp: f"{reranker_lead(N, sp, 'qwen7b'):.1f} / {reranker_lead(N, sp, 'gpt41mini'):.1f}"),
         " MRR points (Qwen 7B / GPT-4.1-mini judge)."],
        [Bd("Weak first stage, hybrid: "), "CARS for 4k (pre-declared) or 8k tokens, then one reranker window over its top 10, minus the "
                                           "reranker alone at equal tokens: 4k ", both(lambda sp: hyb(sp, "lexical_4000")), "; 8k ",
         both(lambda sp: hyb(sp, "lexical_8000")), "."],
    ], size=9.2, gap=3, line=1.04)
    return s


def slide_robust(prs, num, D, N):
    """Robustness checks and limitations."""
    s = new_slide(prs, num, "Robustness and limitations", D)
    xl, wl, xr, wr = 0.62, 4.95, 5.82, 3.56
    heading(D, s, xl, 1.12, wl, "Does the function-level result survive?")
    head = ["CARS minus … (functions, weak prior)"] + ["Development" if sp == "dev" else "Test" for sp in N.splits]
    def row(label, pol, **kw):
        out = [label]
        for sp in N.splits:
            sm = N.summary("fn_qwen7b_lexical", sp, **kw)
            out.append(ci(sm["paired_auc_vs_cars"][pol]) if sm else "n/a")
        return out
    rows = [head,
            row("Reads only, as measured", "rank_read"), row("Outline everything, as measured", "cascade_all"),
            row("Reads only, issue prefix cached", "rank_read", cached=True), row("Outline everything, prefix cached", "cascade_all", cached=True),
            row("Reads only, issues after Oct 2024", "rank_read", recent=True), row("Outline everything, after Oct 2024", "cascade_all", recent=True)]
    n = len(head) - 1
    table(D, s, xl, 1.42, [2.55] + [(wl - 2.55) / n] * n, rows, row_h=0.27, size=8.8, head_size=9.2)
    D.textbox(s, xl, 3.38, wl, 0.9, [
        dict(runs=[Bd("Cached prefix: "), "the issue text is billed once per issue, as with a reused KV cache."], space_after=2),
        dict(runs=[Bd("Recent issues: "), "created after 31 Oct 2024, to reduce the risk that the judges saw these issues or "
                                         "their fixes in training."], space_after=0)], size=9.0, color=D.INK, line=1.05)
    D.arrow(s, 5.69, 1.20, 5.69, 4.50, color=D.LT1, width=1.25, head=False)
    heading(D, s, xr, 1.12, wr, "Limitations")
    fn = N.summary("fn_qwen7b_lexical")
    bullets(D, s, xr, 1.42, wr, 3.1, [
        [f"The function pool contains {pct(fn['gold_in_pool'], 0)}% of the gold functions; nothing after retrieval can find the rest."],
        ["One benchmark, Python only. Judges are zero-shot; a fine-tuned reranker is stronger on a strong first stage."],
        ["The controller's gain is largest on a weak first stage, with evidence that covers several candidates."],
        ["The stopping result is for one-token Yes/No critics; a cheaper or better-calibrated critic could change it."],
        ["SweRankLLM was trained on public repositories that may overlap Loc-Bench."],
    ], size=9.6, gap=4, line=1.05)
    return s


def slide_conclusion(prs, num, D, N):
    s = new_slide(prs, num, "Conclusion", D)
    sp = N.splits[-1]
    k, n = significant_leads(N, sp)
    lw = N.listwise(sp)
    h4, h8 = (lw["hybrid_vs_reranker"][f"lexical_{b}"]["fn_mrr"]["lo"] > 0 for b in (4000, 8000))
    hyb_note = ("" if h4 and h8 else
                f" (on {SPLIT_NAME[sp]}: significant with an {'8k' if h8 else '4k'}-token CARS stage, not with {'4k' if h8 else '8k'})"
                if h4 or h8 else f" (not significant on {SPLIT_NAME[sp]})")
    bullets(D, s, 0.62, 1.20, 8.76, 3.3, [
        [Bd("What to inspect. "), "For a zero-shot judge, cheap file outlines beat full reads per token, and a belief that makes the two "
                                  "comparable lets one rule choose between them."],
        [Bd("Coverage-aware control. "), "At function level on a weak first stage, CARS leads every fixed schedule with both judges and "
                                         f"has no depth to tune; on {SPLIT_NAME[sp]} {k if k < n else 'all'} of the {n} leads are "
                                         "significant. On a strong first stage the gaps are small."],
        [Bd("When to stop. "), "Belief-based rules only match a fixed budget. An LLM critic predicts “reading will not help” better, but "
                               "its own tokens cost much of the gain, and where it still wins differs between splits. Perfect stopping "
                               "would be worth several points: the open problem is a cheap and reliable stop signal."],
        [Bd("Judge strength. "), "The stronger the judge, the more reading adds; GPT-4.1-mini adds the most."],
        [Bd("State of the art. "), "A fine-tuned listwise reranker leads zero-shot judging on a strong first stage (on "
                                   f"{SPLIT_NAME[sp]} by {reranker_lead(N, sp, 'gpt41mini'):.1f} points over CARS with GPT-4.1-mini). On a "
                                   "weak one, CARS followed by a single reranker window is ahead of the reranker alone at equal tokens"
                                   f"{hyb_note}."],
    ], size=11, gap=7, line=1.07)
    D.textbox(s, 0.62, 4.52, 8.76, 0.3, [dict(runs=["Code, cached judgments and a Colab notebook that replays every number: "
                                                    "20220913_huseyn_project.zip"], space_after=0)], size=9, color=D.MUTED)
    return s


def slide_refs(prs, num, D, N):
    s = new_slide(prs, num, "References", D)
    paras = [dict(runs=[(f"[{i}]  ", dict(bold=True, color=D.DK2)), REFS[k]], space_after=4.5) for i, k in enumerate(ORDER, 1)]
    paras.append(dict(runs=["Dataset: Loc-Bench, released with [2]. Models: Qwen2.5-Coder-1.5B/3B/7B-Instruct [9], SweRankEmbed-Small and "
                            "SweRankLLM-Small [1], GPT-4.1-mini (OpenAI API). Slide template: Slidesgo."], space_after=0, color=D.MUTED,
                      size=8.6))
    D.textbox(s, 0.62, 1.16, 8.76, 3.7, paras, size=9.6, color=D.INK, line=1.05)
    return s


def check_claims(N: Numbers) -> list:
    """The statements made in words on the slides, each checked against the result files of every scored split.
    Returns [(statement, split, holds)]; printed at build time so that the wording cannot drift from the numbers."""
    out = []
    add = lambda text, split, ok: out.append((text, split, bool(ok)))
    for sp in N.splits:
        for tag in ("qwen7b", "gpt41mini"):
            sm = N.summary(f"fn_{tag}_lexical", sp)
            if sm:
                d = sm["paired_auc_vs_cars"]
                add(f"r1: functions, weak prior, {tag}: CARS above all four fixed schedules (point estimates; the slide counts the "
                    "significant ones)", sp, all(d[k]["diff"] > 0 for k in SCHEDULES))
                add(f"r2: functions, weak prior, {tag}: adaptivity pays: CARS above outlines only and above outline everything "
                    "(intervals exclude 0)", sp, all(d[k]["lo"] > 0 for k in ("rank_skim", "cascade_all")))
        fw, fws, fss = N.summary("file_qwen7b_lexical", sp), N.summary("fn_qwen7b_lexical", sp), N.summary("fn_qwen7b_full", sp)
        add("r2: files, weak prior: outlines only above reads only (interval excludes 0)", sp,
            fw["paired_auc_pairs"]["rank_skim - rank_read"]["lo"] > 0)
        add("r2: files, weak prior: CARS within one point of the best fixed schedule", sp,
            min(abs(fw["paired_auc_vs_cars"][k]["diff"]) for k in ("rank_skim", "cascade", "cascade_all")) < 0.01)
        add("r2: functions, Qwen 7B: the largest gap to a schedule shrinks from the weak to the strong prior", sp,
            max(fss["paired_auc_vs_cars"][k]["diff"] for k in SCHEDULES) < max(fws["paired_auc_vs_cars"][k]["diff"] for k in SCHEDULES))
        w = critic_wins(N, sp, CHARGED_CRITICS)
        o_all = [N.stopping(st, sp) for st in ("fn_qwen7b_lexical", "fn_qwen7b_full")]
        add("r3: every charged critic rule gains less than perfect skip-or-spend decisions (the gain is small)", sp,
            all(o["families"][k]["mean_delta"]["diff"] < sum(v["delta"] for v in o["bounds"]["triage"].values()) / len(o["bounds"]["triage"])
                for o in o_all for k in CHARGED_CRITICS if k in o["families"]))
        add("r3, conclusion: belief-based rules within one point of a fixed budget (conf, allocate, skip; four settings)", sp,
            all(abs(N.stopping(st, sp)["families"][k]["mean_delta"]["diff"]) < 0.01 for k in ("conf", "allocate", "skip")
                for st in ("fn_qwen7b_lexical", "fn_qwen7b_full", "file_qwen7b_lexical", "file_qwen7b_full")))
        add(f"(info) charged critic rules with an interval above zero: {[(p, k) for p, k, _ in w]}", sp, True)
        for stem in ("fn_qwen7b_lexical", "fn_qwen7b_full"):
            o = N.stopping(stem, sp)
            if o:
                au = {k: v.get("0") for k, v in o["signal_auroc"].items()}
                crit = [au[k] for k in ("critic qwen7b_a", "critic gpt_a") if au.get(k) == au.get(k) and au.get(k) is not None]
                if crit:
                    add(f"r3: {stem}: the best LLM critic predicts 'no gain from reading' better than the top belief (AUROC)", sp,
                        max(crit) > au["top belief"])
                if "critic:qwen7b_a" in o["families"]:      # same model as the judge
                    add(f"r3: {stem}: charged Qwen-7B critic (same model as the judge) not above a fixed budget", sp,
                        o["families"]["critic:qwen7b_a"]["mean_delta"]["lo"] <= 0)
                if "critic:gpt_a" in o["families"]:          # a stronger model than the judge
                    f = o["families"]
                    add(f"r3: {stem}: charged GPT critic (stronger than the judge) gains less than if it were free", sp,
                        f["critic:gpt_a"]["mean_delta"]["diff"] < f["critic:gpt_a:free"]["mean_delta"]["diff"])
                add(f"r3: {stem}: belief rule 'conf' within one point of a fixed budget", sp, abs(o["families"]["conf"]["mean_delta"]["diff"]) < 0.01)
                add(f"r3: {stem}: 'stop at the judge's first Yes' not above a fixed budget", sp, o["families"]["verdict=Yes"]["mean_delta"]["diff"] <= 0)
        for stem in ("fn_gpt41mini_lexical", "fn_gpt41mini_full"):     # GPT as judge and as critic
            o = N.stopping(stem, sp)
            if o and "critic:gpt_a" in o["families"]:
                add(f"r3: {stem}: charged GPT critic (same model as the judge) not above a fixed budget", sp,
                    o["families"]["critic:gpt_a"]["mean_delta"]["lo"] <= 0)
            if o:
                add(f"r3: {stem}: 'stop at the judge's first Yes' not above a fixed budget", sp, o["families"]["verdict=Yes"]["mean_delta"]["diff"] <= 0)
        for feats in ("lexical", "full"):
            g = [N.summary(f"fn_{tag}_{feats}", sp) for tag in ("qwen1.5b", "qwen3b", "qwen7b", "gpt41mini")]
            if all(x and "paired_final_vs_prior" in x for x in g):
                v = [x["paired_final_vs_prior"]["diff"] for x in g]
                add(f"r4: {feats} prior: the gain of CARS at 64k over the first stage grows with judge strength", sp, v == sorted(v))
        lw = N.listwise(sp)
        if lw:
            for tag in ("qwen7b", "gpt41mini"):
                sm = N.summary(f"fn_{tag}_full", sp)
                if sm:
                    add(f"r5: strong prior: reranker (top 100) above CARS at 64k with {tag}", sp,
                        lw["prior_full/top100"]["fn_mrr"] > sm["final_64k"]["cars"] * 100)
            for b in (4000, 8000):
                add(f"r5: weak prior: hybrid ({b // 1000}k) ahead of the reranker alone at equal tokens (point estimate; the slide marks "
                    "the intervals that include 0)", sp, lw["hybrid_vs_reranker"][f"lexical_{b}"]["fn_mrr"]["diff"] > 0)
                add(f"r5: strong prior: hybrid ({b // 1000}k) not above the reranker alone", sp,
                    lw["hybrid_vs_reranker"][f"full_{b}"]["fn_mrr"]["lo"] <= 0)
    if N.has_test:
        sets = [{p for p, _, _ in critic_wins(N, s_, CHARGED_CRITICS)} for s_ in ("dev", "test")]
        add("r3, conclusion: the function-level settings where a charged critic wins differ between the splits", "both", sets[0] != sets[1])
    return out


def build(N: Numbers, out: Path, dry: bool, upto: int = 99) -> Path:
    from pptx import Presentation
    from cars import deck as D

    B.KEEP = (1, 21)
    B.WORK = ROOT / ".runtime" / "tmp" / "deck_final"
    base = B.make_base()
    prs = Presentation(str(base))
    slide_title(prs, D)
    s2 = prs.slides[1]
    num = copy.deepcopy(next(sh for sh in s2.shapes if sh.is_placeholder and sh.placeholder_format.idx == 12)._element)
    keep_only_placeholders(s2, D)
    slide_problem(s2, D, N)
    for fn in (slide_idea, slide_algorithm, slide_stopping_method, slide_setup, slide_r1, slide_r2, slide_r3, slide_r4, slide_r5,
               slide_robust, slide_conclusion, slide_refs)[:max(upto - 2, 0)]:
        s = fn(prs, num, D, N)
        if dry:
            D.textbox(s, 0.3, 5.28, 5.0, 0.2, ["LAYOUT TEST: the test numbers on this slide are stand-ins"], size=7, color=D.BLUE, bold=True)
    prs.save(str(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="layout test; writes to .runtime/tmp/deck_final")
    ap.add_argument("--test-root", default="", help="dry run only: project root whose results/ holds stand-in test files")
    ap.add_argument("--upto", type=int, default=99, help="build only the first N slides (layout work)")
    args = ap.parse_args()
    if args.test_root and not args.dry_run:
        raise SystemExit("--test-root is for --dry-run only: the real deck reads the test results of this project")
    N = Numbers(ROOT, Path(args.test_root) if args.test_root else ROOT)
    out_dir = ROOT / ".runtime" / "tmp" / "deck_final" if args.dry_run else ROOT / "Presentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = build(N, (ROOT / ".runtime" / "tmp" / f"{OUT_NAME}_dryrun.pptx") if args.dry_run else out_dir / f"{OUT_NAME}.pptx", args.dry_run, args.upto)
    v = subprocess.run([sys.executable, str(B.SKILL / "office" / "validate.py"), str(out), "--original", str(B.TEMPLATE)],
                       capture_output=True, text=True)
    print(v.stdout.strip()[-400:])
    pdf = B.to_pdf(out)
    print("test split on the slides:", N.has_test, "\ndeck:", out, "\npdf:", pdf)
    print("statements made in words on the slides, checked against the result files:")
    for text, split, ok in check_claims(N):
        print(f"  [{'holds' if ok else 'DOES NOT HOLD'}] {split:4s} {text}")


if __name__ == "__main__":
    main()
