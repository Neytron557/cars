"""Build the 4-page project-draft deck from the Slidesgo template.

Step 1 (structure): unpack the template, keep four of its slides, drop the rest.
Step 2 (content):   fill those slides with python-pptx (text, figures, diagram).
Step 3 (QA):        validate and convert to PDF with LibreOffice.

  python3 scripts/08_build_deck.py --stem qwen7b_yesno_full
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("CARS_ROOT", "/workspace"))
TEMPLATE = ROOT / "Presentation" / "Elegant Bachelor Thesis Template _ by Slidesgo.pptx"
WORK = ROOT / ".runtime" / "tmp" / "deck"
SKILL = ROOT / "tools" / "pptx_skill" / "scripts"
SOFFICE = ROOT / "tools" / "libreoffice" / "opt" / "libreoffice26.2" / "program" / "soffice"
FIG = ROOT / "figures"
OUT_NAME = "20220913_huseyn_draft"
KEEP = (1, 21, 14, 24)  # template slides reused for pages 1-4


def make_base() -> Path:
    """Template -> a 4-slide deck that still carries the template's own slides."""
    if WORK.exists():
        shutil.rmtree(WORK)
    un = WORK / "unpacked"
    un.mkdir(parents=True)
    with zipfile.ZipFile(TEMPLATE) as z:
        z.extractall(un)
    rels = (un / "ppt" / "_rels" / "presentation.xml.rels").read_text(encoding="utf-8")
    rid_of = {}
    for m in re.finditer(r"<Relationship\b[^>]*>", rels):
        tag = m.group(0)
        t = re.search(r'Target="slides/slide(\d+)\.xml"', tag)
        if t:
            rid_of[int(t.group(1))] = re.search(r'Id="([^"]+)"', tag).group(1)
    pres_path = un / "ppt" / "presentation.xml"
    pres = pres_path.read_text(encoding="utf-8")
    lst = re.search(r"<p:sldIdLst>(.*?)</p:sldIdLst>", pres, flags=re.S)
    items = {re.search(r'r:id="([^"]+)"', it).group(1): it for it in re.findall(r"<p:sldId\b[^>]*/>", lst.group(1))}
    new = "".join(items[rid_of[n]] for n in KEEP)
    pres_path.write_text(pres[: lst.start(1)] + new + pres[lst.end(1):], encoding="utf-8")
    subprocess.run([sys.executable, str(SKILL / "clean.py"), str(un)], check=True, capture_output=True)
    base = WORK / "base.pptx"
    with zipfile.ZipFile(base, "w", zipfile.ZIP_DEFLATED) as z:
        ct = un / "[Content_Types].xml"
        z.write(ct, "[Content_Types].xml")
        for p in sorted(un.rglob("*")):
            if p.is_file() and p != ct:
                z.write(p, p.relative_to(un).as_posix())
    return base


def to_pdf(pptx: Path) -> Path:
    """PPTX -> PDF with the portable LibreOffice (page images: pdftoppm on the host)."""
    subprocess.run([str(SOFFICE), f"-env:UserInstallation=file://{ROOT}/.runtime/lo_profile", "--headless",
                    "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)], check=True, capture_output=True)
    return pptx.with_suffix(".pdf")


# ------------------------------------------------------------------ content
TEAM = [("", "Huseyn Ismayilov"), ("", "Seongjae Lee"), ("", "Jinjae Lee")]   # student IDs left out of the public repository
TITLE_1, TITLE_2 = "Coverage-Aware Repository Search", "under a Token Budget"
COURSE = "AIC.30300 Introduction to Large Language Models  ·  Project Draft  ·  Team 7"
REFS = {
    "swerank": "R. G. Reddy et al., “SWERank: Software Issue Localization with Code Ranking”, International Conference on Learning Representations (ICLR), 2026.",
    "locagent": "Z. Chen et al., “LocAgent: Graph-Guided LLM Agents for Code Localization”, Annual Meeting of the Association for Computational Linguistics (ACL), 2025.",
    "adaptiverag": "S. Jeong et al., “Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity”, Conference of the North American Chapter of the Association for Computational Linguistics (NAACL), 2024.",
    "gar": "S. MacAvaney et al., “Adaptive Re-Ranking with a Corpus Graph”, ACM International Conference on Information and Knowledge Management (CIKM), 2022.",
    "voi": "D. V. Lindley, “On a Measure of the Information Provided by an Experiment”, The Annals of Mathematical Statistics, 1956.",
    "fastcode": "Z. Li et al., “FastCode: Fast and Cost-Efficient Code Understanding and Reasoning”, arXiv preprint (not peer-reviewed), 2026.",
}
NB = " "


def formula_png(tex: str, name: str, size: float = 13, color: str = "#3F3F42") -> Path:
    """Typeset one formula with matplotlib mathtext on a transparent background."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=color, math_fontfamily="cm")
    out = WORK / f"{name}.png"
    fig.savefig(out, dpi=400, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def png_size_in(path, dpi=400):
    from PIL import Image

    with Image.open(path) as im:
        return im.size[0] / dpi, im.size[1] / dpi


def fit_picture(D, slide, path, x, y, w, h, alt=None):
    """Place a picture inside the box (x, y, w, h), keeping its aspect ratio."""
    from PIL import Image

    with Image.open(path) as im:
        ar = im.size[0] / im.size[1]
    if w / h > ar:
        pw, ph = h * ar, h
    else:
        pw, ph = w, w / ar
    return D.picture(slide, path, x + (w - pw) / 2, y + (h - ph) / 2, w=pw, alt=alt)


def slide_title(prs):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from cars import deck as D

    s = prs.slides[0]
    title, sub = D.by_id(s, 285), D.by_id(s, 286)
    D.place(title, 0.75, 1.36, 8.5, 1.40)
    title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    D.write(title.text_frame, [[(TITLE_1, dict(color=D.DK1))], [(TITLE_2, dict(color=D.DK2))]],
            size=33, font=D.HEAD, align=PP_ALIGN.CENTER, space_after=0, line=1.05)
    D.place(D.by_id(s, 288), 1.75, 1.24)   # decorative lines bracket the title
    D.place(D.by_id(s, 287), 1.75, 2.88)
    D.place(sub, 1.0, 3.00, 8.0, 0.38)
    D.write(sub.text_frame, [COURSE], size=12.5, align=PP_ALIGN.CENTER, space_after=0)
    D.place(D.by_id(s, 289), 0.98, 3.06)   # stars flank the course line
    D.place(D.by_id(s, 290), 8.76, 3.06)
    xs, w = (1.03, 3.81, 6.60), 2.38
    for (sid, name), x in zip(TEAM, xs):
        D.box(s, x, 3.82, w, 0.44, [name], size=15, font=D.HEAD, bold=True, color=D.DK2)
        D.textbox(s, x, 4.30, w, 0.34, [sid], size=13, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def slide_problem(prs):
    from cars import deck as D

    s = prs.slides[1]
    D.set_title(s, "Problem statement", size=26)
    for sid in (617, 618, 619, 620, 621, 623, 624):
        D.delete(D.by_id(s, sid))
    D.place(D.by_id(s, 625), 4.70, 1.22, 0.0, 3.12)
    H = dict(font=D.HEAD, bold=True, color=D.DK2, size=12.5)
    body = [
        dict(runs=[("Task", H)], space_after=1),
        dict(runs=["Given a repository snapshot R = {f\u2081, \u2026, f\u2099} of files (or functions) and an issue q, rank "
                   f"the candidates so that the hidden set G{NB}\u2286{NB}R that must change comes first."], space_after=6),
        dict(runs=[("Evidence costs tokens", H)], space_after=1),
        dict(runs=["An inspection a asks a small code LLM whether what it is shown must change, at a cost of c(a) "
                   f"tokens. Choose inspections adaptively to maximise ranking quality subject to \u03a3{NB}c(a){NB}\u2264{NB}B."],
             space_after=6),
        dict(runs=[("Limits of existing methods", H)], space_after=2),
        dict(runs=[("Retrieve-then-rerank [1]", dict(bold=True)), " reads in retrieval order, blind to file cost, "
                   "redundancy among top hits and earlier evidence."], bullet=True, space_after=3),
        dict(runs=[("Graph-guided agents [2]", dict(bold=True)), " adapt, but through long multi-step LLM runs with "
                   "no explicit cost objective."], bullet=True, space_after=3),
        dict(runs=[("Adaptive retrieval", dict(bold=True)), " decides once per query [3], or follows a fixed graph "
                   "schedule that counts documents, not tokens [4]."], bullet=True, space_after=0),
    ]
    D.textbox(s, 4.93, 1.17, 4.30, 3.20, body, size=10, color=D.INK, line=1.04)
    fit_picture(D, s, FIG / "p2_gold_depth.png", 0.80, 1.18, 3.72, 1.62,
                alt="Line chart: share of gold files inside the top k of BM25 and of the dense retriever")
    fit_picture(D, s, FIG / "p2_structural.png", 0.80, 2.86, 3.72, 1.50,
                alt="Bar chart: gold files missed by the retriever are import-linked to a top-5 file far more often than other files")
    refs = "   ".join(f"[{i}] {REFS[k]}" for i, k in enumerate(("swerank", "locagent", "adaptiverag", "gar"), 1))
    D.textbox(s, 0.80, 4.47, 8.42, 0.52, [
        dict(runs=["Measured on the 312-issue development pool of Loc-Bench [2]; dense retriever = SweRankEmbed-Small [1]."],
             size=7.2, color=D.DK1, space_after=1.5),
        dict(runs=[refs], size=6.4, color=D.MUTED, space_after=0),
    ], line=1.0)


def slide_idea(prs):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from cars import deck as D

    s = prs.slides[2]
    D.set_title(s, "High-level idea", size=26)
    for sid in (470, 471, 475):
        D.delete(D.by_id(s, sid))
    # --- pipeline diagram (native shapes) ---
    y, h = 1.22, 0.74
    cells = [
        (0.80, 1.42, "Free prior", "BM25 · dense retriever · issue mentions"),
        (2.52, 1.30, "Belief p(f)", "calibrated, one per candidate"),
        (4.12, 1.86, "Pick next evidence", "largest expected belief change per token"),
        (6.28, 1.62, "LLM judge", "outline (a whole file) or read (one candidate) → Yes/No"),
        (8.20, 1.02, "Ranking", "candidates by p(f)"),
    ]
    for i, (x, w, head, sub) in enumerate(cells):
        D.box(s, x, y, w, h, [dict(runs=[(head, dict(font=D.HEAD, bold=True, size=11.5, color=D.DK2))], space_after=1),
                              dict(runs=[sub], space_after=0)],
              size=8.5, color=D.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12,
              line=D.DK2 if i in (1, 2) else D.LT1, line_w=1.5, fill=D.WHITE)
    for i in range(len(cells) - 1):
        D.arrow(s, cells[i][0] + cells[i][1] + 0.03, y + h / 2, cells[i + 1][0] - 0.03, y + h / 2)
    xj = cells[3][0] + cells[3][1] / 2
    xb = cells[1][0] + cells[1][1] / 2
    yb = y + h + 0.20
    D.arrow(s, xj, y + h + 0.02, xj, yb, head=False)
    D.arrow(s, xj, yb, xb, yb, head=False)
    D.arrow(s, xb, yb, xb, y + h + 0.03)
    D.textbox(s, xb + 0.08, yb + 0.02, xj - xb - 0.16, 0.20,
              ["update the candidate, its structural neighbours and its competitors"],
              size=7.8, color=D.MUTED, align=PP_ALIGN.CENTER, space_after=0)
    # --- three boxed blocks (template placeholders) ---
    w = 2.70
    xs = {466: 0.80, 467: 3.66, 468: 6.52}
    for sid, text in {466: "Belief", 467: "Decision rule", 468: "Toy example"}.items():
        sh = D.by_id(s, sid)
        D.place(sh, xs[sid], 2.45, w, 0.34)
        D.write(sh.text_frame, [text], size=13, font=D.HEAD, bold=True, color=D.DK2, align=PP_ALIGN.CENTER, space_after=0)
    bodies = {
        463: [dict(runs=["Each candidate starts at a free prior. A judge score adds a ",
                         ("log-likelihood ratio", dict(bold=True)), " fitted on training repositories and is ",
                         ("compared with the other scores", dict(bold=True)), " bought for the same issue, since the "
                         "judge's strictness varies by issue."], space_after=4),
              dict(runs=[("Structure: ", dict(bold=True)), "a confirmed hit raises its import neighbours and file "
                         "siblings and lowers unrelated candidates."], space_after=0)],
        464: [dict(runs=["Buy the evidence whose outcome o is expected to move the beliefs it covers the most, per token "
                         "(information-seeking [5]):"], space_after=0)],
        465: [dict(runs=[("Issue: ", dict(bold=True)), "stale entries after cache.invalidate(). Retrieval ranks three "
                         "functions of cache/store.py first."], space_after=4),
              dict(runs=["Reading them one by one takes three calls. One outline of store.py updates all three at once. "
                         "A read then confirms Store.invalidate: its class siblings rise, unrelated candidates drop, and "
                         "the next outline goes to an unexplored file."], space_after=0)],
    }
    bx = {463: 0.80, 464: 3.66, 465: 6.52}
    for sid, paras in bodies.items():
        sh = D.by_id(s, sid)
        D.place(sh, bx[sid], 2.82, w, 1.58)
        sh.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        D.write(sh.text_frame, paras, size=9.0, color=D.INK, align=PP_ALIGN.LEFT, line=1.03)
    f1 = formula_png(r"a^{\ast}=\arg\max_{a}\ \frac{1}{c(a)}\sum_{f\in\mathrm{cover}(a)}\mathbb{E}_{o}\,\left|\,p(f\mid o)-p(f)\,\right|",
                     "formula_rule", 13)
    fw, fh = png_size_in(f1)
    scale = min(2.56 / fw, 0.50 / fh)
    D.picture(s, f1, 3.66 + (w - fw * scale) / 2, 3.44, w=fw * scale,
              alt="Decision rule: choose the inspection maximising the expected absolute belief change of the candidates it covers, divided by its token cost")
    D.textbox(s, 3.74, 3.98, w - 0.16, 0.36,
              ["cover(a): one candidate for a read, every candidate of the file for an outline · c(a): tokens of the call"],
              size=7.6, color=D.MUTED, align=PP_ALIGN.CENTER, space_after=0, line=1.0)
    D.textbox(s, 0.80, 4.47, 8.42, 0.54, [
        dict(runs=[("Differs from  ", dict(bold=True, color=D.DK2)),
                   ("rerank [1]: ", dict(bold=True)), "what to inspect adapts to evidence, cost and coverage   ",
                   ("GAR [4]: ", dict(bold=True)), "token-aware gain, not a fixed alternation   ",
                   ("agents [2]: ", dict(bold=True)), "a small judge and a few fitted weights, no fine-tuning   ",
                   ("FastCode [6]: ", dict(bold=True)), "also scouts structure before reading, inside an agent; we compare "
                   "evidence policies at matched tokens"], space_after=2),
        dict(runs=[f"[5] {REFS['voi']}   [6] {REFS['fastcode']}   [1], [2], [4]: page 2."], size=6.2, color=D.MUTED,
             space_after=0),
    ], size=8.0, color=D.INK, line=1.0)


def slide_results(prs, text: dict):
    """Page 4: a setup strip, a 3x2 grid of plots with one-line readings, and the takeaway."""
    from pptx.enum.text import PP_ALIGN
    from cars import deck as D

    s = prs.slides[3]
    D.set_title(s, "Experimental results (preliminary)", size=26)
    for sh in list(s.shapes):
        if not sh.is_placeholder:
            D.delete(sh)
    runs = lambda items: [r if isinstance(r, str) else (r[0], {**r[1], **({"color": D.DK2} if r[1].get("bold") else {})}) for r in items]
    D.textbox(s, 0.60, 1.05, 8.80, 0.28, [dict(runs=runs(text["setup"]), space_after=0)], size=7.2, color=D.INK, line=1.0)
    x0, y0, cw, ch, gx, cap = 0.58, 1.35, 2.90, 1.59, 0.07, 0.14
    for i, (fname, caption) in enumerate(text["grid"]):
        r, c = divmod(i, 3)
        x, y = x0 + c * (cw + gx), y0 + r * (ch + cap + 0.02)
        fit_picture(D, s, FIG / fname, x, y, cw, ch, alt=f"Chart: {caption}")
        D.textbox(s, x, y + ch - 0.02, cw, cap, [caption], size=6.7, color=D.DK2, align=PP_ALIGN.CENTER,
                  space_after=0, line=1.0, bold=True)
    D.textbox(s, 0.60, 4.86, 8.80, 0.20, [dict(runs=runs(text["takeaway"]), space_after=0)], size=7.2, color=D.INK,
              align=PP_ALIGN.CENTER, line=1.0)
    D.textbox(s, 0.34, 5.30, 4.20, 0.14,
              ["[1], [2]: page 2.  Judge model: B. Hui et al., “Qwen2.5-Coder Technical Report”, arXiv preprint, 2024."],
              size=5.5, color=D.MUTED, space_after=0)
    D.textbox(s, 7.86, 5.30, 1.80, 0.14, ["Slide template: Slidesgo"], size=5.5, color=D.MUTED, align=PP_ALIGN.RIGHT,
              space_after=0)


def build(stem: str) -> Path:
    from pptx import Presentation

    base = make_base()
    prs = Presentation(str(base))
    slide_title(prs)
    slide_problem(prs)
    slide_idea(prs)
    tpath = ROOT / "results" / "slide4.json"
    if tpath.exists():
        slide_results(prs, json.loads(tpath.read_text()))
    out = ROOT / "Presentation" / f"{OUT_NAME}.pptx"
    prs.save(str(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="qwen7b_yesno_full")
    args = ap.parse_args()
    out = build(args.stem)
    v = subprocess.run([sys.executable, str(SKILL / "office" / "validate.py"), str(out), "--original", str(TEMPLATE)],
                       capture_output=True, text=True)
    print(v.stdout.strip()[-600:])
    pdf = to_pdf(out)
    print("deck:", out, "\npdf:", pdf)


if __name__ == "__main__":
    main()
