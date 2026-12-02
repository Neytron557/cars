"""python-pptx helpers for filling the template slides in the template's own
style (Quicksand headings, Mulish body, brown/grey palette, boxed headers)."""
import copy

from lxml import etree
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HEAD, BODY = "Quicksand", "Mulish"
DK1 = RGBColor(0x5C, 0x5C, 0x5F)   # template text
DK2 = RGBColor(0x92, 0x7C, 0x71)   # template accent brown
LT1 = RGBColor(0xD8, 0xCE, 0xC9)   # template line / frame
INK = RGBColor(0x3F, 0x3F, 0x42)   # slightly darker text for small sizes
MUTED = RGBColor(0x8C, 0x87, 0x82)
CARD = RGBColor(0xFA, 0xFA, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x2A, 0x78, 0xD6)  # CARS, as in the charts
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def delete(shape):
    shape._element.getparent().remove(shape._element)


def by_id(slide, shape_id):
    for sh in slide.shapes:
        if sh.shape_id == shape_id:
            return sh
    raise KeyError(shape_id)


def place(shape, x, y, w=None, h=None):
    shape.left, shape.top = Inches(x), Inches(y)
    if w is not None:
        shape.width = Inches(w)
    if h is not None:
        shape.height = Inches(h)


def _clear(tf):
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    p0 = tf.paragraphs[0]
    for child in list(p0._p):
        if child.tag != qn("a:pPr"):
            p0._p.remove(child)
    return p0


def _bullet(p, color=DK2, indent=0.16):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buClr", "a:buSzPct", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(clr, qn("a:srgbClr"))
    srgb.set("val", "%02X%02X%02X" % (color[0], color[1], color[2]))
    sz = etree.SubElement(pPr, qn("a:buSzPct"))
    sz.set("val", "80000")
    fnt = etree.SubElement(pPr, qn("a:buFont"))
    fnt.set("typeface", "Arial")
    ch = etree.SubElement(pPr, qn("a:buChar"))
    ch.set("char", "●")


def _no_bullet(p):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buChar", "a:buAutoNum", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    pPr.insert(0, etree.Element(qn("a:buNone")))


def write(tf, paras, size=11, color=DK1, font=BODY, align=None, space_after=3, line=1.08, bold=False):
    """Replace the text of a frame.

    paras: list of paragraphs. A paragraph is a string, a list of runs, or a
    dict(runs=[...], bullet=bool, align=..., space_after=..., size=...).
    A run is a string or (text, dict(bold, italic, color, size, font)).
    """
    p = _clear(tf)
    first = True
    for para in paras:
        opts = {}
        if isinstance(para, dict):
            opts = para
            runs = para["runs"]
        else:
            runs = para
        if isinstance(runs, (str, tuple)):
            runs = [runs]
        if not first:
            p = tf.add_paragraph()
        first = False
        if opts.get("bullet"):
            _bullet(p)
        else:
            _no_bullet(p)
        al = opts.get("align", align)
        if al is not None:
            p.alignment = al
        p.space_after = Pt(opts.get("space_after", space_after))
        p.space_before = Pt(opts.get("space_before", 0))
        p.line_spacing = opts.get("line", line)
        for run in runs:
            text, ro = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = ro.get("font", opts.get("font", font))
            f.size = Pt(ro.get("size", opts.get("size", size)))
            f.bold = ro.get("bold", opts.get("bold", bold))
            f.italic = ro.get("italic", False)
            f.color.rgb = ro.get("color", opts.get("color", color))
            rPr = r._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs", "a:sym"):
                el = rPr.find(qn(tag))
                if el is None:
                    el = etree.SubElement(rPr, qn(tag))
                el.set("typeface", f.name)


def textbox(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, inset=0.0, **kw):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(inset)
    write(tf, paras, **kw)
    return tb


def box(slide, x, y, w, h, paras=None, line=LT1, line_w=1.5, fill=None, shape=MSO_SHAPE.RECTANGLE, radius=None,
        anchor=MSO_ANCHOR.MIDDLE, inset=0.05, **kw):
    """Outlined box in the template's 'boxed header' style."""
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:  # the theme's shape style adds a shadow to the box and its text
        sh._element.remove(style)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if paras is not None:
        kw.setdefault("align", PP_ALIGN.CENTER)
        write(tf, paras, **kw)
    return sh


def arrow(slide, x1, y1, x2, y2, color=DK2, width=1.25, head=True, kind=MSO_CONNECTOR.STRAIGHT):
    c = slide.shapes.add_connector(kind, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    style = c._element.find(qn("p:style"))
    if style is not None:
        c._element.remove(style)
    if head:
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
    return c


def picture(slide, path, x, y, w=None, h=None, alt=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    if alt:  # alternative text for screen readers (python-pptx defaults to the file name)
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def set_title(slide, text, size=None):
    t = slide.shapes.title
    p = t.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    if size:
        runs[0].font.size = Pt(size)
    return t
