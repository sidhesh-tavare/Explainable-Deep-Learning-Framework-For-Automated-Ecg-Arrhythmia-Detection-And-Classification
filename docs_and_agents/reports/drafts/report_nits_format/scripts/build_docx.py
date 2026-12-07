"""Build the Word report in the NIT Silchar "Projects_Report Format" from FYP_Report_NITS_Format.md.

    python docs_and_agents/reports/drafts/report_nits_format/scripts/build_md.py     # citations -> [n]
    python docs_and_agents/reports/drafts/report_nits_format/scripts/build_docx.py   # -> FYP_Report_NITS_Format.docx
(system Python with python-docx). Then update fields in Word (TOC, lists, "Page x of N") - done by update_fields.ps1.

Format rules applied: Times New Roman; chapter names 16 pt bold, headings 14 pt bold, text 12 pt; line spacing 1.5;
margins 1" top/bottom/right, 1.5" left; page number bottom centre "Page x of N"; header "B. Tech. (ECE) PROJECT
REPORT 2026-27"; footer "NATIONAL INSTITUTE OF TECHNOLOGY SILCHAR, ASSAM, INDIA". Cover/title page per Annexure 1,
declaration per Annexure 2, certificate per Annexure 3, contents order per Annexure 4.
"""
import re
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

BASE = Path(__file__).resolve().parents[1]
MD = BASE / "FYP_Report_NITS_Format.md"
OUT = BASE / "FYP_Report_NITS_Format.docx"
TNR = "Times New Roman"
TITLE = "EXPLAINABLE DEEP LEARNING FRAMEWORK FOR AUTOMATED ECG ARRHYTHMIA DETECTION AND CLASSIFICATION"
TITLE_Q = "Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification"
STUDENTS = [("SIDHESH MAHESH TAVARE", "2314037"), ("NIKHIL KUMAR SINGH", "2314055")]
SUPERVISOR = "Dr. Arnab Nandi"
PAGE_W, PAGE_H = 8.27, 11.69                     # A4
LEFT, RIGHT = 1.5, 1.0
TEXT_W = PAGE_W - LEFT - RIGHT

# ------------------------------------------------------------------ document and styles
d = docx.Document()
st = d.styles
normal = st["Normal"]
normal.font.name, normal.font.size = TNR, Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), TNR)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def fix_font(style):
    rf = style.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), TNR)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):   # theme font would override TNR
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
    s = st[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic = TNR, Pt(size), True, False
    s.font.color.rgb = RGBColor(0, 0, 0)
    fix_font(s)
    pf = s.paragraph_format
    pf.space_before, pf.space_after = Pt(0 if name == "Heading 1" else 12), Pt(12 if name == "Heading 1" else 6)
    pf.line_spacing, pf.keep_with_next = 1.5, True
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Heading 1" else WD_ALIGN_PARAGRAPH.LEFT
for name in ("Figure Caption", "Table Caption"):
    s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = normal
    s.font.size, s.font.bold = Pt(11), True
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.paragraph_format.line_spacing = 1.0
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(4), Pt(10)
st["Table Caption"].paragraph_format.keep_with_next = True
for name in ("List Bullet",):
    fix_font(st[name]) if st[name].element.rPr is not None else None


def field(par, instr, placeholder=""):
    r = par.add_run()
    for tag in ("begin", "instr", "separate", "text", "end"):
        if tag == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = instr
        elif tag == "text":
            el = OxmlElement("w:t"); el.set(qn("xml:space"), "preserve"); el.text = placeholder
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        r._r.append(el)
    return r


def clear(container):
    for p in container.paragraphs:
        for r in list(p.runs):
            r._r.getparent().remove(r._r)


def setup_section(sec, fmt=None, start=None, header=True, footer_mode="page_of"):
    sec.page_width, sec.page_height = Inches(PAGE_W), Inches(PAGE_H)
    sec.left_margin, sec.right_margin = Inches(LEFT), Inches(RIGHT)
    sec.top_margin = sec.bottom_margin = Inches(1)
    sec.header_distance = sec.footer_distance = Inches(0.5)
    if fmt:
        pg = sec._sectPr.find(qn("w:pgNumType"))
        if pg is None:
            pg = OxmlElement("w:pgNumType"); sec._sectPr.append(pg)
        pg.set(qn("w:fmt"), fmt)
        if start is not None:
            pg.set(qn("w:start"), str(start))
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    clear(sec.header); clear(sec.footer)
    hp = sec.header.paragraphs[0]
    if header:
        hp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
        hp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
        r = hp.add_run("B. Tech. (ECE)\tPROJECT REPORT\t2026-27"); r.font.size = Pt(10); r.bold = True
        bottom_border(hp)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_after = Pt(0)
    if footer_mode is None:
        return
    r = fp.add_run("NATIONAL INSTITUTE OF TECHNOLOGY SILCHAR, ASSAM, INDIA"); r.font.size = Pt(9); r.bold = True
    fp2 = sec.footer.add_paragraph(); fp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp2.paragraph_format.space_after = Pt(0)
    fp2.add_run("Page ").font.size = Pt(10)
    field(fp2, "PAGE", "1").font.size = Pt(10)
    if footer_mode == "page_of":
        fp2.add_run(" of ").font.size = Pt(10)
        field(fp2, "SECTIONPAGES", "1").font.size = Pt(10)


def bottom_border(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "000000")):
        b.set(qn(f"w:{k}"), v)
    bdr.append(b); pPr.append(bdr)


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))")


def rich(p, text, bold=False, italic=False, size=None):
    for part in INLINE.split(text):
        if not part:
            continue
        b, i, code, stripped = bold, italic, False, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, code = part[1:-1], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i, stripped = part[1:-1], True, True
        # nested bold inside italic, e.g. *... **x** ...*
        if stripped and "**" in part:
            rich(p, part, b, i, size); continue
        pieces = part.split("\n")
        for k, piece in enumerate(pieces):
            r = p.add_run(piece)
            r.bold, r.italic = b or None, i or None
            if code:
                r.font.name = "Consolas"
            if size:
                r.font.size = Pt(size)
            if k < len(pieces) - 1:
                r.add_break()
    return p


def para(text="", bold=False, italic=False, size=None, align=None, after=None, before=None, style=None):
    p = d.add_paragraph(style=style)
    if text:
        rich(p, text, bold, italic, size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if before is not None:
        p.paragraph_format.space_before = Pt(before)
    return p


def page_break():
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def heading1(text, chapter=None, new_page=True):
    p = d.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = new_page
    if chapter:
        p.add_run(f"CHAPTER {chapter}").add_break()
    p.add_run(text.upper())
    return p


C = WD_ALIGN_PARAGRAPH.CENTER

# ------------------------------------------------------------------ cover page and title page (Annexure 1)
setup_section(d.sections[0], header=False, footer_mode=None)


def cover():
    para("", after=0)
    para(TITLE, bold=True, size=22, align=C, after=24)
    para("A Project Report", bold=True, size=14, align=C, after=18)
    para("Submitted by:", bold=True, italic=True, size=14, align=C, after=4)
    for n, roll in STUDENTS:
        para(f"{n} ({roll})", bold=True, size=16, align=C, after=0)
    para("", after=6)
    para("Under the supervision of", italic=True, size=14, align=C, after=2)
    para(SUPERVISOR.upper(), bold=True, size=16, align=C, after=18)
    p = d.add_paragraph(); p.alignment = C
    p.add_run().add_picture(str(BASE / "figures" / "nits_logo.png"), width=Inches(1.6))
    para("", after=6)
    for line in ("DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING", "NATIONAL INSTITUTE OF TECHNOLOGY SILCHAR,",
                 "SILCHAR, ASSAM (INDIA) - 788010"):
        para(line, bold=True, size=12, align=C, after=0)
    para("DECEMBER 2026", bold=True, size=10, align=C, before=12)


cover()
# title page starts the roman-numbered front matter (Title Page = i in Annexure 4)
front = d.add_section(WD_SECTION.NEW_PAGE)
setup_section(front, fmt="lowerRoman", start=1, footer_mode="page")
cover()

# ------------------------------------------------------------------ declaration (Annexure 2)
heading1("Declaration")
para(f"We hereby declare that the project entitled **“{TITLE_Q}”** is our original work and the project has "
     "not formed the basis for the award of any other degree, diploma, fellowship or any other similar titles.",
     after=48)
t = d.add_table(rows=4, cols=2)
for i, (n, roll) in enumerate(STUDENTS):
    cells = [t.rows[r].cells[i] for r in range(4)]
    for c, txt in zip(cells, ("Signature of the Student", f"{n.title()} ({roll})", "Place: Silchar", "Date:")):
        c.text = ""; rich(c.paragraphs[0], txt, bold=txt.startswith("Signature"))

# ------------------------------------------------------------------ certificate (Annexure 3)
heading1("Certificate")
para(f"This is to certify that the project titled **“{TITLE_Q}”** is the bona fide work carried out by "
     f"**{STUDENTS[0][0].title()} ({STUDENTS[0][1]})** and **{STUDENTS[1][0].title()} ({STUDENTS[1][1]})**, students "
     "of B Tech (ECE) of National Institute of Technology Silchar (An Institute of National Importance under MHRD, "
     "Govt. of India), Silchar, Assam, India during the academic year 2026-27.", after=60)
t = d.add_table(rows=4, cols=2)
for i, who in enumerate((f"Name and Signature of the Supervisor\n{SUPERVISOR}",
                         "Name and Signature of the Co-Supervisor\n")):
    for r, txt in enumerate((who.split("\n")[0], who.split("\n")[1] or "____________________", "Place:", "Date:")):
        c = t.rows[r].cells[i]; c.text = ""; rich(c.paragraphs[0], txt, bold=r == 0)

# ------------------------------------------------------------------ markdown body
lines = MD.read_text(encoding="utf-8").splitlines()
start = next(i for i, l in enumerate(lines) if l.strip() == "## ABSTRACT")
lines = lines[start:]

FIELD_SECTIONS = {"TABLE OF CONTENTS": ("Table of Contents", 'TOC \\o "1-3" \\h \\z \\u'),
                  "LIST OF FIGURES": ("List of Figures", 'TOC \\h \\z \\t "Figure Caption,1"'),
                  "LIST OF TABLES": ("List of Tables", 'TOC \\h \\z \\t "Table Caption,1"')}
FRONT_TITLES = {"ABSTRACT": "Abstract", "ACKNOWLEDGEMENT": "Acknowledgement", "TIMELINE / GANTT CHART": "Timeline / Gantt Chart"}

try:
    from PIL import Image
except ImportError:   # pragma: no cover
    Image = None


def img_width(path, max_w, max_h=7.6):
    if Image is None:
        return max_w
    w, h = Image.open(path).size
    return min(max_w, max_h * w / h)


def add_image(path, max_w):
    p = d.add_paragraph(); p.alignment = C
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(path), width=Inches(img_width(path, max_w)))


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def shade(cell, fill):
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def no_borders(table):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


IMG = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def render_table(rows):
    header, body = split_row(rows[0]), [split_row(r) for r in rows[2:]]
    ncol = len(header)
    if any(IMG.search(c) for r in body for c in r):          # figure grid
        t = d.add_table(rows=0, cols=ncol); t.alignment = WD_TABLE_ALIGNMENT.CENTER; no_borders(t)
        for r in [header] + body:
            cells = t.add_row().cells
            for c, txt in zip(cells, r):
                p = c.paragraphs[0]; p.alignment = C; p.paragraph_format.line_spacing = 1.0
                m = IMG.search(txt)
                if m:
                    p.add_run().add_picture(str(BASE / m.group(1)), width=Inches(img_width(BASE / m.group(1),
                                                                                          TEXT_W / ncol - 0.15, 3.4)))
                elif txt:
                    rich(p, txt, italic=True, size=10.5)
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
        return
    t = d.add_table(rows=1, cols=ncol)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    gantt = any("■" in c for r in body for c in r)
    font = 9 if (ncol >= 6 or gantt) else 10
    for c, h in zip(t.rows[0].cells, header):
        c.text = ""; rich(c.paragraphs[0], h, bold=True, size=font); shade(c, "D9E2F3")
    for r in body:
        cells = t.add_row().cells
        for c, v in zip(cells, r + [""] * (ncol - len(r))):
            c.text = ""
            if gantt and v == "■":
                shade(c, "257DE0"); continue
            rich(c.paragraphs[0], v, size=font)
    # column widths in proportion to content length
    lens = []
    for i in range(ncol):
        L = max(len(re.sub(r"[*`]", "", (r + [""] * ncol)[i])) for r in [header] + body)
        lens.append(min(max(L, 4), 55))
    if gantt:
        lens = [30] + [4] * (ncol - 1)
    tot = sum(lens)
    long_col = [max(len((r + [""] * ncol)[i]) for r in body) > 24 or i == 0 for i in range(ncol)]
    for row in t.rows:
        for i, c in enumerate(row.cells):
            c.width = Inches(TEXT_W * lens[i] / tot)
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if long_col[i] else C
    if len(t.rows) <= 14:                                    # keep short tables on one page
        for row in t.rows[:-1]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    tr = t.rows[0]._tr.get_or_add_trPr(); el = OxmlElement("w:tblHeader"); el.set(qn("w:val"), "true"); tr.append(el)
    d.add_paragraph().paragraph_format.space_after = Pt(0)


def code_block(text_lines):
    t = d.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]; shade(c, "F2F2F2"); c.width = Inches(TEXT_W)
    el = OxmlElement("w:cantSplit"); t.rows[0]._tr.get_or_add_trPr().append(el)
    p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(0)
    for k, l in enumerate(text_lines):
        r = p.add_run(l); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        if k < len(text_lines) - 1:
            r.add_break()
    d.add_paragraph().paragraph_format.space_after = Pt(0)


body_started = False
sec_fresh = False
in_refs = False
i = 0
buf = []


def flush():
    global buf
    if buf:
        text = ""
        for k, l in enumerate(buf):
            text += l.strip() + (("\n" if l.endswith("  ") else " ") if k < len(buf) - 1 else "")
        bp = rich(d.add_paragraph(), text)
        if "\n" in text:
            bp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        buf = []


while i < len(lines):
    line = lines[i]
    s = line.strip()
    # --- blank / rule
    if not s or s == "---":
        flush(); i += 1; continue
    # --- headings
    if s.startswith("# "):
        flush()
        m = re.match(r"# CHAPTER (\d+): (.+)", s)
        if m and not body_started:
            body_started = True
            sec = d.add_section(WD_SECTION.NEW_PAGE)
            setup_section(sec, fmt="decimal", start=1, footer_mode="page_of")
            sec_fresh = True
        heading1(m.group(2), chapter=m.group(1), new_page=not (m and body_started and sec_fresh)) if m else heading1(s[2:])
        sec_fresh = False
        in_refs = bool(m and "REFERENCES" in m.group(2))
        i += 1; continue
    if s.startswith("## "):
        flush()
        title = s[3:].strip()
        if title in FIELD_SECTIONS:
            name, instr = FIELD_SECTIONS[title]
            heading1(name)
            field(d.add_paragraph(), instr, "Right-click and choose Update Field.")
            i += 1
            while i < len(lines) and not lines[i].startswith("## ") and not lines[i].startswith("# "):
                i += 1
            continue
        if title in FRONT_TITLES:
            heading1(FRONT_TITLES[title]); i += 1; continue
        hp = d.add_paragraph(title, style="Heading 2")
        hp.paragraph_format.page_break_before = title.startswith("Appendix") and not title.startswith("Appendix 1")
        i += 1; continue
    if s.startswith("### "):
        flush(); d.add_paragraph(s[4:], style="Heading 3"); i += 1; continue
    # --- drop format notes such as *(Annexure 2)*
    if re.fullmatch(r"\*\(.*\)\*", s):
        flush(); i += 1; continue
    # --- captions
    m = re.fullmatch(r"\*((Table|Figure) [^*].*)\*", s)
    if m:
        flush()
        d.add_paragraph(style=f"{m.group(2)} Caption").add_run(re.sub(r"\*\*", "", m.group(1)))
        i += 1; continue
    # --- images
    m = IMG.fullmatch(s)
    if m:
        flush(); add_image(BASE / m.group(1), TEXT_W * 0.92); i += 1; continue
    # --- code
    if s.startswith("```"):
        flush(); j = i + 1; block = []
        while not lines[j].strip().startswith("```"):
            block.append(lines[j]); j += 1
        code_block(block); i = j + 1; continue
    # --- tables
    if s.startswith("|"):
        flush(); j = i; rows = []
        while j < len(lines) and lines[j].strip().startswith("|"):
            rows.append(lines[j]); j += 1
        render_table(rows); i = j; continue
    # --- references
    if in_refs and re.match(r"\[\d+\]", s):
        flush()
        p = para(s, align=WD_ALIGN_PARAGRAPH.LEFT, after=4)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Inches(0.45); p.paragraph_format.first_line_indent = Inches(-0.45)
        i += 1; continue
    # --- lists (continuation lines are indented)
    m = re.match(r"(- |\d+\. )(.*)", s)
    if m and not line.startswith(" "):
        flush()
        item = m.group(2); j = i + 1
        while j < len(lines) and lines[j].startswith("  ") and lines[j].strip() and not re.match(r"\s*(- |\d+\. )", lines[j]):
            item += " " + lines[j].strip(); j += 1
        if m.group(1) == "- ":
            p = d.add_paragraph(style="List Bullet")
        else:
            p = d.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35); p.paragraph_format.first_line_indent = Inches(-0.3)
            p.add_run(m.group(1).strip() + "\t")
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))
        rich(p, item)
        p.paragraph_format.space_after = Pt(3)
        i = j; continue
    # --- ordinary text (joined until a blank line)
    buf.append(line); i += 1
flush()

upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
d.settings.element.append(upd)
d.save(OUT)
print("saved", OUT)
