"""Build the 10 Dec 2026 progress report (Word) from the project's result files.

    python docs_and_agents/reports/drafts/progress_report_10dec/scripts/build_report.py
(system Python with python-docx; figures first: make_figures.py with the project venv)

Every result number is read from code/recreated_paper/results-*/<run>/metrics.json, so re-running this script after
new Kaggle results (e.g. results-proposed/) updates the tables. Output:
    docs_and_agents/reports/drafts/progress_report_10dec/FYP_Progress_Report_10Dec2026.docx
Open it in Word and press "Yes" when asked to update fields (fills the table of contents and page numbers).
"""
import glob
import json
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIG = BASE / "figures"
ROOT = HERE.parents[4]
RP = ROOT / "code" / "recreated_paper"
OUT = BASE / "FYP_Progress_Report_10Dec2026.docx"
TNR = "Times New Roman"
CLS = ["N", "S", "V", "F"]

RUN_DIRS = {"intra": RP / "results-ahmed" / "20261206-061930_seed42_ep500_kaggle",
            "A": RP / "results-ext" / "20261206-055749_seed42_ep500_inter_kaggle",
            "B": RP / "results-ext" / "20261206-064144_seed42_ep500_inter_rr_kaggle"}


def load(run_dir):
    return json.load(open(Path(run_dir) / "metrics.json", encoding="utf-8"))


M = {k: load(v) for k, v in RUN_DIRS.items()}


def find_proposed(suffix):
    """Latest finished proposed run whose id ends with the given flag suffix (results-proposed/ or results/)."""
    hits = []
    for pat in ("results-proposed/*/metrics.json", "results/*/metrics.json", "results-*/*/metrics.json"):
        hits += glob.glob(str(RP / pat))
    hits = sorted({h for h in hits if f"_inter_rr{suffix}_kaggle" in h and "smoke" not in h})
    return load(Path(hits[-1]).parent) if hits else None


P = {"P1": find_proposed("_tpl"), "P2": find_proposed("_tpl_ctx"), "P3": find_proposed("_tpl_ctx_aug")}


DONE = {k: v for k, v in P.items() if v}


def ptest(k):
    return P[k]["metrics"]["test"]


def proposed_sentence():
    """One honest sentence on the proposed-model results, whatever has arrived."""
    if not DONE:
        return ("A further set of extensions (a template-difference channel, neighbouring-beat context and data "
                "augmentation) has been implemented as the proposed model and is being evaluated.")
    b = M["B"]["metrics"]["test"]["f1"]["macro"]
    best = max(DONE, key=lambda k: ptest(k)["f1"]["macro"])
    bm = ptest(best)["f1"]["macro"]
    if bm > b:
        return (f"Our proposed variant {best} raised it further to {bm:.3f}.")
    parts = ", ".join(f"{k} {ptest(k)['f1']['macro']:.3f}" for k in DONE)
    return (f"Further shape-based extensions (template-difference channel and neighbouring beats: {parts}) improved "
            f"the V and F classes and reduced false alarms, but lowered S recall because one test patient's template is itself an S "
            f"beat, so they did not yet exceed the RR model (Section 3.7.4).")


def T(k):
    return M[k]["metrics"]["test"]


def f2(x):
    return f"{x:.3f}"


# ============================================================ document + styles
d = docx.Document()
st = d.styles
normal = st["Normal"]
normal.font.name, normal.font.size = TNR, Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), TNR)
pf = normal.paragraph_format
pf.line_spacing, pf.space_after, pf.alignment = 1.5, Pt(6), WD_ALIGN_PARAGRAPH.JUSTIFY
for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
    s = st[name]
    s.font.name, s.font.size, s.font.bold, s.font.color.rgb = TNR, Pt(size), True, RGBColor(0, 0, 0)
    s.font.italic = False
    s.element.rPr.rFonts.set(qn("w:eastAsia"), TNR)
    rf = s.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), TNR)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):   # theme font would override TNR
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(12 if size < 16 else 0), Pt(6)
    s.paragraph_format.line_spacing = 1.15
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Heading 1" else WD_ALIGN_PARAGRAPH.LEFT
    s.paragraph_format.keep_with_next = True
for name in ("Figure Caption", "Table Caption"):
    s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = normal
    s.font.size, s.font.bold = Pt(11), True
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.paragraph_format.line_spacing, s.paragraph_format.space_after = 1.0, Pt(10)
st["Table Caption"].paragraph_format.keep_with_next = True

sec = d.sections[0]
sec.page_height, sec.page_width = Inches(11.69), Inches(8.27)        # A4
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Inches(1.5), Inches(1), Inches(1), Inches(1)
TEXT_W = 8.27 - 2.5


def field(par, instr, placeholder=""):
    r = par.add_run()
    for tag, extra in (("begin", None), ("instr", instr), ("separate", None), ("text", placeholder), ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = extra; r._r.append(el)
        elif tag == "text":
            el = OxmlElement("w:t"); el.text = extra; r._r.append(el)
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag); r._r.append(el)
    return r


def page_numbers(section, fmt, start=None, show=True):
    pg = section._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); section._sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    for r in list(fp.runs):
        r._r.getparent().remove(r._r)
    if show:
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field(fp, "PAGE", "1")


def para(text="", bold=False, italic=False, size=None, align=None, after=None, style=None):
    p = d.add_paragraph(style=style)
    if text:
        add_rich(p, text, bold, italic, size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def add_rich(p, text, bold=False, italic=False, size=None):
    """**bold** segments inside text."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
    return p


def bullets(items, numbered=False):
    for it in items:
        p = d.add_paragraph(style="List Number" if numbered else "List Bullet")
        add_rich(p, it)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.3


def h1(num, title):
    p = d.add_paragraph(style="Heading 1")
    if num:
        p.add_run(f"CHAPTER {num}").add_break()
    p.add_run(title.upper())
    return p


def h2(text):
    return d.add_paragraph(text, style="Heading 2")


def h3(text):
    return d.add_paragraph(text, style="Heading 3")


def page_break():
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def figure(fname, caption, width=TEXT_W):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / fname), width=Inches(width))
    d.add_paragraph(caption, style="Figure Caption")


def table(caption, header, rows, widths=None, font=10, bold_first_col=False):
    d.add_paragraph(caption, style="Table Caption")
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(font)
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "D9E2F3")
        c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_rich(cells[i].paragraphs[0], str(v), bold=bold_first_col and i == 0, size=font)
    longcol = [i == 0 or max(len(str(r[i])) for r in rows) > 22 for i in range(len(header))]
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if longcol[i] else WD_ALIGN_PARAGRAPH.CENTER
            if widths:
                c.width = Inches(widths[i])
    for row in t.rows[:-1]:                          # keep the table on one page with its caption
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    hdr = t.rows[0]._tr.get_or_add_trPr(); el = OxmlElement("w:tblHeader"); el.set(qn("w:val"), "true"); hdr.append(el)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ============================================================ cover page
for _ in range(1):
    para("")
para("B.Tech. PROJECT REPORT", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("(Progress Evaluation, December 2026)", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
para("EXPLAINABLE DEEP LEARNING FRAMEWORK FOR AUTOMATED ECG ARRHYTHMIA DETECTION AND CLASSIFICATION",
     bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)
para("Reproduction of a published 1D-CNN and its extension to unseen patients", italic=True, size=13,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=36)
para("Submitted by:", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("SIDHESH MAHESH TAVARE (2314037)", align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("NIKHIL KUMAR SINGH (2314055)", align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
para("Under the Guidance of:", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("DR. ARNAB NANDI", align=WD_ALIGN_PARAGRAPH.CENTER, after=60)
para("DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("NATIONAL INSTITUTE OF TECHNOLOGY SILCHAR", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("ASSAM (INDIA) - 788010", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("DECEMBER 2026", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
page_numbers(sec, "lowerRoman", show=False)

# ============================================================ front matter (roman numerals)
front = d.add_section(WD_SECTION.NEW_PAGE)
page_numbers(front, "lowerRoman", start=1)

h1(None, "Certificate")
para("This is to certify that the project report entitled **\"Explainable Deep Learning Framework for Automated ECG "
     "Arrhythmia Detection and Classification\"**, submitted by **Sidhesh Mahesh Tavare (2314037)** and **Nikhil "
     "Kumar Singh (2314055)** to the Department of Electronics and Communication Engineering, National Institute of "
     "Technology Silchar, is a record of the work carried out by them under my supervision for the progress "
     "evaluation of the B.Tech. project in December 2026.")
para(""); para(""); para("")
para("Dr. Arnab Nandi", bold=True, align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
para("Project Supervisor", align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
para("Department of Electronics and Communication Engineering", align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
para("National Institute of Technology Silchar", align=WD_ALIGN_PARAGRAPH.RIGHT)
page_break()

h1(None, "Declaration")
para("We declare that this report represents our own work, written in our own words. Where the ideas, words or "
     "results of others are included, they have been acknowledged and cited. The base paper reproduced in this work, "
     "Ahmed et al. (2023) [39], is cited wherever its design or results are used, and every point where our "
     "implementation had to deviate from or interpret the paper is listed in Table 3.6. All results reported here were "
     "produced by our own code and are stored with their configuration files in the project repository.")
para(""); para("")
para("Sidhesh Mahesh Tavare (2314037)", align=WD_ALIGN_PARAGRAPH.LEFT, after=24)
para("Nikhil Kumar Singh (2314055)", align=WD_ALIGN_PARAGRAPH.LEFT, after=24)
para("Date:", align=WD_ALIGN_PARAGRAPH.LEFT)
page_break()

h1(None, "Acknowledgement")
para("We are grateful to our supervisor, Dr. Arnab Nandi, for his guidance throughout this project, and in particular "
     "for the advice to begin by reproducing a published study before attempting our own improvements; that advice "
     "shaped the whole of the work reported here. We thank the Department of Electronics and Communication "
     "Engineering, NIT Silchar, for its support, and PhysioNet for making the MIT-BIH Arrhythmia Database freely "
     "available. Model training was carried out on GPU notebooks provided by Kaggle.")
page_break()

h1(None, "Abstract")
ti, ta, tb = T("intra"), T("A"), T("B")
para("Deep learning models for electrocardiogram (ECG) arrhythmia classification often report accuracies close to "
     "99%, but most of these results are obtained by splitting heartbeats at random, so that beats of the same "
     "patient appear in both the training and the test set. This report describes the first phase of a project "
     "that aims to build a patient-independent and explainable arrhythmia classifier, starting from a faithful "
     "reproduction of a published model.")
para(f"We reproduced the one-dimensional convolutional neural network (1D-CNN) of Ahmed et al. (2023) [39] from its "
     f"published description on the raw MIT-BIH Arrhythmia Database (48 records, lead II), using four AAMI classes "
     f"(N, S, V, F). Our dataset contains 99,931 beats against the paper's 99,774, with near-identical V and F counts. "
     f"Under the paper's own random beat split (intra-patient), our model reached a test accuracy of "
     f"{ti['accuracy']:.3f} and a macro F1-score of {ti['f1']['macro']:.3f}, against the reported 0.99 and 0.93, so "
     f"the reproduction is successful.")
para(f"We then changed one thing at a time. When the identical model was trained on the 22 DS1 patients and tested "
     f"on 22 different DS2 patients (the inter-patient protocol of de Chazal et al. [40]), macro F1 fell to "
     f"{ta['f1']['macro']:.3f}, and the F1-score of the supraventricular (S) class fell from {ti['f1']['S']:.3f} to "
     f"{ta['f1']['S']:.3f}. Adding five RR-interval timing features, each normalised by the patient's own mean RR "
     f"interval, raised inter-patient macro F1 to {tb['f1']['macro']:.3f} and S-class recall from "
     f"{ta['recall']['S']:.2f} to {tb['recall']['S']:.2f}. " + proposed_sentence() + " "
     f"The remaining work covers explainability (Grad-CAM and SHAP), robustness to noise and a demonstration "
     f"dashboard.")
para("**Keywords:** ECG, arrhythmia classification, 1D-CNN, reproducibility, inter-patient evaluation, RR interval, "
     "MIT-BIH, explainable AI.")
page_break()

h1(None, "Table of Contents")
field(d.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Right-click here and choose Update Field to build the table of contents.")
page_break()
h1(None, "List of Figures")
field(d.add_paragraph(), 'TOC \\h \\z \\t "Figure Caption,1"', "Right-click here and choose Update Field.")
page_break()
h1(None, "List of Tables")
field(d.add_paragraph(), 'TOC \\h \\z \\t "Table Caption,1"', "Right-click here and choose Update Field.")
page_break()
h1(None, "List of Abbreviations")
abbr = [("AAMI", "Association for the Advancement of Medical Instrumentation"), ("AUC", "Area under the ROC curve"),
        ("BN", "Batch normalisation"), ("CNN", "Convolutional neural network"), ("DS1 / DS2", "The two 22-record halves "
        "of MIT-BIH used for inter-patient training and testing [40]"), ("ECG", "Electrocardiogram"),
        ("F", "Fusion of ventricular and normal beat (AAMI class)"), ("FN / FP", "False negative / false positive"),
        ("Grad-CAM", "Gradient-weighted class activation mapping"), ("LSTM", "Long short-term memory network"),
        ("MIT-BIH", "Massachusetts Institute of Technology - Beth Israel Hospital (Arrhythmia Database)"),
        ("MLII", "Modified limb lead II"), ("N", "Normal and bundle-branch-block beats (AAMI class)"),
        ("NSTDB", "MIT-BIH Noise Stress Test Database"), ("ReLU", "Rectified linear unit"),
        ("RR interval", "Time between two consecutive R peaks"), ("S", "Supraventricular ectopic beat (AAMI class)"),
        ("SHAP", "SHapley Additive exPlanations"), ("V", "Ventricular ectopic beat (AAMI class)"),
        ("XAI", "Explainable artificial intelligence"), ("XQRS", "QRS detector of the WFDB software package")]
table("Table 0.1: Abbreviations", ["Abbreviation", "Meaning"], abbr, widths=[1.4, 4.3], font=10, bold_first_col=True)

# ============================================================ body (arabic numbers)
body = d.add_section(WD_SECTION.NEW_PAGE)
page_numbers(body, "decimal", start=1)

# ------------------------------------------------------------ Chapter 1
h1(1, "Introduction")
h2("1.1 Background")
h3("1.1.1 The electrocardiogram and cardiac arrhythmias")
para("The electrocardiogram (ECG) records the electrical activity of the heart from electrodes on the skin. Each "
     "heartbeat produces a characteristic sequence of waves: the P wave (contraction of the atria), the QRS complex "
     "(contraction of the ventricles, the tall sharp spike) and the T wave (recovery of the ventricles). The time "
     "between the R peaks of two consecutive beats is the RR interval; at 75 beats per minute it is about 0.8 s.")
para("An arrhythmia is any disturbance of this normal rhythm. Many arrhythmias appear as individual abnormal beats. "
     "The AAMI EC57 standard [43] groups the MIT-BIH beat annotations into five classes, of which four are used in "
     "this work:")
bullets(["**N (normal):** normal beats and bundle-branch-block beats, whose rhythm is regular.",
         "**S (supraventricular ectopic):** an early beat that starts in the atria. Its QRS shape is often almost "
         "normal; what identifies it is that it arrives **too early**.",
         "**V (ventricular ectopic):** an early beat that starts in the ventricles, with a wide, abnormal QRS complex.",
         "**F (fusion):** a beat formed when a normal and a ventricular activation meet, so its shape lies between N "
         "and V."])
para("Reading long ECG recordings by eye is slow, which has made automated beat classification an active research "
     "area. Convolutional neural networks (CNNs) are used in 58.7% of 368 studies reviewed by Xiao et al. [1] and in "
     "62% of 119 studies reviewed by Kulkarni et al. [2].")
h3("1.1.2 Limitations of existing systems")
bullets(["**Optimistic evaluation.** Most studies split heartbeats at random, so the same patient appears in training "
         "and test. In studies that report both protocols, F1 fell from 95.52% (intra-patient) to 83.89% "
         "(inter-patient) [1], and only 30.3% of 122 reviewed articles used the inter-patient protocol [4].",
         "**Few reproductions.** Reported numbers are rarely re-checked by other groups, and code is often not "
         "released; the base paper of this work [39] gives a detailed description but no code link.",
         "**Black-box decisions.** Fewer than 10% of studies validated their explanation maps against clinically "
         "meaningful ECG structures [2].",
         "**Narrow robustness testing.** Noise tests are often limited to additive white Gaussian noise [5]."])
h2("1.2 Approach")
para("Following the supervisor's guidance, the project is built in four layers, each resting on the one before:")
bullets(["**Reproduce** a published model exactly as described and check that its reported results are matched.",
         "**Stress-test** it by changing only the evaluation protocol: test on patients the model has never seen.",
         "**Improve** it one change at a time (RR timing features, then the proposed model), always on unseen "
         "patients.",
         "**Explain and harden** it: explanations (Grad-CAM, SHAP), robustness to noise, and a demonstration."],
        numbered=True)
para("Ahmed et al. (2023) [39] was chosen as the base paper after all 37 surveyed papers were assessed for "
     "reproducibility. It uses the same database, lead and four AAMI classes as this project, specifies its "
     "network as pseudocode with every layer size, uses Keras (our framework), and reports per-class results.")
h2("1.3 Significance of the Work")
para("A model that scores 0.93 macro F1 on beats of patients it has already seen may score much lower on a new "
     "patient, which is the only situation that matters clinically. Measuring this gap on a faithfully reproduced "
     "published model, rather than on a model of our own, makes the finding independent of our implementation "
     "choices: the drop belongs to the evaluation protocol, not to a weak re-implementation.")
h2("1.4 Motivation")
para("Our earlier experiments (mid-semester, and Section 3.9) already showed that our own CNN, CNN-LSTM and residual "
     "networks reached about 0.88-0.93 macro F1 on a random split but only 0.37-0.53 on unseen patients. A "
     "reproduction of a published model lets us show whether published results suffer from the same effect, and "
     "gives a recognised baseline on which our improvements can be measured.")
h2("1.5 Objectives")
para("The three objectives of the mid-semester report are pursued through the following five work packages:")
table("Table 1.1: Objectives and their status (December 2026)",
      ["#", "Objective", "Status"],
      [["1", "Reproduce a published deep-learning arrhythmia classifier [39] on raw MIT-BIH and match its results",
        "Done (Ch. 3)"],
       ["2", "Evaluate it under the inter-patient protocol and build an improved patient-independent model "
        "(RR features, proposed model)", "In progress (Ch. 3)"],
       ["3", "Explain the models with Grad-CAM and SHAP; measure region share (P/QRS/T) and faithfulness "
        "(deletion test)", "Planned (Ch. 4)"],
       ["4", "Robustness of predictions and explanations under NSTDB noise; uncertainty (MC dropout); external "
        "test on INCART", "Planned (Ch. 4)"],
       ["5", "Interactive demonstration dashboard (Streamlit)", "Planned (Ch. 4)"]],
      widths=[0.3, 4.2, 1.2], font=10)
h2("1.6 Scope of the Report")
para("This report covers work packages 1 and 2. Chapter 2 reviews the literature and explains the choice of the "
     "base paper. Chapter 3 describes the dataset, the reproduced model, the evaluation protocols, our extensions "
     "and all results. Chapter 4 concludes and sets out the remaining work. All results are from a single training "
     "run with random seed 42, and every result is labelled intra-patient or inter-patient.")
h2("1.7 ECG Fundamentals Used in This Work")
para("Two properties of the ECG drive the design decisions in Chapter 3. First, the **shape** of a beat depends on "
     "the patient (electrode position, heart size and orientation, medication), so a model trained on one group of "
     "patients sees differently shaped beats in a new group. Second, the **timing** of a beat relative to its "
     "neighbours is the defining feature of premature (S and V) beats. A model that looks at one 0.5 s window "
     "around a single beat cannot measure timing, which motivates the RR features of Section 3.4.")
h2("1.8 Intra-patient and Inter-patient Evaluation")
para("In **intra-patient** evaluation, all beats are pooled and split at random, so every patient contributes "
     "beats to both training and test. This is like an examination whose questions are drawn from the same bank "
     "used for practice. In **inter-patient** evaluation, the patients themselves are split: the model is trained "
     "on one group and tested on a different group, like an examination with unseen questions. The standard split "
     "of de Chazal et al. [40] divides the 44 non-paced MIT-BIH records into DS1 (training) and DS2 (testing). The "
     "two protocols are illustrated in Figure 3.4 and are never mixed in the same comparison in this report.")
h2("1.9 Experimental Setup")
table("Table 1.2: Software and hardware",
      ["Item", "Used"],
      [["Language / libraries", "Python 3; TensorFlow 2 with Keras 3; NumPy, pandas, scikit-learn, Matplotlib"],
       ["ECG data access", "WFDB Python package (record reading, XQRS R-peak detector)"],
       ["Training hardware", "Kaggle notebook, NVIDIA Tesla T4 GPU (about 5-8 s per epoch)"],
       ["Development", "Local CPU for data preparation, unit tests (9 tests) and 2-epoch smoke runs"],
       ["Reproducibility", "Fixed seed 42; every run saves its configuration, split indices, history, "
        "predictions, metrics and figures"]],
      widths=[1.6, 4.1], font=10)

# ------------------------------------------------------------ Chapter 2
h1(2, "Literature Review")
para("A survey of 37 papers (5 reviews and 32 original studies) on deep learning and explainable AI for ECG "
     "arrhythmia classification was carried out; the papers are grouped by theme below. Reference numbers [1]-[38] "
     "follow the mid-semester report; [39]-[43] are added in this report.")
h2("2.1 Existing Systems and Related Work")
para("The MIT-BIH Arrhythmia Database [41], distributed through PhysioNet [42], dominates the field and is used in "
     "61% [1] and 78.7% [4] of reviewed studies; PTB-XL is the main 12-lead benchmark [18], [27], [19], [28]. Only "
     "4.1% of 122 reviewed articles met all of the AAMI, inter-patient, MIT-BIH and embedded-feasibility criteria "
     "[4], and external validation was performed in only 18.5% of studies, with a mean accuracy drop of 8.7% [2].")
h2("2.2 Deep Learning Architectures for ECG Classification")
para("CNNs remain the dominant architecture [6], [7], [1], [2]. Hybrid designs add a recurrent or attention module "
     "for temporal context: CNN-LSTM [8], [9], [10], CNN-BiLSTM [11], [12], multi-scale CNN-BiLSTM [13] and "
     "dual-branch BiLSTM/capsule fusion [5]. Transformers are the newest development [14], [15], [16], [17], [18]. "
     "Meta-regression attributes a gain of only 0.845% to attention/Transformer models over 1D-CNNs, at a higher "
     "cost beyond about 1 M parameters [2]. Lightweight designs remain competitive: a 0.16 MB CNN-LSTM ran at "
     "5.127 ms per rhythm on a Raspberry Pi [8]. This supports starting from a plain 1D-CNN.")
h2("2.3 Evaluation Protocols")
para("The evaluation protocol changes reported results more than the architecture does. F1 fell from 95.52% "
     "(intra-patient) to 83.89% (inter-patient) in studies reporting both [1]. A single study reported 99.00% "
     "accuracy on a beat-wise split but 91.69% on a patient-wise split, with Fusion recall of only 0.021 and S "
     "recall of 0.209 [11]. The DS1/DS2 split of de Chazal et al. [40] is the standard inter-patient benchmark.")
h2("2.4 RR-interval Features")
para("De Chazal et al. [40] classified beats with a linear model using morphology and heartbeat-interval (RR) "
     "features under the inter-patient protocol, showing that timing information is central to separating "
     "premature beats. Several later deep models re-introduce RR intervals next to the learned beat features, for "
     "example the CNN-LSTM with RR input in [8]. Our own earlier experiments agree: an RR-only logistic regression "
     "with 24 parameters reached 0.47 inter-patient macro F1, more than a 44,676-parameter CNN on the beat shape "
     "alone (Section 3.9).")
h2("2.5 Explainable AI for ECG")
para("SHAP is the most widely used explanation method in the surveyed papers [8], [3], [21], [22], [23], [24], "
     "[19], followed by Grad-CAM [25], [18] and class activation maps [17]. Clinically plausible explanations are "
     "reported, such as absent P waves and wide QRS complexes [8]. However, Beck and John found explanations for "
     "premature beats to be inconsistent within a class [3], and fewer than 10% of studies validated explanation "
     "maps against ECG structures [2].")
h2("2.6 Robustness to Noise")
para("Robustness testing is uneven: Hassoon et al. tested only additive white Gaussian noise, with F1 falling to "
     "32.46% at 5 dB [5], while Ashhad et al. used NSTDB baseline wander, muscle artefact and electrode motion "
     "noise from 15 to 0 dB [30]. Rejecting high-uncertainty predictions raised macro F1 from 0.6635 to 0.8688 "
     "[33].")
h2("2.7 Selection of the Base Paper")
para("Each of the 37 papers was assessed for how completely it describes its data pipeline, model and training, "
     "and whether its setting matches ours. Ahmed et al. (2023) [39] was selected because it:")
bullets(["uses the raw MIT-BIH database, lead II, and the same four AAMI classes N, S, V and F;",
         "gives its network as pseudocode (Algorithm 1) and a layer table, with every filter count, kernel size, "
         "dropout rate and the optimiser settings;",
         "reports its class counts (Table 1 of [39]) and per-class precision, recall, F1 and AUC (Table 3 of [39]), "
         "which can be compared number by number;",
         "uses Keras, the framework required by our tool chain, and trains in about one hour on a free GPU."])
para("Its limitation, which becomes the starting point of our extension, is that it evaluates on a random 75/25 "
     "split of beats, so its 0.93 macro F1 is an intra-patient result.")
table("Table 2.1: Comparison of key surveyed studies",
      ["Ref.", "Dataset(s)", "Model", "XAI", "Split", "Key result"],
      [["[8]", "MIT-BIH + LTAF", "Lightweight CNN-LSTM", "SHAP", "Not stated (85/15)", "Acc 98.24%, Se 86.1%"],
       ["[3]", "MIT-BIH + 12-lead", "1D CNN", "4 SHAP variants", "Not stated (80/20)", "98.30%; 73.45% combined"],
       ["[5]", "MIT-BIH; INCART, SVDB, PTB", "CNN-BiLSTM + CapsNet", "Branch weights", "Inter-patient",
        "Acc 99.55%; F1 32.46% at 5 dB"],
       ["[11]", "MIT-BIH", "CNN-BiLSTM + cGAN", "Not stated", "Both", "99.00% beat-wise vs 91.69% patient-wise"],
       ["[30]", "MIT-BIH; INCART; NSTDB", "BiLSTM + ViT", "Not stated", "Not stated (80/20)", "Acc 98.8%"],
       ["[39]", "MIT-BIH, lead II, 4 classes", "1D-CNN, 3 blocks", "None", "Random 75/25 (intra)",
        "Acc 0.99, macro F1 0.93"]],
      widths=[0.45, 1.25, 1.15, 0.8, 0.95, 1.2], font=9)
h2("2.8 Research Gap and Motivation for the Present Work")
bullets(["**Gap 1 - Published results are rarely re-tested on unseen patients.** Strong intra-patient models such as "
         "[39] are not re-evaluated by others under the inter-patient protocol.",
         "**Gap 2 - Explanations are seldom combined with patient-independent evaluation** [8], [3], [22], [25], and "
         "are rarely validated [2], [3].",
         "**Gap 3 - Robustness of explanations under realistic noise is not tested** [5], [30], [33].",
         "**Gap 4 - Minority classes (S, F) remain weak on new patients** [11], [14], [15]."])
para("This report addresses Gap 1 and part of Gap 4; Gaps 2 and 3 are the subject of the remaining work.")

# ------------------------------------------------------------ Chapter 3
h1(3, "Proposed Methodology")
para("Figure 3.1 summarises the workflow. Blue stages reproduce the base paper exactly; orange stages are our "
     "extensions, each added as a single change so that its effect can be measured.")
figure("fig_workflow.png", "Figure 3.1: Workflow of the reproduction and its extensions")

h2("3.1 Dataset Preparation")
h3("3.1.1 The MIT-BIH Arrhythmia Database")
para("The MIT-BIH Arrhythmia Database [41] contains 48 half-hour two-lead ambulatory ECG recordings from 47 "
     "patients, sampled at 360 Hz, with every beat annotated by cardiologists. Following [39], lead II (MLII) is "
     "used. Records 102 and 104 have no MLII lead; for them the first channel is used so that all 48 records are "
     "kept, as in the paper.")
h3("3.1.2 Pre-processing and Beat Segmentation")
bullets(["**Scaling:** each record is z-scored (mean 0, standard deviation 1), our reading of \"the same mean and "
         "standard deviation\" in [39].",
         "**R-peak detection:** the XQRS detector of the WFDB package, as in [39].",
         "**Segmentation:** 180 samples (0.5 s) centred on each detected R peak, 90 before and 90 after; windows "
         "crossing the start or end of a record are dropped.",
         "**Labelling:** a window is kept only if it contains exactly one annotation; that annotation's symbol is "
         "mapped to its AAMI class (Table 3.1). Beats with no or several annotations, and unknown (Q) beats, are "
         "dropped."])
table("Table 3.1: Mapping of MIT-BIH annotation symbols to AAMI classes",
      ["AAMI class", "MIT-BIH symbols", "Meaning"],
      [["N", "N, L, R, e, j", "normal, left/right bundle-branch block, atrial escape, nodal escape"],
       ["S", "A, a, J, S", "atrial premature, aberrated atrial premature, nodal premature, supraventricular premature"],
       ["V", "V, E", "premature ventricular contraction, ventricular escape"],
       ["F", "F", "fusion of ventricular and normal beat"]],
      widths=[0.9, 1.3, 3.5], font=10)
h3("3.1.3 Matching the Paper's Class Counts")
para("The paper does not state how detected R peaks are matched to annotations, so five matching rules were "
     "implemented and compared with Table 1 of [39] (Table 3.2). Rule E (exactly one annotation of any symbol in "
     "the window) gives the closest match, with a total absolute difference of 469 beats, and is used throughout.")
table("Table 3.2: Class counts of five label-matching rules against the paper",
      ["Variant", "N", "S", "V", "F", "Total"],
      [["**Paper, Table 1 [39]**", "89,694", "2,814", "6,487", "779", "99,774"],
       ["A: annotation R peaks, no XQRS", "90,608", "2,781", "7,235", "802", "101,426"],
       ["B: XQRS, nearest annotation <= 0.05 s", "90,369", "2,695", "5,562", "794", "99,420"],
       ["C: XQRS, nearest annotation <= 0.10 s", "90,419", "2,695", "6,656", "795", "100,565"],
       ["D: XQRS, exactly one beat annotation", "90,714", "2,696", "6,655", "795", "100,860"],
       ["**E: XQRS, exactly one annotation (chosen)**", "**90,005**", "**2,658**", "**6,489**", "**779**",
        "**99,931**"]],
      widths=[2.4, 0.7, 0.6, 0.6, 0.5, 0.8], font=9.5)
para("V (+2 beats) and F (exact) agree almost perfectly and N differs by 0.35%. S is 156 beats (5.5%) short. The "
     "database contains only 2,781 S annotations in total, fewer than the paper's 2,814, which indicates that the "
     "paper counted beats per detected R peak, so that some annotations were counted twice; this difference is "
     "recorded as a deviation.")
figure("fig_class_counts.png", "Figure 3.2: Beats per class: the paper's Table 1 against our dataset", width=4.8)
h3("3.1.4 Beat Visualisation")
figure("fig_example_beats.png", "Figure 3.3: Twenty random beats of each class (blue) and the class median (black)")
para("N and S beats have similar shapes, which is why S is hard to recognise from shape alone. V beats are wide and "
     "vary strongly between patients. F beats lie between N and V.")

h2("3.2 Data Splitting Protocols")
h3("3.2.1 Intra-patient Split (the Paper's Protocol)")
para("Following [39], the 99,931 beats are split at random, stratified by class, into 75% training-plus-validation "
     "and 25% test (seed 42). As with Keras' validation_split = 0.2, the last 20% of the training part is used for "
     "validation.")
h3("3.2.2 Inter-patient Split (Our Extension)")
para("The 22 DS1 records form the training-plus-validation set and the 22 DS2 records the test set [40]. The four "
     "paced records (102, 104, 107, 217) belong to neither. Everything else, including the 20% validation rule, "
     "is kept as in the paper, so that the split is the **only** change.")
figure("fig_split.png", "Figure 3.4: The two protocols. (a) Every record contributes beats to both sets. "
       "(b) Each record belongs to exactly one set")
table("Table 3.3: Number of beats in each partition",
      ["Protocol", "Train", "Validation", "Test", "Test N / S / V / F"],
      [["Intra-patient (paper)", f"{M['intra']['split_sizes']['train']:,}", f"{M['intra']['split_sizes']['val']:,}",
        f"{M['intra']['split_sizes']['test']:,}", " / ".join(f"{ti['support'][c]:,}" for c in CLS)],
       ["Inter-patient (DS1 -> DS2)", f"{M['A']['split_sizes']['train']:,}", f"{M['A']['split_sizes']['val']:,}",
        f"{M['A']['split_sizes']['test']:,}", " / ".join(f"{ta['support'][c]:,}" for c in CLS)]],
      widths=[1.7, 0.75, 0.85, 0.75, 1.65], font=10)
h3("3.2.3 Class Imbalance")
para("About 90% of beats are N, so an unweighted model can score well by rarely predicting the other classes. As in "
     "[39], class weights are used in the loss, computed with the \"balanced\" rule w_c = n / (K * n_c) from the "
     "training-plus-validation labels only, where n is the number of beats, K = 4 the number of classes and n_c "
     "the beats of class c. For the intra-patient split this gives " +
     ", ".join(f"{c} = {M['intra']['class_weights'][str(i)]:.2f}" for i, c in enumerate(CLS)) +
     "; an F beat therefore counts about 115 times as much as an N beat.")

h2("3.3 Base Model: Reproduction of Ahmed et al. (2023)")
h3("3.3.1 Architecture")
para("The network follows Algorithm 1 and Table 2 of [39] (Figure 3.5). Three identical blocks each apply two "
     "one-dimensional convolutions (128 filters, kernel size 10, ReLU), max-pooling of size 2, dropout of 0.2 and "
     "batch normalisation. The output is flattened and passed to a 512-unit dense layer, dropout and a 4-way "
     "softmax.")
figure("fig_architecture.png", "Figure 3.5: Architecture of the reproduced 1D-CNN [39] and our RR branch (orange)")
para("With no padding, each convolution shortens the signal by 9 samples and each pooling halves it: 180 -> 171 "
     "-> 162 -> 81 (block A) -> 72 -> 63 -> 31 (block B) -> 22 -> 13 -> 6 (block C), giving 6 x 128 = 768 "
     "features. Table 3.4 counts the parameters; the total, 1,218,564, matches the paper's model.")
table("Table 3.4: Layer-by-layer parameter count of the reproduced model",
      ["Layer", "Output shape", "Parameters", "How"],
      [["Conv1D A1", "171 x 128", "1,408", "10 x 1 x 128 + 128"],
       ["Conv1D A2, B1, B2, C1, C2 (each)", "-", "163,968", "10 x 128 x 128 + 128"],
       ["BatchNorm x 3", "-", "1,536", "3 x 4 x 128"],
       ["Dense 512", "512", "393,728", "768 x 512 + 512"],
       ["Dense 4 (softmax)", "4", "2,052", "512 x 4 + 4"],
       ["**Total**", "", "**1,218,564**", "1,408 + 5 x 163,968 + 1,536 + 393,728 + 2,052"]],
      widths=[1.9, 0.9, 0.9, 2.0], font=10)
h3("3.3.2 Training Configuration")
table("Table 3.5: Training settings (identical for every run in this report)",
      ["Setting", "Value", "Source"],
      [["Loss", "Sparse categorical cross-entropy, class-weighted", "[39], Algorithm 1"],
       ["Optimiser", "Adam, learning rate 0.001, decay 1e-6", "[39], Algorithm 1"],
       ["Batch size / epochs", "512 / 500", "[39], Table 2"],
       ["Weights evaluated", "after the final epoch (no early stopping)", "[39] mentions none"],
       ["Random seed", "42", "our choice"]],
      widths=[1.5, 2.8, 1.4], font=10)
h3("3.3.3 Deviations and Interpretations")
para("Wherever [39] is silent or ambiguous, the simplest standard choice was made and recorded (Table 3.6). A "
     "reproduction is credible when every such choice is listed, not when the numbers agree to the last digit.")
table("Table 3.6: Points where the paper is silent and the choice we made",
      ["Topic", "Paper", "Our choice"],
      [["Peak-to-label matching", "not described", "exactly one annotation in the window (rule E)"],
       ["Records 102, 104", "\"lead II of 48 records\"", "first channel (no MLII available)"],
       ["Scaling", "\"same mean and standard deviation\"", "z-score of the whole record"],
       ["Filtering", "\"noise-attenuated\", no filter given", "no filter"],
       ["Split seed", "not given", "42"],
       ["Class-weight formula", "\"class-weight technique\"", "scikit-learn \"balanced\""],
       ["Learning-rate decay", "Keras 2 argument decay = 1e-6", "identical formula lr / (1 + 1e-6 x step) in Keras 3"],
       ["Padding, pool stride", "not given", "Keras defaults (valid, stride 2)"],
       ["Software / hardware", "Keras 2, GTX 1070", "Keras 3, Tesla T4 (GPU results are not bit-exact)"]],
      widths=[1.5, 2.0, 2.2], font=9.5)

h2("3.4 Proposed Extensions")
para("Every extension is added on top of the previous run and changes one thing, so its effect can be read directly "
     "from consecutive rows of the results tables.")
h3("3.4.1 Extension A: Inter-patient Evaluation")
para("The model, training settings and data are identical to the reproduction; only the split changes to DS1 -> "
     "DS2 (Section 3.2.2). This measures how much of the paper's result transfers to unseen patients.")
h3("3.4.2 Extension B: RR-interval Features")
para("For every beat, four intervals are measured from the detected R peaks: pre (RR before the beat), post (RR "
     "after it), local (mean of the last 10 pre-RR values) and mean (the record's mean RR). Five ratios are formed:")
table("Table 3.7: The five RR features",
      ["#", "Feature", "Meaning"],
      [["1", "pre / mean", "did the beat come early for this patient? (premature beats < 1)"],
       ["2", "post / mean", "was there a pause after it?"],
       ["3", "local / mean", "is the heart currently faster or slower than usual?"],
       ["4", "pre / local", "early compared with the last few seconds?"],
       ["5", "post / pre", "the compensatory-pause pattern (short then long)"]],
      widths=[0.3, 1.3, 4.1], font=10)
para("Dividing by the patient's own mean RR removes the personal heart rate: a ratio of 0.7 means \"30% early\" for "
     "every patient. For example, if a patient's mean RR is 0.80 s and a beat follows its predecessor after 0.56 s, "
     "pre/mean = 0.56 / 0.80 = 0.70. Figure 3.6 shows that this single feature already separates S and V beats "
     "from N beats in our data.")
figure("fig_rr_by_class.png", "Figure 3.6: Distribution of the pre-RR / mean-RR feature for each class", width=4.8)
para("In the network (Figure 3.5, orange), the five features pass through a 16-unit dense layer and are "
     "concatenated with the 768 CNN features before the 512-unit layer. This adds 8,288 parameters (96 in the RR "
     "layer and 16 x 512 = 8,192 in the dense layer), for 1,226,852 in total.")
h3("3.4.3 Proposed Model P1: Template-difference Channel")
para("Extension A fails mainly because the network learns the beat shapes of the training patients. For each "
     "record, a template is formed as the median of all its beats; since most beats of nearly every record are "
     "normal, the template approximates that patient's normal beat. A second input channel carries "
     "beat - template, which is close to zero for a beat that is normal for this patient and highlights where an "
     "abnormal beat differs (Figure 3.7). No labels are used; like the mean RR, the template uses only the "
     "patient's own unlabelled beats. One known weakness: in record 232 most beats are S, so its template is an S "
     "beat. The input becomes 180 x 2 (1,228,132 parameters).")
figure("fig_template_idea.png", "Figure 3.7: The template-difference channel for record 119. A normal beat leaves "
       "almost nothing; a V beat leaves a large difference")
h3("3.4.4 Proposed Model P2: Neighbouring-beat Context")
para("Cardiologists judge a beat against the beats around it. The previous and the next beat of the same record "
     "are added as two more input channels (180 x 4, 1,230,692 parameters). At the first and last beat of a record "
     "the beat itself is used, so a beat never borrows a neighbour from another patient; a unit test checks this.")
h3("3.4.5 Proposed Model P3: Data Augmentation")
para("During training only, each beat is multiplied by a random factor in [0.8, 1.2], shifted by a random baseline "
     "offset in [-0.1, 0.1], and Gaussian noise with standard deviation 0.05 is added. This imitates differences in "
     "QRS amplitude and baseline between patients. At test time beats are unchanged, and no parameters are added.")

h2("3.5 Implementation of the Proposed System")
h3("3.5.1 Software Organisation")
table("Table 3.8: Main program files (code/recreated_paper/)",
      ["File", "Purpose"],
      [["build_dataset.py", "reads MIT-BIH, z-scores, runs XQRS, cuts and labels 180-sample beats"],
       ["add_rr_features.py", "computes the five RR features for every beat"],
       ["model.py", "the paper's 1D-CNN; optional RR branch, extra channels and augmentation"],
       ["train.py", "splits, class weights, training, evaluation, figures and metrics.json"],
       ["kaggle_train*.ipynb", "GPU drivers for the paper run, extensions A/B and proposed models P1-P3"],
       ["test_recreated.py", "9 unit tests (dataset, splits, parameter count, no patient overlap, inputs)"]],
      widths=[1.7, 4.0], font=10)
h3("3.5.2 Training Procedure")
para("The dataset and code are packaged as a private Kaggle dataset. A notebook installs the dependencies, runs "
     "train.py for each configuration on a Tesla T4 GPU and stores a results archive after every run. Training "
     "took about 7.8 s per epoch for the intra-patient run (65 minutes for 500 epochs) and about 5.2 s per epoch for "
     "the inter-patient runs.")
h3("3.5.3 Pseudocode of the Complete Pipeline")
code = ("for each of the 48 MIT-BIH records:\n"
        "    x <- lead II signal, z-scored\n"
        "    peaks <- XQRS(x)\n"
        "    for each peak r:  window <- x[r-90 : r+90]\n"
        "        keep window only if it contains exactly one annotation\n"
        "        label <- AAMI class of that annotation\n"
        "RR <- five RR ratios per beat (Table 3.7)\n"
        "split <- random 75/25 (intra)  or  DS1 / DS2 (inter)\n"
        "weights <- balanced class weights from the training labels\n"
        "model <- 1D-CNN [39] (+ RR branch, + extra channels, + augmentation)\n"
        "train 500 epochs, Adam(0.001, decay 1e-6), batch 512\n"
        "evaluate the final weights once on the test set")
p = d.add_paragraph(); p.paragraph_format.line_spacing = 1.0; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run(code); r.font.name = "Consolas"; r.font.size = Pt(9.5)

h2("3.6 Performance Evaluation Metrics")
para("For each class c, with TP, FP and FN the true positives, false positives and false negatives:")
bullets(["**Precision** = TP / (TP + FP): of the beats predicted as c, the share that really are c.",
         "**Recall (sensitivity)** = TP / (TP + FN): of the real c beats, the share that are found.",
         "**F1-score** = 2 x Precision x Recall / (Precision + Recall).",
         "**Macro F1** = the unweighted mean of the four class F1-scores, the headline metric of this report, "
         "because accuracy is dominated by the N class (about 90% of beats).",
         "**AUC**: area under the one-vs-rest ROC curve of each class; **accuracy**: share of all beats correct."])
para("The test set is used once, at the end; no setting is chosen by looking at test results.")

# ------------------------------------------------------------ 3.7 Results
h2("3.7 Results and Discussion")
h3("3.7.1 Reproduction of the Base Paper (Intra-patient)")
pt = {"precision": [1.00, 0.90, 0.98, 0.85, 0.93], "recall": [1.00, 0.93, 0.97, 0.85, 0.94],
      "f1": [1.00, 0.92, 0.98, 0.85, 0.93], "auc": [1.00, 1.00, 1.00, 0.99, 1.00]}
rows = []
for k, lab in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("auc", "AUC")):
    rows.append([lab + " (paper)"] + [f"{v:.2f}" for v in pt[k]])
    rows.append([lab + " (ours)"] + [f2(ti[k][c]) for c in CLS + ["macro"]])
rows.append(["Accuracy (paper / ours)", "", "", "", "", f"0.99 / {ti['accuracy']:.3f}"])
table("Table 3.9: Test results of the reproduction against Table 3 of [39] (intra-patient, seed 42)",
      ["Metric", "N", "S", "V", "F", "Macro"], rows, widths=[1.9, 0.75, 0.75, 0.75, 0.75, 0.9], font=10)
figure("fig_paper_vs_ours.png", "Figure 3.8: Per-class precision, recall and F1 of the paper and of our reproduction")
para(f"Accuracy ({ti['accuracy']:.3f}) and macro F1 ({ti['f1']['macro']:.3f}) agree with the paper's 0.99 and 0.93 "
     f"to two decimal places, and every per-class value lies within 0.05 of the paper. The largest gap is S recall "
     f"({ti['recall']['S']:.3f} against 0.93), consistent with our 156 fewer S training beats. **The reproduction is "
     f"therefore considered successful.**")
c1, c2 = d.add_table(rows=1, cols=2).rows[0].cells
for cell, f, cap in ((c1, "cm_intra.png", "(a) confusion matrix"), (c2, "curves_intra.png", "(b) training curves")):
    cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.add_run().add_picture(str(FIG / f), width=Inches(2.7 if "cm" in f else 3.0))
    cell.add_paragraph(cap).alignment = WD_ALIGN_PARAGRAPH.CENTER
d.add_paragraph("Figure 3.9: Reproduction run (intra-patient): (a) test confusion matrix, (b) accuracy and loss per "
                "epoch", style="Figure Caption")

h3("3.7.2 Extension A: the Same Model on Unseen Patients")
cm = ta["confusion_matrix"]
nN = ta["support"]["N"]; wrongN = nN - cm[0][0]
para(f"Changing only the split reduced macro F1 from {ti['f1']['macro']:.3f} to **{ta['f1']['macro']:.3f}** "
     f"(Table 3.10). The confusion matrix (Figure 3.10a) shows two failure modes. First, {wrongN:,} of the "
     f"{nN:,} normal test beats ({100 * wrongN / nN:.1f}%) were labelled as another class, mostly S and V, so "
     f"precision for every minority class collapsed. Second, only {cm[1][1]:,} of {ta['support']['S']:,} S beats "
     f"were found (recall {ta['recall']['S']:.2f}). The network had learnt what the training patients' beats look "
     f"like rather than what makes a beat abnormal; on new patients a normal beat of unfamiliar shape looks "
     f"abnormal, and an S beat, whose shape is nearly normal, looks normal. F beats were almost never recognised "
     f"(F1 {ta['f1']['F']:.3f}) because nearly all F beats come from one training record (208) and one test "
     f"record (213).")

h3("3.7.3 Extension B: Effect of RR Features")
cmb = tb["confusion_matrix"]; wrongNb = tb["support"]["N"] - cmb[0][0]
para(f"Adding the five RR features raised macro F1 to **{tb['f1']['macro']:.3f}** (+{tb['f1']['macro'] - ta['f1']['macro']:.3f}). "
     f"The largest gain is in S: F1 {ta['f1']['S']:.3f} -> {tb['f1']['S']:.3f}, recall {ta['recall']['S']:.2f} -> "
     f"{tb['recall']['S']:.2f} ({cmb[1][1]:,} of {tb['support']['S']:,} found). Normal beats wrongly flagged fell "
     f"from {wrongN:,} to {wrongNb:,} ({100 * wrongNb / tb['support']['N']:.1f}%). Timing is exactly the information "
     f"a single-beat CNN cannot see, and normalising it by each patient's own rhythm makes it transfer to new "
     f"patients. F remains weak (F1 {tb['f1']['F']:.3f}).")
c1, c2 = d.add_table(rows=1, cols=2).rows[0].cells
for cell, f, cap in ((c1, "cm_inter.png", "(a) A: inter-patient"), (c2, "cm_inter_rr.png", "(b) B: inter-patient + RR")):
    cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.add_run().add_picture(str(FIG / f), width=Inches(2.7))
    cell.add_paragraph(cap).alignment = WD_ALIGN_PARAGRAPH.CENTER
d.add_paragraph("Figure 3.10: Test confusion matrices on the 22 unseen DS2 patients", style="Figure Caption")


def res_row(name, prot, mm, params):
    t = mm["metrics"]["test"]
    return [name, prot, f"{params:,}", f"{t['accuracy']:.3f}", f2(t["f1"]["macro"])] + [f2(t["f1"][c]) for c in CLS] + \
        [f"{t['recall']['S']:.2f}"]


rows = [res_row("Paper model", "intra", M["intra"], M["intra"]["params"]),
        res_row("A: paper model", "inter", M["A"], M["A"]["params"]),
        res_row("B: A + RR", "inter", M["B"], M["B"]["params"])]
for k, lab in (("P1", "P1: B + template"), ("P2", "P2: P1 + context"), ("P3", "P3: P2 + augment")):
    rows.append(res_row(lab, "inter", P[k], P[k]["params"]) if P[k] else
                [lab, "inter", "-", "pending", "pending", "", "", "", "", ""])
table("Table 3.10: Test results of all runs (seed 42). Intra- and inter-patient rows must not be compared as equals",
      ["Model", "Protocol", "Params", "Acc", "Macro F1", "F1 N", "F1 S", "F1 V", "F1 F", "Rec S"], rows,
      widths=[1.3, 0.55, 0.75, 0.45, 0.55, 0.45, 0.45, 0.45, 0.45, 0.45], font=8.5)
figure("fig_f1_comparison.png", "Figure 3.11: Per-class and macro F1 of the reproduction (intra-patient) and of "
       "extensions A and B (inter-patient)")

h3("3.7.4 Proposed Model (P1-P3)")
if not DONE:
    para("The three proposed variants (Sections 3.4.3-3.4.5) are implemented and unit-tested, and were training on "
         "Kaggle at the time of writing. Their results will be added to Table 3.10 and presented at the evaluation.")
else:
    def wrongN(t):
        return t["support"]["N"] - t["confusion_matrix"][0][0]
    rows = [["B: A + RR", f2(tb["f1"]["macro"])] + [f2(tb["f1"][c]) for c in CLS] +
            [f"{tb['recall']['S']:.2f}", f"{wrongN(tb):,}"]]
    for k, lab in (("P1", "P1: B + template"), ("P2", "P2: P1 + context"), ("P3", "P3: P2 + augment")):
        if P[k]:
            t = ptest(k)
            rows.append([lab, f2(t["f1"]["macro"])] + [f2(t["f1"][c]) for c in CLS] +
                        [f"{t['recall']['S']:.2f}", f"{wrongN(t):,}"])
        else:
            rows.append([lab, "pending", "", "", "", "", "", ""])
    table("Table 3.11: Proposed variants against B (inter-patient, seed 42)",
          ["Model", "Macro F1", "F1 N", "F1 S", "F1 V", "F1 F", "Rec S", "N beats wrongly flagged"], rows,
          widths=[1.4, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0], font=9)
    b = tb["f1"]["macro"]
    best = max(DONE, key=lambda k: ptest(k)["f1"]["macro"])
    if ptest(best)["f1"]["macro"] > b:
        para(f"The best proposed variant is {best}, with inter-patient macro F1 {ptest(best)['f1']['macro']:.3f} "
             f"against {b:.3f} for B.")
    else:
        para(f"**Neither shape-based extension has yet improved on B** (macro F1 {b:.3f}); this is reported as a "
             f"negative result. The per-class picture, however, shows a clear trade-off rather than a simple failure:")
        lines = []
        if P["P1"]:
            t1 = ptest("P1")
            lines.append(f"**P1 (template)** raised V F1 from {f2(tb['f1']['V'])} to {f2(t1['f1']['V'])} and halved "
                         f"the normal beats wrongly flagged ({wrongN(tb):,} -> {wrongN(t1):,}), but S recall fell from "
                         f"{tb['recall']['S']:.2f} to {t1['recall']['S']:.2f}, so macro F1 dropped to "
                         f"{f2(t1['f1']['macro'])}.")
        if P["P2"]:
            t2 = ptest("P2")
            lines.append(f"**P2 (+ neighbouring beats)** recovered most of the loss (macro F1 {f2(t2['f1']['macro'])}). "
                         f"It has the best N and F results of all inter-patient runs (F1 F {f2(t2['f1']['F'])} "
                         f"against {f2(tb['f1']['F'])} for B), V F1 of {f2(t2['f1']['V'])} (B: {f2(tb['f1']['V'])}) "
                         f"and the fewest false alarms ({wrongN(t2):,}), but S recall stays low "
                         f"({t2['recall']['S']:.2f}).")
        if not P["P3"]:
            lines.append("**P3 (+ augmentation)** had not finished at the time of writing.")
        bullets(lines)
        # post-hoc analysis per record (test predictions; NOT used to choose anything)
        import numpy as np
        from sklearn.metrics import f1_score
        dd = np.load(RP / "data" / "ahmed2023_beats.npz")
        rec, yall = dd["record"], dd["y"]

        def rec_stats(run_dir):
            pz = np.load(Path(run_dir) / "test_predictions.npz")
            yt, pr, r = pz["y_true"], pz["prob"].argmax(1), rec[pz["index"]]
            srec = {R: float((pr[(r == R) & (yt == 1)] == 1).mean()) for R in (232, 222)}
            keep = r != 232
            return srec, float(f1_score(yt[keep], pr[keep], average="macro"))

        stats = {"B": rec_stats(RUN_DIRS["B"])}
        for k in DONE:
            stats[k] = rec_stats(Path(glob.glob(str(RP / "results-*" / ("*" + {"P1": "_tpl_kaggle", "P2": "_tpl_ctx_kaggle",
                                 "P3": "_tpl_ctx_aug_kaggle"}[k])))[-1]))
        n232 = int(((rec == 232) & (yall == 1)).sum()); nN232 = int(((rec == 232) & (yall == 0)).sum())
        nS2 = tb["support"]["S"]
        para(f"**Cause of the S drop: record 232.** A per-record analysis of the test predictions (used only to "
             f"understand the result, not to choose anything) shows that one DS2 record dominates the S class: record "
             f"232 contains {n232:,} of the {nS2:,} S test beats ({100 * n232 / nS2:.0f}%) and only {nN232} N beats. "
             f"Its median beat, the \"template\", is therefore an S beat, so in the template-difference channel its S "
             f"beats look normal for this patient. This is exactly the weakness noted in Section 3.4.3.")
        rows = [["S recall in record 232"] + [f"{stats[k][0][232]:.2f}" for k in stats],
                ["S recall in record 222"] + [f"{stats[k][0][222]:.2f}" for k in stats],
                ["Macro F1, all DS2 records"] + [f2(tb["f1"]["macro"])] + [f2(ptest(k)["f1"]["macro"]) for k in DONE],
                ["Macro F1 without record 232 (analysis only)"] + [f"{stats[k][1]:.3f}" for k in stats]]
        table("Table 3.12: Per-record analysis of the S drop (post-hoc, not used for model selection)",
              ["", "B"] + list(DONE), rows, widths=[2.6] + [0.8] * (1 + len(DONE)), font=10)
        bestx = max(stats, key=lambda k: stats[k][1])
        para(f"Without record 232 the ranking reverses: {bestx} reaches {stats[bestx][1]:.3f} against "
             f"{stats['B'][1]:.3f} for B. The shape channels therefore help on most patients, and the loss comes from "
             f"the template being wrong for a patient whose beats are mostly abnormal. Record 232 cannot simply be "
             f"removed from the test set, because that would be choosing the test data after seeing results. Instead, "
             f"the next experiment fixes the template itself without using labels: build it only from beats whose "
             f"rhythm is regular (pre-RR / mean RR close to 1), so that early S beats are excluded from the template.")

h3("3.7.5 Earlier Experiments")
para("Before the reproduction, two other pipelines were built. They are summarised here for completeness; their "
     "numbers are **not** directly comparable with Table 3.10 because the data and training rules differ.")
bullets(["**Mid-semester (V1, V2):** pre-segmented Kaggle MIT-BIH beats [35] (187 samples at 125 Hz, 5 classes, "
         "intra-patient). Baseline 1D-CNN: 94.41% accuracy, 76.29% macro F1; final residual CNN: 98.41% accuracy, "
         "91.10% macro F1.",
         "**Own raw-MIT-BIH pipeline:** 100,630 beats, band-pass filtered, 252-sample windows, square-root class "
         "weights, epoch chosen on validation macro F1. Intra-patient: 88.5-93.0% macro F1. Inter-patient: CNN "
         "37.5%, ResNet 43.8%, CNN-LSTM + RR 44.8%, RR-only logistic regression 47.4%, CNN + RR 52.7%."])
para("Both pipelines show the same pattern as the reproduction: high intra-patient scores, a large drop on unseen "
     "patients, and RR features as the most helpful single addition.")

h3("3.7.6 Limitations")
bullets(["All results come from one training run (seed 42). GPU training is not bit-exact, so a repeat may differ "
         "slightly.",
         "Records 201 and 202 come from the same patient but lie in DS1 and DS2 respectively, a small known leak of "
         "the standard split.",
         "Validation inside DS1 uses random beats (the paper's rule). It is not used for any decision, because the "
         "final-epoch weights are evaluated.",
         "The F class cannot be learnt across patients with this split, because almost all F beats belong to one "
         "patient in each half.",
         "Our dataset has 156 fewer S beats than the paper's (Section 3.1.3)."])

h2("3.8 Summary of Methodology and Results")
table("Table 3.13: The project so far in one table",
      ["Step", "What changed", "Tested on", "Macro F1"],
      [["Reproduction", "nothing (the paper as published)", "random beats (intra)", f2(ti["f1"]["macro"])],
       ["A", "split only", "unseen patients (inter)", f2(ta["f1"]["macro"])],
       ["B", "+ 5 RR features", "unseen patients (inter)", f2(tb["f1"]["macro"])],
       ["P1", "B + template-difference channel", "unseen patients (inter)",
        f2(ptest("P1")["f1"]["macro"]) if P["P1"] else "pending"],
       ["P2", "P1 + neighbouring beats", "unseen patients (inter)",
        f2(ptest("P2")["f1"]["macro"]) if P["P2"] else "pending"],
       ["P3", "P2 + augmentation", "unseen patients (inter)",
        f2(ptest("P3")["f1"]["macro"]) if P["P3"] else "pending"]],
      widths=[1.1, 2.3, 1.5, 0.8], font=10)

# ------------------------------------------------------------ Chapter 4
h1(4, "Conclusion and Future Scope")
h2("4.1 Conclusion")
para(f"The 1D-CNN of Ahmed et al. (2023) was reproduced from its published description on the raw MIT-BIH "
     f"database. Under the paper's own random beat split, our model reached accuracy {ti['accuracy']:.3f} and macro "
     f"F1 {ti['f1']['macro']:.3f}, matching the reported 0.99 and 0.93. The dataset matched the paper's class counts "
     f"closely, and every interpretation of the paper was documented.")
para(f"Testing the identical model on 22 unseen patients reduced macro F1 to {ta['f1']['macro']:.3f}, showing that "
     f"the published figure measures recognition of patients already seen rather than diagnosis of new ones. "
     f"Adding five patient-normalised RR-interval features raised inter-patient macro F1 to {tb['f1']['macro']:.3f}, "
     f"mainly by recovering supraventricular beats, whose defining property is timing. " + proposed_sentence())
h2("4.2 Future Scope")
table("Table 4.1: Plan for the remaining work",
      ["Period", "Work", "Objective"],
      [["Dec 2026", "RR-gated template (built from regular-rhythm beats only); finish P3; epoch selection on "
        "held-out patients; choose the proposed model", "2"],
       ["Jan 2027", "Grad-CAM and Gradient SHAP on the reproduced and proposed models; region share over P wave, "
        "QRS and T wave per class; deletion test of faithfulness", "3"],
       ["Feb 2027", "NSTDB muscle-artefact noise at 18, 6 and 0 dB: F1 and explanation stability; MC-dropout "
        "uncertainty", "4"],
       ["Mar 2027", "External test on the INCART database (resampled to 360 Hz) with no retraining", "4"],
       ["Apr 2027", "Streamlit dashboard: select a record, view predictions, explanations and uncertainty", "5"],
       ["May 2027", "Final report and presentation", "-"]],
      widths=[0.9, 4.2, 0.6], font=10)
para("The main open question is whether the proposed model's improvement on unseen patients is reflected in its "
     "explanations: a patient-independent model should place its attention on the QRS shape and on the RR features "
     "rather than on patient-specific details. Answering this links Objective 2 to Objective 3 and is the "
     "contribution the remaining work aims at.")

# ------------------------------------------------------------ References
h1(None, "References")
refs = [
    "Q. Xiao, K. Lee, S. A. Mokhtar, I. Ismail, A. L. bin Md Pauzi, Q. Zhang, and P. Y. Lim, \"Deep learning-based ECG arrhythmia classification: A systematic review,\" Applied Sciences, vol. 13, Art. no. 4964, 2023.",
    "N. N. Kulkarni, Nagaraja G. S., B. G. Sudarshan, and Yeriswamy M. C., \"Recent advances in deep learning based arrhythmia classification using ECG and PPG signals: A systematic review,\" Discover Computing, vol. 29, Art. no. 666, 2026.",
    "J. Beck and A. John, \"Explainable AI (XAI) for arrhythmia detection from electrocardiograms,\" arXiv:2508.17294, 2025.",
    "G. A. L. Silva, P. H. L. Silva, G. J. P. Moreira, V. L. S. Freitas, J. C. Gertrudes, and E. J. S. Luz, \"A systematic review of ECG arrhythmia classification: Adherence to standards, fair evaluation, and embedded feasibility,\" arXiv:2503.07276, 2025.",
    "B. A. Hassoon, S. Xiong, M. A. Hasson, R. Salahudeen, A. O. Abdulsalami, and T. Khan, \"Dual-branch bidirectional attention fusion of temporal and hierarchical representations for robust ECG arrhythmia classification,\" Expert Systems with Applications, vol. 331, Art. no. 133409, 2026.",
    "Z. Ebrahimi, M. Loni, M. Daneshtalab, and A. Gharehbaghi, \"A review on deep learning methods for ECG arrhythmia classification,\" Expert Systems with Applications: X, vol. 7, Art. no. 100033, 2020.",
    "Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, \"Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017-2023,\" Frontiers in Physiology, vol. 14, Art. no. 1246746, 2023.",
    "N. Alamatsaz, L. Tabatabaei, M. Yazdchi, H. Payan, N. Alamatsaz, and F. Nasimi, \"A lightweight hybrid CNN-LSTM explainable model for ECG-based arrhythmia detection,\" Biomedical Signal Processing and Control, vol. 90, Art. no. 105884, 2024.",
    "P. Pramkeaw, W. Leangruttananon, P. Suksomboon, T. Tapianthong, and S. Kitdanarakorn, \"Deep learning-based ECG arrhythmia detection system: A comparative study of CNN, RNN, and LSTM architectures,\" in Proc. 2026 IEEE Int. Conf. Cybernetics and Innovations (ICCI), 2026, doi: 10.1109/ICCI68752.2026.11506504.",
    "Y. Wang and S. Rani, \"Hybrid CNN-LSTM model for ECG-based arrhythmia detection in internet of medical things,\" Discover Internet of Things, vol. 6, Art. no. 7, 2026.",
    "Sa. I. Ibrahim, \"A hybrid deep learning algorithm for ECG-based heart disease classification,\" Scientific Reports, vol. 16, Art. no. 29911, 2026.",
    "S. Qin, L. Han, X. Zhang, Y. Zhang, and N. Li, \"ECG beat classification based on dilated multi-scale ResNet and BiLSTM,\" Measurement Science and Technology, vol. 37, Art. no. 285701, 2026.",
    "K. K. Reddy C., A. Daduvy, V. S. Kaza, M. Shuaib, M. Mohzary, S. Alam, and A. Sheneamer, \"A multi-scale convolutional LSTM-dense network for robust cardiac arrhythmia classification from ECG signals,\" Computers in Biology and Medicine, vol. 191, Art. no. 110121, 2025.",
    "H. El-Ghaish and E. Eldele, \"ECGTransForm: Empowering adaptive ECG arrhythmia classification framework with bidirectional transformer,\" Biomedical Signal Processing and Control, vol. 89, Art. no. 105714, 2024.",
    "S. Huang, S. Chen, Z. Guo, K. Ji, and M. Zhang, \"MSCA-TNet based deep learning method for ECG arrhythmia classification,\" Scientific Reports, vol. 16, Art. no. 28152, 2026, doi: 10.1038/s41598-026-58850-y.",
    "H. Liu, \"A hybrid model combining 1D-CNN and BERT for intelligent ECG arrhythmia classification,\" Scientific Reports, vol. 15, Art. no. 44456, 2025.",
    "D. Kim, K. R. Lee, D. S. Lim, K. H. Lee, J. S. Lee, D.-Y. Kim, and C.-B. Sohn, \"A novel hybrid CNN-transformer model for arrhythmia detection without R-peak identification using stockwell transform,\" Scientific Reports, vol. 15, Art. no. 7817, 2025.",
    "Q. Chen, C. Lian, B. Xu, Q. Zhou, Y. Su, and Z. Zeng, \"Large language model-assisted multi-scale hierarchical classification of ECG signals,\" Knowledge-Based Systems, vol. 324, Art. no. 113807, 2025.",
    "A. Anand, T. Kadian, M. K. Shetty, and A. Gupta, \"Explainable AI decision model for ECG data of cardiac disorders,\" Biomedical Signal Processing and Control, vol. 75, Art. no. 103584, 2022.",
    "M. Lee, J. Lim, and J. Kim, \"ECG-GraphNet: Advanced arrhythmia classification based on graph convolutional networks,\" Heart Rhythm O2, vol. 6, no. 8, pp. 1199-1211, 2025.",
    "J. J. Kolliyil and M. C. Brindise, \"Automated detection of arrhythmias using a novel interpretable feature set extracted from 12-lead electrocardiogram,\" Computers in Biology and Medicine, vol. 189, Art. no. 109957, 2025.",
    "M. A. Talukder, A. S. Talaat, N. J. Muna, A. Alazab, M. Kazi, and U. K. Das, \"An explainable deep learning framework for trustworthy arrhythmia detection from ECG signals,\" Scientific Reports, vol. 15, Art. no. 39496, 2025.",
    "V. Asha, P. Kavitha, R. Sri Gokulam, S. Ciyamala Kushbu, M. Jayashree, and N. Gayathri, \"ECG arrhythmia classification a lightweight, explainable, and web-deployable deep learning framework using knowledge-distilled GAN features and Flask,\" Natural Resources for Human Health, vol. 6, no. 14s, pp. 289-296, 2026.",
    "P. Kavitha and L. Shakkeera, \"An explainable deep learning framework for accurate and automated cardiac arrhythmia classification using electrocardiogram signals,\" Biomedical Signal Processing and Control, vol. 117, Art. no. 109590, 2026.",
    "D. Tenepalli and T. M. Navamani, \"Design of an explainable deep learning framework for ECG-based arrhythmia prediction,\" IEEE Access, vol. 13, pp. 200754-, 2025, doi: 10.1109/ACCESS.2025.3636481.",
    "J.-H. Jang, Y.-Y. Jo, S. Kang, J. M. Son, H. S. Lee, J. Kwon, and M. S. Lee, \"A novel XAI framework for explainable AI-ECG using generative counterfactual XAI (GCX),\" Scientific Reports, vol. 15, Art. no. 23608, 2025.",
    "S. Smigiel, K. Palczynski, and D. Ledzinski, \"ECG signal classification using deep learning techniques based on the PTB-XL dataset,\" Entropy, vol. 23, Art. no. 1121, 2021.",
    "N. A. Mehdi and A. A. Drigh, \"ECG classification on PTB-XL: A data-centric approach with simplified CNN-VAE,\" arXiv:2603.07558, 2026.",
    "Y. Jeong, J. Lee, and M. Shin, \"Enhancing inter-patient performance for arrhythmia classification with adversarial learning using beat-score maps,\" Applied Sciences, vol. 14, Art. no. 7227, 2024.",
    "M. Ashhad, S. Rahmani, M. Fayiz, A. Etemad, and J. Hashemi, \"Uncertainty-aware multi-view arrhythmia classification from ECG,\" arXiv:2506.06342, 2025 (published at IJCNN 2024).",
    "R. S. Pashikanti, A. A. Shinde, and C. Y. Patil, \"Adaptive predictive control-based noise cancellation with deep learning for arrhythmia classification from ECG signals,\" in Proc. 2022 Int. Conf. Intelligent Innovations in Engineering and Technology (ICIIET), 2022, doi: 10.1109/ICIIET55458.2022.9967602.",
    "J. P. Maurya, M. Manoria, and S. Joshi, \"A proposed deep learning model for multichannel ECG noise reduction,\" Discover Artificial Intelligence, vol. 5, Art. no. 65, 2025, doi: 10.1007/s44163-025-00292-y.",
    "W. Zhang, X. Di, G. Wei, S. Geng, Z. Fu, and S. Hong, \"Cardiac arrhythmia classification with rejection of ECG recordings based on uncertainty estimation from deep neural networks,\" Neural Computing and Applications, vol. 36, pp. 4047-4058, 2024.",
    "K. Mallikarjunamallu and S. Khasim, \"Arrhythmia classification using noise filtering and 1D CNN,\" Traitement du Signal, vol. 41, no. 4, pp. 1847-1859, Aug. 2024.",
    "M. Kachuee, S. Fazeli, and M. Sarrafzadeh, \"ECG heartbeat classification: A deep transferable representation,\" in Proc. IEEE Int. Conf. Healthcare Informatics (ICHI), 2018, pp. 443-444.",
    "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual explanations from deep networks via gradient-based localization,\" in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618-626.",
    "S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 4765-4774.",
    "A. A. Ahmed, W. Ali, T. A. A. Abdullah, and S. J. Malebary, \"Classifying cardiac arrhythmia from ECG signal using 1D CNN deep learning model,\" Mathematics, vol. 11, Art. no. 562, 2023.",
    "P. de Chazal, M. O'Dwyer, and R. B. Reilly, \"Automatic classification of heartbeats using ECG morphology and heartbeat interval features,\" IEEE Transactions on Biomedical Engineering, vol. 51, no. 7, pp. 1196-1206, 2004.",
    "G. B. Moody and R. G. Mark, \"The impact of the MIT-BIH Arrhythmia Database,\" IEEE Engineering in Medicine and Biology Magazine, vol. 20, no. 3, pp. 45-50, 2001.",
    "A. L. Goldberger et al., \"PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,\" Circulation, vol. 101, no. 23, pp. e215-e220, 2000.",
    "ANSI/AAMI EC57:2012, \"Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms,\" Association for the Advancement of Medical Instrumentation, 2012.",
]
for i, ref in enumerate(refs, 1):
    p = d.add_paragraph(f"[{i}] {ref}")
    p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.4); p.paragraph_format.first_line_indent = Inches(-0.4)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

# ------------------------------------------------------------ Appendices
page_break()
h1(None, "Appendix A: Selected Source Code")
para("The model definition (code/recreated_paper/model.py, paper part):", after=2)
code = ('inp = keras.Input(shape=(180, 1))\nx = inp\nfor b in range(3):\n'
        '    x = layers.Conv1D(128, 10, activation="relu")(x)\n'
        '    x = layers.Conv1D(128, 10, activation="relu")(x)\n'
        '    x = layers.MaxPooling1D(2)(x)\n    x = layers.Dropout(0.2)(x)\n'
        '    x = layers.BatchNormalization()(x)\nx = layers.Flatten()(x)\n'
        'x = layers.Dense(512, activation="relu")(x)\nx = layers.Dropout(0.2)(x)\n'
        'out = layers.Dense(4, activation="softmax")(x)')
p = d.add_paragraph(); p.paragraph_format.line_spacing = 1.0; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run(code); r.font.name = "Consolas"; r.font.size = Pt(9.5)
para("The RR features (code/recreated_paper/add_rr_features.py):", after=2)
code = ("pre  = RR before each beat;  post = RR after it\n"
        "local = mean of the last 10 pre-RR values;  mean = record mean RR\n"
        "features = [pre/mean, post/mean, local/mean, pre/local, post/pre]")
p = d.add_paragraph(); p.paragraph_format.line_spacing = 1.0; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run(code); r.font.name = "Consolas"; r.font.size = Pt(9.5)

h1(None, "Appendix B: Additional Results")
c1, c2 = d.add_table(rows=1, cols=2).rows[0].cells
for cell, f, cap in ((c1, "curves_inter.png", "(a) A: inter-patient"), (c2, "curves_inter_rr.png", "(b) B: inter-patient + RR")):
    cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.add_run().add_picture(str(FIG / f), width=Inches(2.8))
    cell.add_paragraph(cap).alignment = WD_ALIGN_PARAGRAPH.CENTER
d.add_paragraph("Figure B.1: Training curves of the inter-patient runs. Validation beats come from DS1 patients, so "
                "validation accuracy stays high even though test accuracy on DS2 is much lower", style="Figure Caption")

# Ask Word to refresh the TOC / lists / page numbers when the file is opened
upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
d.settings.element.append(upd)
d.save(OUT)
print("saved", OUT)
print("proposed results found:", {k: bool(v) for k, v in P.items()})
