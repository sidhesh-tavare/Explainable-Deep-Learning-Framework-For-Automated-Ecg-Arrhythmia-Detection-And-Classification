"""Shared pieces of the demo: paths, constants, palette, CSS, chart style and cached loaders (model, beats).
Used by classifier.py and architecture.py; the entry point is app.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "recreated_paper" / "results"
CODE = HERE.parent
RP = CODE / "recreated_paper"
sys.path.insert(0, str(RP))
RAW = CODE / "data" / "raw" / "mitdb"
P3_DIR = RP / "results" / "results-proposed" / "20261206-093304_seed42_ep500_inter_rr_tpl_ctx_aug_kaggle"
# Copies of the git-ignored files the app needs (model + beat dataset), so the demo also runs when deployed.
# They are byte-identical to code/recreated_paper/{results/...P3.../model.keras, data/*.npz}.
ASSETS = HERE / "assets"
FS, HALF = 360, 90
CLASSES = ["N", "S", "V", "F"]
CLASS_NAME = {"N": "Normal", "S": "Supraventricular ectopic", "V": "Ventricular ectopic", "F": "Fusion"}
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
RR_NAMES = ["pre / mean", "post / mean", "local / mean", "pre / local", "post / pre"]
RR_MEANING = ["Did it come early for this patient?", "Was there a pause after it?",
              "Is the heart fast or slow right now?", "Early compared with the last few seconds?",
              "Short-then-long (compensatory pause)?"]

NAVY, DARK, MID, LIGHT, PALE, WASH = "#0B2545", "#1F4E79", "#2E75B6", "#6FA8DC", "#BDD7EE", "#EAF2FB"
INK, MUTED, LINE = "#14253A", "#5B6B7F", "#E3E8EF"
ERR, OK = "#C0392B", "#1E8449"
CLS_COLOR = {"N": "#6FA8DC", "S": "#E69F00", "V": "#1F4E79", "F": "#8E44AD"}
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }}
h1, h2, h3 {{ color: {NAVY}; }}
.hero {{ background: linear-gradient(115deg, {NAVY} 0%, {DARK} 55%, {MID} 100%); color: #fff; border-radius: 18px;
        padding: 22px 30px 18px; margin-bottom: 16px; box-shadow: 0 6px 18px rgba(11,37,69,.18); }}
.hero .kicker {{ text-transform: uppercase; letter-spacing: .12em; font-size: .78rem; opacity: .8; }}
.hero .title {{ font-size: 2.05rem; font-weight: 800; line-height: 1.2; margin: 4px 0 6px; color: #fff; }}
.chip {{ display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.32);
        border-radius: 999px; padding: 3px 13px; margin: 6px 6px 0 0; font-size: .86rem; color: #fff; }}
.chip.warn {{ background: #F5B041; border-color: #F5B041; color: {NAVY}; font-weight: 700; }}
.chip.good {{ background: #D5F5E3; border-color: #D5F5E3; color: #145A32; font-weight: 700; }}
.kpis {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin: 4px 0 6px; }}
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 12px 16px;
       box-shadow: 0 1px 4px rgba(11,37,69,.06); border-top: 4px solid var(--c); }}
.kpi .l {{ font-size: .74rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.kpi .v {{ font-size: 1.65rem; font-weight: 800; color: {NAVY}; line-height: 1.25; }}
.kpi .s {{ font-size: .82rem; color: {MUTED}; }}
.sec {{ font-size: 1.28rem; font-weight: 800; color: {NAVY}; border-left: 6px solid {MID};
       padding: 2px 0 2px 12px; margin: 26px 0 4px; }}
.sub {{ color: {MUTED}; font-size: .92rem; margin: 0 0 10px 18px; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px;
        box-shadow: 0 1px 4px rgba(11,37,69,.06); }}
.tgrid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
.tcell {{ background: {WASH}; border-radius: 12px; padding: 10px 12px; }}
.tcell .l {{ font-size: .72rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .05em; }}
.tcell .v {{ font-size: 1.2rem; font-weight: 800; color: {NAVY}; }}
.tcell .s {{ font-size: .8rem; color: {MUTED}; }}
.tcell.hi {{ background: #FDEBD0; }}
.verdict {{ border-radius: 14px; padding: 12px 16px; font-size: 1.02rem; margin-top: 6px; }}
.verdict.ok {{ background: #E9F7EF; border: 1px solid #A9DFBF; color: #145A32; }}
.verdict.bad {{ background: #FDEDEC; border: 1px solid #F5B7B1; color: #78281F; }}
.spec {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
.spec td {{ padding: 6px 4px; border-bottom: 1px solid {LINE}; vertical-align: top; }}
.spec td:first-child {{ color: {MUTED}; width: 38%; }}
.spec td:last-child {{ color: {INK}; font-weight: 600; }}
.legend span {{ display: inline-block; margin-right: 14px; font-size: .86rem; color: {INK}; }}
.legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px;
            vertical-align: -1px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def style(fig, height, title=None, **kw):
    """One look for every chart: white card, dark readable text, titles that never clip."""
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family=FONT, color=INK, size=13), hoverlabel=dict(font_family=FONT),
                      margin=dict(l=12, r=12, t=58 if title else 30, b=12), showlegend=False,
                      title=dict(text=f"<b>{title}</b>" if title else None, x=0.01, y=0.97, yanchor="top",
                                 font=dict(size=16, color=NAVY)), **kw)
    fig.update_xaxes(gridcolor=WASH, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=WASH, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTED))
    return fig


def section(title, sub=""):
    st.markdown(f'<div class="sec">{title}</div>' + (f'<div class="sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading P3 model ...")
def load_model():
    import keras
    import model as _model  # noqa: F401  registers BeatAugment etc. so the .keras file loads
    return keras.models.load_model(ASSETS / "p3_model.keras", compile=False)


@st.cache_resource(show_spinner="Building the MC-dropout copy of P3 ...")
def load_mc_model():
    """Same as mc_dropout.py: rebuild P3 with dropout kept ON at test time and copy the trained weights.
    (Calling the model with training=True would also switch on the augmentation layer, so we don't.)"""
    import model as M
    from train import CFG
    mc = CFG["model"]
    net = M.build_model(180, 4, mc["filters"], mc["kernel"], mc["blocks"], mc["pool"], mc["dropout"], mc["dense"],
                        mc_dropout=True, n_rr=5, n_channels=4, augment=True)
    net.set_weights(load_model().get_weights())
    return net


@st.cache_resource(show_spinner="Loading beat dataset ...")
def load_beats():
    d = np.load(ASSETS / "ahmed2023_beats.npz")
    rr = np.load(ASSETS / "ahmed2023_rr.npz")["rr"]
    split = np.load(P3_DIR / "split_indices.npz")
    role = np.full(len(d["y"]), "", dtype=object)
    role[split["train"]] = "training beat"
    role[split["val"]] = "validation beat"
    role[split["test"]] = "test beat (unseen patient)"
    peaks = np.load(ASSETS / "xqrs_peaks.npz")
    return {"X": d["X"], "y": d["y"], "record": d["record"], "r_peak": d["r_peak"], "rr": rr, "role": role,
            "allpeaks": {int(k): peaks[k] for k in peaks.files}}


def _src(rec: int):
    """Local MIT-BIH copy if present (laptop); otherwise stream the record from PhysioNet (deployed app)."""
    if (RAW / f"{rec}.hea").exists():
        return {"record_name": str(RAW / str(rec))}
    return {"record_name": str(rec), "pn_dir": "mitdb"}   # keyword: rdrecord's 2nd positional arg is sampfrom


@st.cache_data(show_spinner=False)
def record_info(rec: int) -> dict:
    """Specification from the PhysioNet header: leads, length, and the '# age sex ...' / medication comments."""
    import wfdb
    h = wfdb.rdheader(**_src(rec))
    info = {"leads": ", ".join(h.sig_name), "fs": h.fs, "minutes": h.sig_len / h.fs / 60}
    com = [c.strip() for c in (h.comments or []) if c.strip()]
    if com:
        parts = com[0].split()
        info["age"] = parts[0] if parts else "?"
        info["sex"] = {"M": "Male", "F": "Female"}.get(parts[1], parts[1]) if len(parts) > 1 else "?"
        info["notes"] = "; ".join(com[1:]) or "-"
    return info


@st.cache_data(show_spinner=False)
def read_signal(rec: int) -> np.ndarray:
    """Same lead and scaling as build_dataset.read_record (MLII, whole-record z-score, no filter)."""
    import wfdb
    r = wfdb.rdrecord(**_src(rec))
    ch = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0
    x = r.p_signal[:, ch].astype(np.float64)
    return ((x - x.mean()) / x.std()).astype(np.float32)


def record_inputs(rec: int):
    from train import build_inputs
    b = load_beats()
    m = b["record"] == rec
    Xin = build_inputs(b["X"][m], b["record"][m], template=True, context=True)   # identical to training
    return m, Xin, b["rr"][m]


@st.cache_data(show_spinner=False)
def record_timing(rec: int):
    """pre/post/local RR in seconds for every kept beat, from ALL XQRS peaks (same as the RR features)."""
    from add_rr_features import record_rr
    b = load_beats()
    allp = b["allpeaks"][rec]
    pre, post, local, mean = record_rr(allp)
    kept = b["r_peak"][b["record"] == rec]
    pos = np.searchsorted(allp, kept)
    return allp, pos, pre[pos], post[pos], local[pos], float(mean)


@st.cache_data(show_spinner="P3 is classifying every beat of this record ...")
def predict_record(rec: int) -> np.ndarray:
    _, Xin, rr = record_inputs(rec)
    return load_model().predict([Xin, rr], batch_size=1024, verbose=0)


@st.cache_data(show_spinner="Running MC dropout (30 passes with dropout on, ~1 min) ...")
def mc_record(rec: int, T: int = 30, seed: int = 42):
    import keras
    keras.utils.set_random_seed(seed)
    _, Xin, rr = record_inputs(rec)
    net = load_mc_model()
    probs = np.stack([net.predict([Xin, rr], batch_size=1024, verbose=0) for _ in range(T)])
    p = probs.mean(0)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return p, ent


@st.cache_data(show_spinner=False)
def headline():
    m = json.loads((P3_DIR / "metrics.json").read_text(encoding="utf-8"))["metrics"]["test"]
    return {"ds2_macro_f1": m["f1"]["macro"]}


