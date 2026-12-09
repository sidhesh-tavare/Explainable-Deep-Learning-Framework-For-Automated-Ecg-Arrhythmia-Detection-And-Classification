"""Page 1 - live beat classifier: P3 on one MIT-BIH record (see app.py for how to run)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import *  # noqa: F401,F403

# --------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"<div style='font-size:1.45rem;font-weight:800;color:{NAVY}'>🫀 ECG beat classifier</div>"
                f"<div style='color:{MUTED};font-size:.88rem;margin:4px 0 14px'>Proposed model <b>P3</b>: CNN + RR "
                "timing + patient template + neighbour beats + augmentation. Trained on MIT-BIH DS1 (seed 42).</div>",
                unsafe_allow_html=True)
    group = st.radio("Patients", ["DS2 · unseen patients (test)", "DS1 · training patients"], index=0)
    recs = DS2 if group.startswith("DS2") else DS1
    default = recs.index(233) if 233 in recs else recs.index(209)   # 233: many V beats; 232 = failure case (S)
    rec = st.selectbox("Record", recs, index=default)
    is_test = rec in DS2
    info = record_info(rec)
    st.markdown(f"""
<div class="card" style="padding:10px 14px;margin-top:6px">
<div style="font-weight:800;color:{NAVY};margin-bottom:4px">Record specification</div>
<table class="spec">
<tr><td>Record</td><td>{rec}</td></tr>
<tr><td>Split</td><td>{"DS2 · unseen patient" if is_test else "DS1 · seen in training"}</td></tr>
<tr><td>Age / sex</td><td>{info.get("age", "?")} / {info.get("sex", "?")}</td></tr>
<tr><td>Leads</td><td>{info["leads"]}<br><span style="color:{MUTED};font-weight:400">model uses MLII</span></td></tr>
<tr><td>Length</td><td>{info["minutes"]:.1f} min · {info["fs"]} Hz</td></tr>
<tr><td>Notes</td><td style="font-weight:400">{info.get("notes", "-")}</td></tr>
</table></div>""", unsafe_allow_html=True)
    st.write("")
    use_mc = st.toggle("MC-dropout uncertainty", value=False,
                       help="Runs P3 30 times with dropout on and averages. The entropy of the average says how "
                            "unsure the model is. Same method as mc_dropout.py. Takes about a minute per record.")
    st.caption(f"Whole DS2 test set: macro F1 **{headline()['ds2_macro_f1']:.3f}** (inter-patient). "
               "Data: MIT-BIH Arrhythmia Database (PhysioNet).")

# ----------------------------------------------------------------------------------------- predictions
b = load_beats()
mask, Xin, rr = record_inputs(rec)
prob = predict_record(rec)
ent = None
if use_mc:
    prob, ent = mc_record(rec)
yt = b["y"][mask]
yp = prob.argmax(1)
peaks = b["r_peak"][mask]
role = b["role"][mask]
x = read_signal(rec)
allp, pos, pre_s, post_s, local_s, mean_rr = record_timing(rec)

counts = {c: int((yt == i).sum()) for i, c in enumerate(CLASSES)}
acc = float((yt == yp).mean())

chips = [f"Record {rec}", f"{info.get('age', '?')} y · {info.get('sex', '?')}", f"{info['minutes']:.0f} min",
         f"{len(yt):,} beats", f"mean heart rate {60 / mean_rr:.0f} bpm"]
st.markdown(
    f"""<div class="hero"><div class="kicker">Explainable ECG arrhythmia detection · proposed model P3</div>
<div class="title">Record {rec} · {"unseen patient" if is_test else "training patient"}</div>
{''.join(f'<span class="chip">{c}</span>' for c in chips)}
<span class="chip {'good' if is_test else 'warn'}">{"Honest inter-patient test" if is_test else
                                                   "Seen in training: not a test"}</span></div>""",
    unsafe_allow_html=True)
if not is_test:
    st.warning("DS1 record: P3 learned from this patient (80% of its beats were training beats, 20% validation). "
               "Scores here show what the model memorised, **not** how it does on new patients. "
               "Pick a DS2 record for an honest test.", icon="⚠️")

cards = [("Beats", f"{len(yt):,}", "kept by the beat detector", NAVY)]
for i, c in enumerate(CLASSES):
    tp = int(((yt == i) & (yp == i)).sum())
    cards.append((f"{c} · {CLASS_NAME[c]}", f"{counts[c]:,}",
                  f"found {tp:,} ({tp / counts[c]:.0%})" if counts[c] else "none in this record", CLS_COLOR[c]))
cards.append(("Agreement", f"{acc:.1%}", "with the cardiologist", OK if acc > 0.9 else ERR))
st.markdown('<div class="kpis">' + "".join(
    f'<div class="kpi" style="--c:{col}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div>'
    f'</div>' for l, v, s, col in cards) + "</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------------- explainer video
VIDEO = HERE / "assets" / "model_ladder_explainer.mp4"
if "show_video" not in st.session_state:
    st.session_state.show_video = False
if st.button("⏹  Hide explainer video" if st.session_state.show_video else "▶  Play explainer video",
             type="primary"):
    st.session_state.show_video = not st.session_state.show_video
    st.rerun()
if st.session_state.show_video:
    if VIDEO.exists():
        st.video(str(VIDEO), autoplay=True)
    else:
        st.error(f"Video not found: {VIDEO}")

# ------------------------------------------------------------------------------------------ ECG strip
section("ECG strip", "Coloured chip above each beat = P3's prediction (red outline = disagrees with the "
                     "cardiologist). Grey letter = cardiologist's label. Hover a dot for details.")
dur = len(x) / FS
c1, c2 = st.columns([5, 1.25])
with c2:
    jump = st.selectbox("Jump to", ["start", "first S beat", "first V beat", "first F beat", "first mistake"])
    win = st.select_slider("Window (s)", [5, 10, 20, 30], value=10)
    st.markdown('<div class="legend">' + "".join(
        f'<span><i style="background:{CLS_COLOR[c]}"></i>{c} {CLASS_NAME[c]}</span><br>' for c in CLASSES)
        + f'<span><i style="background:white;border:2px solid {ERR}"></i>mistake</span></div>',
        unsafe_allow_html=True)
start_default = 0.0
targets = {"first S beat": yt == 1, "first V beat": yt == 2, "first F beat": yt == 3, "first mistake": yt != yp}
if jump in targets:
    if targets[jump].any():
        start_default = max(0.0, peaks[np.flatnonzero(targets[jump])[0]] / FS - win / 3)
    else:
        c2.info(f"No {jump.replace('first ', '')} in this record.")
with c1:
    t0 = st.slider("Start time (s)", 0.0, max(0.0, dur - win), float(min(start_default, dur - win)), step=0.5,
                   key=f"t0_{rec}_{jump}_{win}")

s0, s1 = int(t0 * FS), int(min(len(x), (t0 + win) * FS))
t = np.arange(s0, s1) / FS
vis = np.flatnonzero((peaks >= s0) & (peaks < s1))
fig = go.Figure()
fig.add_trace(go.Scatter(x=t, y=x[s0:s1], mode="lines", line=dict(color=NAVY, width=1.3), hoverinfo="skip"))
for k in vis:
    c = CLASSES[yp[k]]
    wrong = yt[k] != yp[k]
    fig.add_annotation(x=peaks[k] / FS, y=1.13, yref="paper", text=f"<b>{c}</b>", showarrow=False,
                       font=dict(color="white" if c != "N" else NAVY, size=12), bgcolor=CLS_COLOR[c],
                       bordercolor=ERR if wrong else CLS_COLOR[c], borderwidth=3 if wrong else 1, borderpad=3)
    fig.add_annotation(x=peaks[k] / FS, y=1.035, yref="paper", text=CLASSES[yt[k]], showarrow=False,
                       font=dict(color=MUTED, size=11))
if len(vis):
    fig.add_trace(go.Scatter(
        x=peaks[vis] / FS, y=x[peaks[vis]], mode="markers",
        marker=dict(size=10, color=[CLS_COLOR[CLASSES[yp[k]]] for k in vis],
                    line=dict(color=[ERR if yt[k] != yp[k] else "white" for k in vis], width=2.5)),
        customdata=np.array([[int(k), CLASSES[yt[k]], CLASSES[yp[k]], float(prob[k].max()),
                              float(pre_s[k]), float(post_s[k])] for k in vis], dtype=object),
        hovertemplate="<b>beat #%{customdata[0]}</b> · %{x:.2f} s<br>cardiologist: %{customdata[1]}<br>"
                      "P3: %{customdata[2]} (%{customdata[3]:.2f})<br>RR before %{customdata[4]:.2f} s · "
                      "after %{customdata[5]:.2f} s<extra></extra>"))
style(fig, 360)
fig.update_layout(margin=dict(l=12, r=12, t=62, b=12), xaxis_title="time (s)", yaxis_title="amplitude (z-score)")
with c1:
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------------------------ beat visualiser
section("Beat visualiser: what P3 sees for one beat",
        "Pick a beat from the window above. The first non-normal or wrong beat is preselected.")
in_view = list(vis) if len(vis) else [0]
labels = {int(k): f"Beat #{k}  ·  {peaks[k] / FS:.2f} s  ·  cardiologist {CLASSES[yt[k]]}  ·  P3 {CLASSES[yp[k]]}"
          + ("   ✗ mistake" if yt[k] != yp[k] else "") for k in in_view}
pick_default = next((i for i, k in enumerate(in_view) if yt[k] != 0 or yt[k] != yp[k]), 0)
k = st.selectbox("Beat", list(labels), index=pick_default, format_func=labels.get,
                 key=f"beat_{rec}_{t0}_{win}", label_visibility="collapsed")

# ---- timing in context: previous R peak, this beat, next R peak (from ALL detected peaks, as the RR features)
p_idx = pos[k]
prev_p = allp[p_idx - 1] if p_idx > 0 else None
next_p = allp[p_idx + 1] if p_idx + 1 < len(allp) else None
this_p = peaks[k]
lab_at = {int(p): CLASSES[yt[i]] for i, p in enumerate(peaks)}
hr_now = 60 / pre_s[k]
early = 1 - pre_s[k] / mean_rr
tl, tr = st.columns([1.55, 1])
with tl:
    a = int((prev_p if prev_p is not None else this_p) - 0.35 * FS)
    z = int((next_p if next_p is not None else this_p) + 0.35 * FS)
    a, z = max(a, 0), min(z, len(x))
    tt_ = np.arange(a, z) / FS
    seg = x[a:z]
    lo, hi = float(seg.min()), float(seg.max())
    ftime = go.Figure()
    ftime.add_trace(go.Scatter(x=tt_, y=seg, mode="lines", line=dict(color=NAVY, width=1.6), hoverinfo="skip"))
    marks = [(prev_p, "previous beat"), (this_p, "this beat"), (next_p, "next beat")]
    for p, name in marks:
        if p is None:
            continue
        col = CLS_COLOR[CLASSES[yt[k]]] if name == "this beat" else LIGHT
        ftime.add_vline(x=p / FS, line=dict(color=col, width=2 if name == "this beat" else 1.2,
                                            dash="solid" if name == "this beat" else "dot"))
        lab = lab_at.get(int(p), "not scored")
        ftime.add_annotation(x=p / FS, y=1.16, yref="paper", showarrow=False, font=dict(size=12, color=NAVY),
                             text=f"<b>{name}</b><br>{p / FS:.2f} s · {lab}")
    yarr = lo - 0.25 * (hi - lo)
    for p, q, txt in [(prev_p, this_p, f"RR before = {pre_s[k]:.2f} s"),
                      (this_p, next_p, f"RR after = {post_s[k]:.2f} s")]:
        if p is None or q is None:
            continue
        ftime.add_annotation(x=q / FS, y=yarr, ax=p / FS, ay=yarr, xref="x", yref="y", axref="x", ayref="y",
                             showarrow=True, arrowhead=2, arrowside="end+start", arrowwidth=1.6, arrowcolor=MID,
                             text="")
        ftime.add_annotation(x=(p + q) / 2 / FS, y=yarr, yshift=13, showarrow=False, text=f"<b>{txt}</b>",
                             font=dict(color=DARK, size=12), bgcolor="rgba(255,255,255,.85)")
    style(ftime, 330)
    ftime.update_layout(margin=dict(l=12, r=12, t=70, b=12), xaxis_title="time (s)",
                        yaxis=dict(range=[yarr - 0.35 * (hi - lo), hi + 0.15 * (hi - lo)], showticklabels=False))
    st.plotly_chart(ftime, width="stretch")
with tr:
    def cell(l_, v_, s_, hi_=False):
        return (f'<div class="tcell{" hi" if hi_ else ""}"><div class="l">{l_}</div>'
                f'<div class="v">{v_}</div><div class="s">{s_}</div></div>')
    when = "early" if early > 0.05 else ("late" if early < -0.05 else "on time")
    amount = "" if when == "on time" else f"{abs(early):.0%} "
    st.markdown(
        f'<div class="card"><div style="font-weight:800;color:{NAVY};margin-bottom:8px">Beat timing</div>'
        '<div class="tgrid">'
        + cell("previous beat", f"{prev_p / FS:.2f} s" if prev_p is not None else "-",
               lab_at.get(int(prev_p), "not scored") if prev_p is not None else "start of record")
        + cell("this beat", f"{this_p / FS:.2f} s", f"cardiologist: {CLASSES[yt[k]]}")
        + cell("next beat", f"{next_p / FS:.2f} s" if next_p is not None else "-",
               lab_at.get(int(next_p), "not scored") if next_p is not None else "end of record")
        + cell("heart rate now", f"{hr_now:.0f} bpm", f"patient mean {60 / mean_rr:.0f} bpm")
        + cell("RR before", f"{pre_s[k]:.2f} s", "since previous beat", abs(early) > 0.05)
        + cell("RR after", f"{post_s[k]:.2f} s", "until next beat", post_s[k] / mean_rr > 1.05)
        + cell("local mean RR", f"{local_s[k]:.2f} s", "last 10 beats")
        + cell("patient mean RR", f"{mean_rr:.2f} s", "whole record")
        + "</div>"
        + f'<div class="sub" style="margin:10px 0 0 0">This beat came <b>{amount}{when}</b> compared with this '
        + "patient's average interval" + (" (a typical sign of an S or V ectopic beat)." if early > 0.15 else ".")
        + "</div></div>",
        unsafe_allow_html=True)

# ---- the 4 input channels, the 5 RR ratios and the output
v1, v2, v3 = st.columns([2.15, 1.35, 1.2])
tpl = Xin[k, :, 0] - Xin[k, :, 1]
prev_gap = (this_p - peaks[k - 1]) / FS if k > 0 else None
next_gap = (peaks[k + 1] - this_p) / FS if k + 1 < len(peaks) else None
with v1:
    titles = ["<b>① This beat</b> vs the patient's typical beat",
              "<b>② Difference</b> (beat − typical)",
              "<b>③ Previous beat</b>" + (f" · {prev_gap:.2f} s earlier" if prev_gap else ""),
              "<b>④ Next beat</b>" + (f" · {next_gap:.2f} s later" if next_gap else "")]
    f2 = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=0.07, vertical_spacing=0.2)
    ms = np.arange(-HALF, HALF) / FS * 1000
    f2.add_trace(go.Scatter(x=ms, y=tpl, mode="lines", line=dict(color=LIGHT, width=2, dash="dot"),
                            name="typical beat (median of the record)"), 1, 1)
    f2.add_trace(go.Scatter(x=ms, y=Xin[k, :, 0], mode="lines", line=dict(color=NAVY, width=2.4),
                            name="this beat"), 1, 1)
    f2.add_trace(go.Scatter(x=ms, y=Xin[k, :, 1], mode="lines", fill="tozeroy", fillcolor="rgba(46,117,182,.15)",
                            line=dict(color=MID, width=2.2), name="difference"), 1, 2)
    f2.add_trace(go.Scatter(x=ms, y=Xin[k, :, 2], mode="lines", line=dict(color=DARK, width=2), showlegend=False),
                 2, 1)
    f2.add_trace(go.Scatter(x=ms, y=Xin[k, :, 3], mode="lines", line=dict(color=DARK, width=2), showlegend=False),
                 2, 2)
    style(f2, 470, "What P3 receives: 4 channels of 0.5 s")
    f2.update_layout(margin=dict(l=12, r=12, t=96, b=12), showlegend=True,
                     legend=dict(orientation="h", y=1.17, x=0.0, font=dict(size=12)))
    f2.update_annotations(font=dict(size=13, color=NAVY), yshift=4)
    f2.update_xaxes(title_text="ms from R peak", title_font=dict(size=11, color=MUTED), row=2)
    st.plotly_chart(f2, width="stretch")
    st.caption("① solid = this beat, dotted = this patient's median beat over the whole record. ② is what P3 "
               "actually gets as channel 2: only what is *different* about this beat (flat ≈ looks normal for "
               "this patient). ③ ④ give the rhythm context.")
with v2:
    f3 = go.Figure(go.Bar(x=rr[k], y=RR_NAMES, orientation="h",
                          marker=dict(color=[ERR if abs(v - 1) > 0.2 else MID for v in rr[k]],
                                      line=dict(color="white", width=1)),
                          text=[f"<b>{v:.2f}</b>" for v in rr[k]], textposition="inside",
                          insidetextanchor="start", textfont=dict(color="white", size=13),
                          customdata=RR_MEANING, hovertemplate="%{y}: %{x:.2f}<br>%{customdata}<extra></extra>"))
    f3.add_vline(x=1.0, line_dash="dash", line_color=MUTED,
                 annotation=dict(text="on time", font=dict(color=MUTED, size=11)), annotation_position="top")
    style(f3, 470, "5 RR timing ratios")
    f3.update_layout(xaxis=dict(range=[0, max(2.0, float(rr[k].max()) + 0.4)]), yaxis=dict(autorange="reversed"),
                     bargap=0.35)
    st.plotly_chart(f3, width="stretch")
    st.caption("1.0 = on time for this patient. Red = more than 20 % away from normal.")
with v3:
    f4 = go.Figure(go.Bar(x=CLASSES, y=prob[k], marker=dict(color=[CLS_COLOR[c] for c in CLASSES]),
                          text=[f"<b>{p:.0%}</b>" for p in prob[k]], textposition="outside",
                          textfont=dict(color=INK, size=13), cliponaxis=False))
    style(f4, 300, "P3's answer")
    f4.update_layout(yaxis=dict(range=[0, 1.18], tickformat=".0%"))
    st.plotly_chart(f4, width="stretch")
    right = yt[k] == yp[k]
    unc = ""
    if ent is not None:
        unsure = ent[k] > np.quantile(ent, 0.9)
        unc = (f"<br>Uncertainty (entropy): <b>{ent[k]:.3f}</b> · "
               + ("🔶 among this record's 10 % least-sure beats → <b>refer to a doctor</b>" if unsure
                  else "confident enough to answer"))
    st.markdown(
        f'<div class="verdict {"ok" if right else "bad"}">{"✅" if right else "❌"} '
        f'Cardiologist: <b>{CLASSES[yt[k]]}</b> ({CLASS_NAME[CLASSES[yt[k]]]})<br>'
        f'P3: <b>{CLASSES[yp[k]]}</b> ({CLASS_NAME[CLASSES[yp[k]]]}), {prob[k].max():.0%} sure{unc}</div>',
        unsafe_allow_html=True)
    st.caption(f"Role of this beat in P3's split: {role[k]}")

# ------------------------------------------------------------------------------------- record summary
section("Whole-record summary", "For this one patient only. The report's headline is the whole DS2 set "
                                f"(macro F1 {headline()['ds2_macro_f1']:.3f}, inter-patient).")
s1c, s2c = st.columns([1, 1.35])
cm = np.zeros((4, 4), int)
np.add.at(cm, (yt, yp), 1)
with s1c:
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    f5 = go.Figure(go.Heatmap(z=pct, x=CLASSES, y=CLASSES, zmin=0, zmax=1, showscale=False,
                              colorscale=[[0, "#FFFFFF"], [0.25, PALE], [0.6, MID], [1, NAVY]],
                              text=[[f"{cm[i, j]:,}" for j in range(4)] for i in range(4)],
                              texttemplate="<b>%{text}</b>", textfont=dict(size=14),
                              hovertemplate="cardiologist %{y} → P3 %{x}: %{text}<extra></extra>", xgap=3, ygap=3))
    style(f5, 380, "Confusion matrix")
    f5.update_layout(xaxis=dict(title="P3 predicted", side="bottom"),
                     yaxis=dict(title="cardiologist", autorange="reversed"))
    st.plotly_chart(f5, width="stretch")
with s2c:
    rows = []
    for i, c in enumerate(CLASSES):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
        p_ = tp / (tp + fp) if tp + fp else np.nan
        r_ = tp / (tp + fn) if tp + fn else np.nan
        f_ = 2 * p_ * r_ / (p_ + r_) if (tp and not np.isnan(p_ + r_)) else (0.0 if cm[i].sum() else np.nan)
        rows.append({"Class": f"{c} · {CLASS_NAME[c]}", "Beats": int(cm[i].sum()), "Precision": p_,
                     "Recall": r_, "F1": f_})
    st.write("")
    bar = dict(format="%.2f", min_value=0.0, max_value=1.0)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Precision": st.column_config.ProgressColumn(**bar),
                                "Recall": st.column_config.ProgressColumn(**bar),
                                "F1": st.column_config.ProgressColumn(**bar)})
    if ent is not None:
        refer = ent > np.quantile(ent, 0.9)
        wrong = yt != yp
        st.markdown(f'<div class="card"><b>MC dropout on this record:</b> referring the 10 % least-sure beats '
                    f'({int(refer.sum())}) catches <b>{int((refer & wrong).sum())} of {int(wrong.sum())}</b> '
                    f'mistakes; agreement on the beats P3 still answers = <b>{(yt[~refer] == yp[~refer]).mean():.1%}'
                    f'</b>.</div>', unsafe_allow_html=True)
    st.caption("Classes with no beats in this record show empty bars.")
