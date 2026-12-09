"""ECG beat classifier demo (Objective 5 sample) - the frozen proposed model P3 on MIT-BIH records.

Run from FYP/ (so .streamlit/config.toml, the light blue theme, is picked up):
    ./.venv/Scripts/python -m streamlit run code/demo/app.py        (or double-click code/demo/run_demo.bat)

Nothing is retrained or fitted here:
  * beats come from code/recreated_paper/data/ahmed2023_beats.npz + _rr.npz, i.e. exactly what P3 was trained and
    tested on (MLII, whole-record z-score, no filter, XQRS peaks, 180-sample window, AAMI N/S/V/F);
  * P3's 4 input channels are built with train.build_inputs (beat, beat - record median beat, previous, next);
  * beat timing (previous / next R peak, RR intervals) uses the same XQRS peaks (xqrs_peaks.npz) and the same
    add_rr_features.record_rr as the 5 RR ratios;
  * optional MC-dropout uncertainty rebuilds P3 with dropout on, exactly as mc_dropout.py (T = 30).
DS1 records = patients P3 was trained on (NOT a test). DS2 records = unseen patients (inter-patient test).
"""
import streamlit as st

st.set_page_config(page_title="ECG XAI · P3 demo", page_icon="🫀", layout="wide")

from common import inject_css  # noqa: E402  (after set_page_config)

inject_css()
st.navigation([st.Page("classifier.py", title="Beat classifier", icon="🫀", default=True)], position="hidden").run()
