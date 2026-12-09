# P3 ECG beat classifier: Streamlit demo (Objective 5 sample)

Light blue theme: `FYP/.streamlit/config.toml` (so always start from the FYP folder).
Start (from the FYP folder): `./.venv/Scripts/python -m streamlit run code/demo/app.py`
or double-click `code/demo/run_demo.bat`. Opens at http://localhost:8501. First load ~30 s (TensorFlow).

- **Sidebar:** choose DS2 (unseen patients = honest inter-patient test) or DS1 (training patients, flagged
  as "seen in training"); record specification from the PhysioNet header (age, sex, leads, length,
  medication); MC-dropout toggle (30 passes, same method as `recreated_paper/mc_dropout.py`, ~1 min/record).
- **ECG strip:** P3's label above every beat (red = disagrees with the cardiologist), cardiologist label below.
  "Jump to" first S/V/F beat or first mistake.
- **Beat timing:** previous / this / next R peak (time + label), RR before/after, local and patient mean RR, heart rate, drawn on the ECG with arrows.
- **Beat visualiser:** the 4 input channels P3 receives (beat, beat − patient's median beat, previous, next),
  the 5 RR ratios, and the output probabilities (+ uncertainty when MC is on).
- **Record summary:** confusion matrix and per-class P/R/F1 for that one record.

Inputs come from `recreated_paper/data/ahmed2023_beats.npz` / `_rr.npz` and `train.build_inputs`, so they
are exactly what P3 was trained/tested on (checked: record 232 predictions equal the saved
`test_predictions.npz` to 1e-5). Good demo records: 233 (V), 200 (V + S), 213 (F); 232 = failure case (S).


**Explainer video:** the "Play explainer video" button under the summary cards plays `assets/model_ladder_explainer.mp4`.
Code layout: `app.py` (entry, page config + CSS), `common.py` (paths, palette, cached loaders), `classifier.py` (the page).
