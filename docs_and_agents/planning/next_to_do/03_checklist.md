# Checklist (Scope v4)

> Updated 2026-11-11: framework is **TensorFlow/Keras** (not torch/captum), as in the mid-sem report. Code in `code/src/ecgxai/`, see `CLAUDE.md`.

## Week 1: data
- [x] Install: `.venv` from `code/requirements.txt` (TF 2.20, wfdb, scikit-learn, ...). Streamlit later
- [x] Download MIT-BIH (`code/scripts/prepare_data.py` → `code/data/raw/mitdb`)
- [x] Map labels to N, S, V, F; skip paced records 102, 104, 107, 217
- [x] Filter 0.5–40 Hz, cut 252-sample beats around each annotated R peak, z-score
- [x] RR features: previous RR, next RR (+ local average RR)
- [x] Save beats, RR features, labels, record IDs to one `.npz` (`code/data/processed/mitdb_beats.npz`, 100,630 beats)
- [x] Class-count table (`code/data/processed/class_counts.csv`)

## Week 2–3: models
- [ ] Random 80/20 stratified split
- [ ] Plain CNN → accuracy, confusion matrix, per-class F1
- [ ] CNN-LSTM + RR → same metrics
- [ ] Grad-CAM on 1 beat per class
- [ ] Mid-evaluation slides

## Week 4: second split + SHAP
- [ ] DS1/DS2 run (record lists in Study Guide §1.9)
- [ ] SHAP (`captum.attr.GradientShap`) side by side with Grad-CAM

## Week 5: Upgrade A
- [ ] Region check: % attribution in P / QRS / T windows, per class
- [ ] Deletion check: top-10% vs random-10% → confidence drop

## Week 6: Upgrade B
- [ ] Download `nstdb`; function to add MA noise at a target SNR
- [ ] F1 vs SNR (18, 6, 0 dB), CNN vs CNN-LSTM
- [ ] Heatmap stability (clean vs noisy correlation)

## Week 7: Upgrade C
- [ ] Streamlit page: pick record/beat → signal, prediction, heatmap, noise slider

## Week 8+
- [ ] Freeze results → report → slides → viva practice
