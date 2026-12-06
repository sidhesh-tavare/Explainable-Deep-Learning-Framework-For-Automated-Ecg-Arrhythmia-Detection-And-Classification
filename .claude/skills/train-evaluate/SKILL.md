---
name: train-evaluate
description: Create or adjust an experiment config and train/evaluate an ECG model (cnn, cnn_lstm+RR, resnet) on the intra-patient random split or the inter-patient DS1/DS2 split of the ECG XAI FYP. Use for any training run, smoke test, new model variant, ablation or seed repeat.
---

# Train and evaluate (Objective 2)

Code: `code/src/ecgxai/{train,evaluate,experiment}.py`, `code/src/ecgxai/models/`. Defaults: `experiment.DEFAULTS`.

## 1. Pick or create a config
- Existing: `code/configs/{cnn,cnnlstm_rr,resnet}_{random,ds}.yaml`, `code/configs/ablation/*.yaml`.
- New config: copy the closest one and change **one thing** (V2 style), with a `notes:` line saying what changed.
- New hyper-parameter → add it to `experiment.DEFAULTS` first (unknown keys raise an error on purpose).
- New architecture → add `code/src/ecgxai/models/<name>.py` with the shared signature
  `build(n_samples, n_classes, bn_momentum, use_rr, n_rr)`, register it in `models/__init__.py:BUILDERS`,
  name the last conv activation `gradcam_target`, and add it to the parametrised test in `code/tests/test_models.py`.

## 2. Smoke test (always, on CPU, ~10 s)
```bash
PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2 ./.venv/Scripts/python code/scripts/run_experiment.py --config code/configs/<x>.yaml --smoke
```
This runs 1 epoch on about 3k beats, writes to `code/results/smoke/` and never to the main CSV. Low F1 is expected; it only checks the plumbing.

## 3. Full run
- Local CPU: `./.venv/Scripts/python code/scripts/run_experiment.py --config code/configs/<x>.yaml [--seed 43]`.
  Run it in the background and log to `code/results/<name>.log`. CNN takes minutes per config; CNN-LSTM is slower.
- GPU: use the `kaggle-run` skill.

## 4. Read the outputs
`code/results/runs/<run_id>/`: `metrics.json` (val/test, per class, confusion matrix, `val_records`, class weights),
`history.csv`, `predictions.npz`, `figures/{confusion_matrix,per_class_scores,training_curves}.png`.
Then **always** use the `log-experiment` skill.

## Rules (from CLAUDE.md §6; do not bend them)
- Epoch is chosen on validation macro F1. The test set is predicted once. Nothing is tuned on test.
- `tune_scales: true` is reported separately as `test_tuned`; the headline is the untuned result.
- The DS split's validation records are chosen inside DS1. If you override `val_records`, justify it in `notes`.
- Report the protocol (intra/inter-patient) with every number.
- Compare models only at the same split, seed policy and preprocessing version.
