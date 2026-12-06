# Project plan (living document)

> Approved 2026-11-11. Update the status column as work completes. Detailed contracts are in `docs_and_agents/planning/PIPELINE.md`, rules in `CLAUDE.md`.

## Why this plan
The mid-sem (6 Oct 2026) showed a working training, evaluation and Grad-CAM pipeline, but only on the **pre-segmented Kaggle MIT-BIH** data (intra-patient, 5 classes). The report's next-phase plan starts with:
1. porting to **raw MIT-BIH** with our own preprocessing;
2. the **inter-patient DS1/DS2** split;
3. the **hybrid CNN-LSTM + RR** model.

These are Scope v4 Objectives 1 and 2, the foundation that every later objective (XAI checks, noise robustness, demo) builds on.

## Decisions
| Decision | Choice | Reason |
|---|---|---|
| First milestone | Obj 1 + Obj 2 of Scope v4 | Finishes the patient-independent classifier that both reports open with |
| Framework | TensorFlow 2.20 / Keras 3 | Matches the report's Tools section and lets the V1/V2 code be ported |
| Compute | Local CPU for preprocessing, tests and (if fast enough) full runs. Kaggle T4 as the GPU option | Native Windows TF has no GPU support |
| Classes | 4 AAMI (N, S, V, F), Q dropped | Q is tiny without paced records |
| Inter-patient validation | 4 whole DS1 records, chosen deterministically | No DS2 information is used for any choice |
| Imbalance | sqrt-balanced class weights | Best in V2 (E3) |
| Epoch selection | Best validation macro F1 | Largest single V2 gain (E1) |

## Milestones
| # | Milestone | Content | Status |
|---|---|---|---|
| 0 | Setup | `CLAUDE.md`, skills, `code/src/ecgxai`, configs, tests, Kaggle driver, docs | done 2026-11-11 |
| 1a | Obj 1: preprocessing | `mitdb_beats.npz`: 100,630 beats, DS1 N/S/V/F = 45,824 / 943 / 3,788 / 414, DS2 = 44,218 / 1,836 / 3,219 / 388 | done 2026-11-11 |
| 1b | Obj 2: models and splits | 6 runs: {cnn, cnn_lstm+RR, resnet} × {random, ds} → `code/results/RESULTS.md` | running |
| 1c | Write-up | Study-guide sections for Obj 1 and 2, `experiment_log.md` interpretation, checklist ticked | to do |
| 2 | Obj 3: XAI | Grad-CAM + Gradient SHAP (TF), region share P/QRS/T, deletion test vs random | next |
| 3 | Obj 4: robustness | NSTDB `ma` noise at SNR 18/6/0 dB, F1 vs SNR, heatmap stability (Pearson r) | |
| 4 | Obj 5: demo | Streamlit page: record/beat → signal, prediction, heatmap, noise slider | |
| 5 | Final report and PPT | Reconcile the report's 3 objectives with the 5 above; new versioned files only | |
| stretch | INCART external test, MC dropout | Promised as "if time permits" in the mid-sem report | |

## Milestone 1 run matrix
| Config | Model | Split | Purpose |
|---|---|---|---|
| `cnn_random` / `cnn_ds` | Baseline CNN (44,676 params) | intra / inter | Baseline |
| `cnnlstm_rr_random` / `cnnlstm_rr_ds` | CNN-LSTM + RR | intra / inter | **Proposed model** |
| `resnet_random` / `resnet_ds` | Residual CNN (V2 E5) | intra / inter | Best preliminary model |
| `ablation/cnnlstm_ds`, `ablation/cnn_rr_ds` | without RR / CNN with RR | inter | Optional: separates the effect of the LSTM from the effect of RR |

Optional: 3 seeds (42/43/44) for the inter-patient runs, reported as mean ± sd.

## Expected pattern (to check, not to assume)
- Intra-patient macro F1 near the V2 level (~90%).
- Inter-patient macro F1 clearly lower, with S and F the hardest classes (literature: F1 95.5 → 83.9% intra → inter, report ref [1]).
- RR features should raise S recall on DS2.

If the pattern doesn't appear, investigate (leakage, label mapping, validation choice) before reporting.

## Week plan (re-timed from `docs_and_agents/planning/next_to_do/02_week_plan.md`)
| Week | Dates | Work |
|---|---|---|
| 1 | 10–16 Nov | Milestone 0 + 1 (setup, preprocessing, 6 runs, write-up) |
| 2 | 17–23 Nov | Obj 3: Grad-CAM + SHAP + region share + deletion test |
| 3 | 24–30 Nov | Obj 4: NSTDB noise robustness + stability |
| 4 | 1–7 Dec | Obj 5: Streamlit demo; seeds; buffer |
| 5–7 | 8–28 Dec | Final report and slides (report-sync skill) |
| 8+ | Jan 2027 | Viva practice, submission (dates to confirm with supervisor) |
