# Experiment log

One entry per non-smoke run or batch, newest at the bottom. Each entry covers what changed, the result (with run_id), what we think it means, and what to do next.
Numbers come from `code/results/experiments.csv`; never type them from memory.

Template:
```
## YYYY-MM-DD: <short title>
- Runs: <run_id(s)>  | protocol: intra/inter-patient
- Changed vs previous: <one thing>
- Result: macro F1 X%, S F1, F F1, S recall, ...
- Interpretation: ...
- Next: ...
```

---

## 2026-11-11: Repository and pipeline set up
- Created `code/src/ecgxai`, configs for 6 Milestone-1 runs, tests, Kaggle driver. V2 model and training code ported unchanged in behaviour (baseline CNN reproduces the report's 44,741 parameters for 5 classes; sqrt weights reproduce report Table 7).
- No full training runs yet.

## 2026-11-11: First inter-patient runs (DS1 → DS2), seed 42, local CPU
- Runs: `20261111-091432_cnn_ds_s42`, `20261111-091753_cnnlstm_rr_ds_s42`, `20261111-092100_resnet_ds_s42` | protocol: **inter-patient**
- Validation records (auto-chosen): 112, 205, 207, 223 → val N/S/V/F = 8,689 / 184 / 754 / 25.

| Model | Test acc | Macro F1 | F1 N | F1 S | F1 V | F1 F | best epoch / run |
|---|---|---|---|---|---|---|---|
| CNN | 89.93 | 41.02 | 95.1 | 4.0 | 64.6 | 0.4 | 8 / 16 |
| CNN-LSTM + RR | 76.71 | 44.17 | 86.4 | 5.9 | 84.2 | 0.3 | 3 / 11 |
| ResNet | 84.69 | 39.07 | 92.5 | 3.8 | 59.6 | 0.4 | 4 / 12 |

- **Diagnostic, RR features alone** (logistic regression, balanced weights, 5 features: 3 RR + pre/local + post/pre; trained on DS1, tested on DS2): S recall **58.0%**, S precision 28.3%, **S F1 38.0%**, V F1 64.6%, macro F1 47.6%.
- Interpretation:
  1. **The deep models are not using the RR information.** The RR-only linear model finds 1,065 of 1,836 DS2 S beats; the CNN-LSTM+RR finds 170. The waveform branch dominates and overfits the 18 training patients within a few epochs.
  2. **The validation set is unrepresentative.** Most validation S beats (from records 207/223) are predicted as V, val macro F1 is 0.36–0.49, and the best epoch is 3–8. Epoch selection is close to noise.
  3. DS2 S beats are dominated by **record 232** (1,381 of 1,836). There N beats have a median pre-RR of 1.85× the record mean (long pauses), and S beats 0.72×. Patient normalisation by the mean RR is therefore distorted in 232.
  4. **F is ~0** for every model, including RR-only. DS2 F is almost all record 213 (362 of 388), and DS1 F is almost all record 208. One training patient cannot teach F to another (known in the literature: report Gap 4, patient-wise F recall 0.021 in [11]).
- Next: fix validation, make the RR path count (or combine with the RR-only model), then re-run. See the options in CLAUDE.md §2 once decided.

## 2026-11-11: v1, RR branch + extended RR + beat-level DS1 validation + RR-only baseline + ablations
- Runs: `code/results/milestone1_v1_run.log` (8 runs, seed 42) | v0 intra-patient runs: 20261111-092900 (cnn), 093858 (cnnlstm_rr), 095430 (resnet)
- Changed vs v0 (two things at once, by decision): (1) val = stratified 20% of DS1 beats; (2) RR → Dense(16) branch, plus pre/local and post/pre ratio features.

| v1, inter-patient | Macro F1 | Acc | F1 S | F1 V | Rec S |
|---|---|---|---|---|---|
| CNN + RR (ablation) | **52.67** | 93.27 | 32.29 | 79.64 | 27.45 |
| RR-only logistic regression | 47.35 | 77.29 | **38.11** | 63.69 | **57.41** |
| CNN-LSTM + RR (proposed) | 44.80 | 78.08 | 15.58 | 76.34 | 12.31 |
| ResNet | 43.75 | 88.66 | 7.10 | 70.98 | 6.32 |
| CNN-LSTM (no RR) | 42.20 | 83.58 | 6.50 | 71.44 | 8.61 |
| CNN (no RR) | 37.49 | 83.57 | 3.81 | 53.89 | 3.76 |

Intra-patient: CNN-LSTM+RR v1 **93.02** (v0 92.72), ResNet v0 92.69, CNN v0 88.47, RR-only 46.50.

- Interpretation:
  1. **RR helps every architecture on unseen patients:** CNN 37.5 → 52.7, CNN-LSTM 42.2 → 44.8.
  2. **More capacity hurts generalisation to new patients:** CNN+RR (45.8k params) beats CNN-LSTM+RR (91.1k) by about 8 points inter-patient, while the CNN-LSTM+RR is the best intra-patient (93.0). It memorises patient-specific shape.
  3. The **RR-only model scores the same intra and inter (46.5 vs 47.4)**. Normalised timing carries no patient identity, so there's nothing to memorise. This gives a clean explanation of the inter-patient gap: the waveform is where the patient-specific overfitting lives.
  4. Beat-level validation does not fix epoch choice. Val macro F1 reached 0.93–0.95 while DS2 stayed at ~45%. Validation that shares patients with training rewards memorisation.
  5. F stays ~0 everywhere (F in DS1 ≈ record 208 only).
- Caveats: single seed. Two changes at once vs v0. v1's epoch selection is unreliable (point 4), so the CNN+RR advantage must be confirmed in v2.
- Next: **v2** = 3-fold record-wise CV on DS1 to choose the epoch count (constant LR, retrain on all DS1), max 20 epochs per fold. Then seeds 42/43/44 for the final candidates.
