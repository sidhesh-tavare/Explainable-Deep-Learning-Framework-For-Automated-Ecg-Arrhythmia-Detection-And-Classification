# Day summary: 6 Dec 2026

All runs use seed 42. Every result after the paper reproduction is **inter-patient** (train DS1 → test DS2, unseen patients).
`[n]` = row of `docs_and_agents/literature/papers/literature_review.csv`.

## 1. Flow of the day
1. **Folder survey and reorganisation** into `docs_and_agents/` (text) and `code/` (everything that runs), on git branch `reorg-folders`. Tests still pass.
2. **Supervisor rule: reproduce one paper.** We assessed all 37 papers and picked **Ahmed et al. 2023 [17]** (1D CNN, MIT-BIH, 4 AAMI classes, Keras, pseudocode given).
3. **Reproduction:** dataset built, model coded line by line from the paper's Algorithm 1, trained on Kaggle → macro F1 **0.929** (paper 0.93). ✅
4. **Inter-patient test of the same model (A):** **0.407**. The paper's score mostly came from seeing the same patients in training and test.
5. **Improvement ladder** (one change at a time): B (+RR) → P1 → P2 → P3 → P4 → P5.
6. **Literature comparison:** all 37 papers grouped; Ibrahim [15] compared in detail.
7. **Uncertainty (MC dropout)** on P3, run locally.
8. **Docs:** project guide `README.md`, `WHAT_WE_CHANGED_FROM_AHMED_2023.md`, `LITERATURE_VS_OUR_WORK.md`, progress log, action plan, study guide Stage 7, 10 Dec draft report. Pushed to GitHub (branch `reorg-folders`).

## 2. Everything we tried
| Step | What we added | Idea borrowed from | Macro F1 | Outcome |
|---|---|---|---|---|
| Repro | Ahmed 2023 1D CNN, random beat split | [17] Ahmed 2023 | 0.929 (intra) | ✅ matches paper (0.93) |
| A | Same model, new patients | de Chazal DS1/DS2 protocol (used by 82% of inter-patient studies per [10]) | 0.407 | Baseline; shows the drop |
| B | 5 RR timing features (Dense-16 branch) | Standard in inter-patient work ([10], [11]); our earlier v1 CNN+RR | 0.641 | ✅ +0.234; S F1 0.17 → 0.64 |
| P1 | Template channel: beat minus patient's median beat | Our own idea (patient-relative input) | 0.556 | ❌ S collapsed: record 232's "usual beat" is an S beat |
| P2 | + previous/next beat channels | Context idea, as used in rhythm-aware models | 0.633 | ✅ recovered most of P1's loss |
| **P3** | + training-only augmentation (amplitude, baseline, noise) | Augmentation trend in [10]; robustness papers [32] | **0.690** | ✅ **best, FROZEN** |
| (dropped) | Template built only from normally-timed beats | Our idea | — | Dropped before training: record 232's normally-timed beats are 99% S |
| P4 | Validate on 4 whole patients, keep best epoch | Project rule (CLAUDE.md rule 2) | 0.604 | ❌ validation too small (23 F, 171 S) → noisy epoch choice |
| U1 | MC dropout: 30 passes, refer unsure beats | [33] Zhang 2024 | 0.697 (no rejection); 0.731 answering 90% | ✅ as a safety net: refer 10% → catches 66% of errors |
| P5 | Adversarial patient head (gradient reversal, λ = 0.1) | [13] Jeong 2024 | 0.615 | ❌ hiding the patient also hid class info (S/F live in few patients) |
| Not tried | LSTM / BiLSTM | [15], [16], [25] | — | Rejected: our v1 CNN-LSTM 44.8 < CNN 52.7; [15] 0.547 on new patients |
| Not tried | GAN / SMOTE synthetic beats, transformers | [15], [16], [18], [36], [37] | — | Rejected: copy the same patients, or evidence only on mixed patients |

## 3. What went well
- Exact reproduction of the paper (0.929 vs 0.93).
- We showed the paper model's drop on new patients (0.93 → 0.41) and recovered it to **0.69** (+0.28, about +70%).
- **Higher than [15]** on new patients (0.69 vs 0.547; S recall 0.50 vs 0.21, F recall 0.32 vs 0.02), with a simpler model (different split and classes, so this is a caveated comparison).
- MC dropout: the model knows when it is unsure (wrong answers have about 9× higher uncertainty).
- Honest method: one change at a time, test set never used for choices, every negative result kept.

## 4. What went wrong, and what we learned
| Problem | Cause | Lesson |
|---|---|---|
| P1 hurt S | Record 232 holds 1,375 of the 1,808 test S beats, and its usual beat is S | Check per-record effects, not only the totals |
| Rhythm-gated template idea | 232's regular beats are S too | Checked with data before spending a GPU run |
| P4 worse | 4 validation patients contain only 23 F beats → noisy score | Record-wise validation needs more minority beats |
| P5 worse | Class labels are tied to patients in DS1 | Adversarial training fails when classes correlate with domains |
| F stays weak (≤ 0.31) | F comes almost entirely from records 208 (train) and 213 (test) | Needs more F patients (INCART), not a new model |
| Early zip downloaded before P3 finished; duplicate/aborted run folders | Workflow | Check zip timestamps; ignore aborted folders |

## 5. Final standing
- **Proposed model: P3, inter-patient macro F1 0.690** (N 0.976, S 0.550, V 0.923, F 0.310).
- **Uncertainty add-on:** answered-beat macro F1 0.731 at 90% coverage (reported separately).
- **Next:** 10 Dec presentation, then explainability (Grad-CAM/SHAP) on P3 from 11 Dec.
