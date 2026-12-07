# Action plan: what to do next, by date

Living file. Tick `[x]` when done and log it in `../progress/PROGRESS_LOG.md`. Re-date items when plans change; don't delete them.
Owner: **You** = the students, **Claude** = Claude Code session.
Assumption: about 6 months left, so the final submission is around early June 2027. ⚠️ CLAUDE.md still says "final ≈ Jan 2027". **Confirm the real date.**

---

## Story of the project (one line to remember)
**Reproduce Ahmed 2023 (≈0.93 macro F1, random beat split) → show it collapses on unseen patients → fix part of it (RR features, patient-wise validation) → explain it (Grad-CAM/SHAP) → stress-test it (noise, new database) → demo.**

---

## Phase A: reproduction + presentation (6–10 Dec 2026)
| When | Owner | Step |
|---|---|---|
| 6 Dec | You | [ ] Email or tell the professor the chosen paper: Ahmed et al. 2023, *Mathematics* 11:562 |
| 6 Dec | You | [x] Upload `code/recreated_paper/dist/ahmed2023_kaggle.zip` to Kaggle and run `kaggle_train.ipynb` (GPU T4, Internet on, Save & Run All). Steps are in `code/recreated_paper/README.md` |
| 6–7 Dec | Claude | [x] One-page explainer (study guide Stage 7) of the Ahmed paper in the study guide (what it does, why we chose it, viva answers) |
| 6 Dec | You | [x] Upload `code/recreated_paper/dist/ahmed2023_ext_kaggle.zip` as a NEW private dataset `ahmed2023-ext` and run `kaggle_train_ext.ipynb` (unseen patients A + RR B, 3 seeds, ~4 h). Moved forward from Phase B |
| 7 Dec | You | [x] Download both `results.zip` files and unzip into `code/recreated_paper/` |
| 7 Dec | Claude | [x] Compare our numbers with the paper's Table 3 and fill README §6. If the gap is large, try the 102/104-excluded dataset variant and a 2nd/3rd seed |
| 7–8 Dec | Claude | [x] 6 Dec: progress REPORT for 10 Dec built (docs_and_agents/reports/drafts/progress_report_10dec/). [ ] Draft the presentation slides: survey → V1/V2 → raw MIT-BIH pipeline → 14 experiments (random split vs new patients) → paper reproduction → plan |
| 9 Dec | You | [ ] Rehearse; check every number on the slides against `code/results/` and `code/recreated_paper/results/` |
| **10 Dec** | You | [ ] **Presentation** |

## Phase A+: proposed model (started 6 Dec 2026, seed 42 only per user decision)
| When | Owner | Step |
|---|---|---|
| 6 Dec | Claude | [x] Build proposed-model ladder P1 template / P2 + context / P3 + augment on top of B (inter + RR, 0.641) |
| 6 Dec | You | [x] Upload `code/recreated_paper/dist/ahmed2023_proposed_kaggle.zip` as NEW private dataset `ahmed2023-proposed`, run `kaggle_train_proposed.ipynb` (~2.5 h) |
| 7 Dec | Claude | [x] Read P1–P2 (P1 0.556, P2 0.633 < B 0.641; P3 unfinished), README §8 filled |
| 6 Dec | Claude | [x] P3 read: 0.690 = best. P4 built (P3 + record-wise validation + best epoch on val) |
| 6 Dec | You | [x] (done: P4 = 0.604 < P3 0.690 → P3 FROZEN as proposed model) Upload `code/recreated_paper/dist/ahmed2023_p4_kaggle.zip` as NEW private dataset `ahmed2023-p4`, run `kaggle_train_p4.ipynb` (~50 min), then FREEZE the proposed model (P3 or P4) |
| 6 Dec | Claude | [x] Built U1 MC-dropout rejection (mc_dropout.py, run locally on P3) + P5 adversarial patient head (train.py --adv 0.1); pre-declared in LITERATURE_VS_OUR_WORK.md §10 |
| 7 Dec | You | [x] (done 6 Dec: P5 = 0.615 < P3 → P3 stays frozen) Upload `code/recreated_paper/dist/ahmed2023_p5_kaggle.zip` as NEW private dataset `ahmed2023-p5`, run `kaggle_train_p5.ipynb` (~60 min), unzip to `code/recreated_paper/results/results-p5/` |
| 7–9 Dec | Claude + You | [—] ~~Next proposed try: RR-gated template~~ DROPPED 6 Dec: record 232 regular-rhythm beats are 99% S, so it cannot fix 232 (P4 = record-wise validation instead) |

## Phase B: stress-test the reproduced model on unseen patients (11–31 Dec 2026)
Note 6 Dec: inter-patient (A 0.407) and + RR (B 0.641) already done with seed 42; the seed-repeat items below are dropped (seed 42 only).
This is the first thing after the reproduction, and the core of the project's contribution.
| When | Owner | Step |
|---|---|---|
| 11–14 Dec | Claude | [ ] Train the *exact Ahmed model* on the inter-patient split (train DS1 → test DS2, record-wise validation inside DS1). Same model, honest split. Expect a large drop (our own CNNs: 37–53% vs ≈93% intra) |
| 11–14 Dec | Claude | [ ] Repeat the unfinished v2 run (3-fold record-wise CV for the epoch count) on Kaggle in the same session |
| 15–21 Dec | Claude | [ ] Ahmed model **+ RR features** (our best fix so far: CNN + RR got 52.67% inter-patient). One change at a time; 3 seeds each |
| 15–21 Dec | You | [ ] Understand the intra vs inter difference well enough to explain it at the viva (study guide Stage 6) |
| 22–31 Dec | Claude + You | [ ] **Decide the "proposed model"** (Ahmed + RR vs CNN-LSTM + RR) from the 3-seed inter-patient results; write the experiment-log entry and report tables |

## Phase C: explainability, Objective 3 (Jan 2027)
| When | Owner | Step |
|---|---|---|
| 1–10 Jan | Claude | [ ] Grad-CAM (code exists: `code/src/ecgxai/xai/gradcam.py`) + Gradient SHAP on the reproduced and proposed models |
| 11–20 Jan | Claude | [ ] Region share: % of importance on P wave / QRS / T wave per class, plus a deletion test (remove the top-importance samples → does confidence drop?) |
| 21–31 Jan | You + Claude | [ ] Compare against Beck et al. 2025 (the SHAP-explainer comparison paper); study-guide section; figures for the report |

## Phase D: robustness, Objective 4 + MC dropout (Feb 2027)
| When | Owner | Step |
|---|---|---|
| 1–14 Feb | Claude | [ ] NSTDB muscle-artefact noise at SNR 18 / 6 / 0 dB: F1 vs SNR curve, and how much the heatmaps change under noise |
| 15–28 Feb | Claude | [ ] MC-dropout uncertainty (promised in the mid-sem report): flag unreliable beats, accuracy on accepted vs rejected beats |

## Phase E: external database test (Mar 2027, promised in the mid-sem report)
| When | Owner | Step |
|---|---|---|
| 1–20 Mar | Claude | [ ] INCART database: resample 257 → 360 Hz, map labels to N/S/V/F, test the DS1-trained model with no retraining |
| 21–31 Mar | You | [ ] Midway review with the professor: show B–E results |

## Phase F: demo, Objective 5 (Apr 2027)
| When | Owner | Step |
|---|---|---|
| 1–20 Apr | Claude | [ ] Streamlit app: pick a record → beats, predictions, Grad-CAM/SHAP overlay, uncertainty |
| 21–30 Apr | You | [ ] Test the demo, record a backup video |

## Phase G: report, slides, viva (May – early Jun 2027)
| When | Owner | Step |
|---|---|---|
| 1–20 May | Claude + You | [ ] Final report (NIT template): reconcile the mid-sem 3 objectives with the 5 built ones; every number from `code/results/` |
| 21–31 May | Claude + You | [ ] Final slides; viva Q&A rehearsal from the study guide |
| Jun | — | Buffer |

## Things that are NOT realistic (say so honestly in the report)
- Fusion (F) beats on unseen patients: almost all F beats come from records 208 and 213, so the model learns F from one patient only.
- Clinician rating of explanations: only if you have a doctor contact.
