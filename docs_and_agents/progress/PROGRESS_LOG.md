# Progress log

**APPEND-ONLY.** One line per action, newest at the bottom. Format: `YYYY-MM-DD HH:MM | area | what was done → result / file`.
Never edit or delete old lines; if something was wrong, add a new line that corrects it.
Areas: `setup`, `data`, `repro` (paper reproduction), `train`, `xai`, `noise`, `demo`, `report`, `ppt`, `study`, `admin`.

## History before this log (summarised from git and docs)
2026-10-05 --:-- | study  | Literature survey: 37 papers sorted into 6 topics, literature_review.csv/.md, study guide Stages 1–5
2026-10-06 20:17 | report | Mid-sem report, concise report and 15-slide PPT submitted (V1 CNN 76.29% → V2 residual CNN 91.10% macro F1, Kaggle pre-segmented data, intra-patient)
2026-11-11 --:-- | setup  | Code package code/src/ecgxai, configs, tests, Kaggle driver, 6 skills, CLAUDE.md
2026-11-11 --:-- | data   | Obj 1 done: raw MIT-BIH → 100,630 beats, 4 classes N/S/V/F (code/data/processed/mitdb_beats.npz)
2026-11-11 --:-- | train  | v0 + v1 experiments (14 runs): intra-patient ≈ 88–93% macro F1, inter-patient (DS1→DS2) 37–53%; best inter = CNN + RR 52.67%
2026-11-11 11:33 | train  | v2 (3-fold record-wise CV) started locally, stopped at fold 1, epoch 8 (not finished)

## Log
2026-12-06 09:00 | admin  | Full survey of the FYP folder: reports, papers, code, results; findings reported to the user
2026-12-06 09:31 | admin  | Git branch reorg-folders + snapshot commit of all previously untracked work
2026-12-06 09:35 | admin  | Folder reorganised into docs_and_agents/ (text) and code/ (runs); paths updated in CLAUDE.md, skills, docs; tests 22/22 pass
2026-12-06 09:35 | admin  | Found and fixed: code/src/ecgxai/data/*.py was never in git (old 'data/' ignore rule); now tracked
2026-12-06 09:45 | repro  | Supervisor requirement: reproduce one paper, match its results, then extend. All 37 papers assessed
2026-12-06 09:45 | repro  | Paper chosen: Ahmed et al. 2023, Mathematics 11:562 (1D CNN, MIT-BIH lead II, 4 classes, Keras). Runner-up: ECGformer 2024
2026-12-06 09:57 | repro  | Dataset built (code/recreated_paper/data): 99,931 beats; vs paper Table 1: N +0.35%, S −5.5%, V +2 beats, F exact
2026-12-06 09:58 | repro  | Model built per paper Algorithm 1 (1,218,564 params); local 2-epoch smoke test OK; 3 tests pass; CPU ≈ 130 s/epoch
2026-12-06 10:07 | repro  | Kaggle bundle ready: code/recreated_paper/dist/ahmed2023_kaggle.zip (20 MB) + kaggle_train.ipynb
2026-12-06 10:46 | admin  | Created this progress log and docs_and_agents/action_plan/ACTION_PLAN.md
2026-12-06 10:47 | admin  | CLAUDE.md §4/§12 + agents README: progress log and action plan registered; rule to append after every action
2026-12-06 10:54 | repro  | User started Ahmed 2023 full training on Kaggle (500 epochs, GPU T4); waiting for results.zip
2026-12-06 11:06 | repro  | Extensions built in code/recreated_paper: add_rr_features.py (5 RR feats; S median pre-RR 0.72x vs N 1.01x), train.py --split inter / --rr, model n_rr branch; 6 tests pass
2026-12-06 11:06 | repro  | 2nd Kaggle bundle: code/recreated_paper/dist/ahmed2023_ext_kaggle.zip + kaggle_train_ext.ipynb (A inter, B inter+RR, seeds 42-44); local dry run of notebook OK
2026-12-06 11:06 | study  | Study guide Stage 7 (7.1-7.6): Ahmed paper explainer, param count worked example, Table 1 match, deviations, extensions, viva Q&A
2026-12-06 11:06 | repro  | User report: Kaggle paper run at epoch 166/500, val_acc 0.9897, ~7 s/epoch (~1 h total)
2026-12-06 13:11 | repro  | Paper run done (Kaggle, seed 42): test acc 0.990, macro F1 0.929 vs paper 0.99 / 0.93 → REPRODUCED; S F1 0.895 vs 0.92 (results-ahmed/20261206-061930_*)
2026-12-06 13:11 | repro  | Ext seed 42: A inter-patient macro F1 0.407 (S 0.17, F 0.01); B inter + RR 0.641 (S 0.64, V 0.82, F 0.14) (results-ext/); seeds 43/44 pending
2026-12-06 13:11 | study  | README §6/§7 results filled; study guide 7.7 appended with results + viva lines
2026-12-06 13:23 | admin  | User decision: always seed 42 only (no extra seeds)
2026-12-06 13:23 | repro  | Proposed-model ladder built on B: --template (beat − record median), --context (prev/next beats), --augment; 9 tests pass; local notebook dry run OK
2026-12-06 13:23 | repro  | 3rd Kaggle bundle: code/recreated_paper/dist/ahmed2023_proposed_kaggle.zip + kaggle_train_proposed.ipynb (P1, P2, P3, seed 42)
2026-12-06 13:28 | study  | Detailed explainer doc: docs_and_agents/planning/WHAT_WE_CHANGED_FROM_AHMED_2023.md (paper → reproduction → inter → RR → P1-P3)
2026-12-06 14:18 | report | 10 Dec progress report built: docs_and_agents/reports/drafts/progress_report_10dec/FYP_Progress_Report_10Dec2026.docx (+ .pdf, 35 pp, 4 chapters, 16 figures, 15 tables); scripts make_figures.py + build_report.py (numbers read from metrics.json; P1-P3 auto-fill when results arrive)
2026-12-06 15:06 | repro  | Proposed P1 (template) 0.556, P2 (+context) 0.633 vs B 0.641 (seed 42, inter): V F1 0.82→0.90 but S 0.64→0.32/0.43; cause record 232 (1,375/1,808 S, template = S beat); P3 not received
2026-12-06 15:09 | repro  | Proposed results (results-proposed/, seed 42): P1 template 0.556, P2 + context 0.633 vs B 0.641 → negative on macro F1; trade-off: V/F up, false alarms 2,413→794, S recall 0.76→0.32. P3 (augment) did not finish
2026-12-06 15:09 | report | 10 Dec report rebuilt with P1/P2 (§3.7.4 table + trade-off analysis, abstract, conclusion), 36 pp; README §8, study guide 7.8, WHAT_WE_CHANGED §11 updated
2026-12-06 15:11 | report | Report §3.7.4: S drop explained by record 232 (template = S beat; S recall B 0.84 vs P2 0.30; w/o 232 P2 0.624 > B 0.548, post-hoc only); next = RR-gated template; 37 pp. Study guide 7.8 correction + WHAT_WE_CHANGED §11 note appended
2026-12-06 15:52 | repro  | P3 (template+context+augment) inter macro F1 0.690 = best (B 0.641); F1 N/S/V/F 0.976/0.550/0.923/0.310; S still below B → P3 = current proposed model
2026-12-06 16:00 | repro  | Planned rhythm-gated template dropped before training: record 232 regular-rhythm beats are 99% S
2026-12-06 16:00 | repro  | P4 built: P3 + record-wise validation (DS1 116/118/205/223) + best epoch on val macro F1; 10 tests pass; bundle dist/ahmed2023_p4_kaggle.zip + kaggle_train_p4.ipynb, dry run OK
2026-12-06 16:00 | study  | Literature check on adding LSTM/RNN: own v1 (CNN-LSTM+RR 44.8 vs CNN+RR 52.7 inter) + [15] patient-wise CNN-BiLSTM 0.547 → no LSTM in main line
2026-12-06 17:28 | repro  | P4 result read: macro F1 0.604 (F 0.310→0.039; best epoch 80 = noisy val spike, val has 23 F / 171 S) < P3 0.690 → P3 FROZEN as proposed model; README/doc/plan/CLAUDE.md updated
2026-12-06 17:39 | report | LITERATURE_VS_OUR_WORK.md written (15 inter-patient papers vs our A/B/P1-P4)
2026-12-06 17:39 | admin  | Top-level README.md project guide (objectives, timeline, folder map, results); commit + push branch reorg-folders
2026-12-06 17:48 | study  | LITERATURE_VS_OUR_WORK.md §8: all 37 papers grouped vs our work (improvements / non-improvements / XAI gap)
2026-12-06 17:59 | study  | LITERATURE_VS_OUR_WORK.md §9 Ibrahim [15] vs ours (+ figures/fig_ibrahim15_vs_ours.png), §10 pre-declared U1 MC dropout + P5 adversarial
2026-12-06 17:59 | repro  | Built MC dropout (model.MCDropout, mc_dropout.py) + P5 adversarial (model.GradientReversal, train.py --adv); 13 tests pass; P5 bundle dist/ahmed2023_p5_kaggle.zip + kaggle_train_p5.ipynb, dry run OK; MC dropout on P3 running locally
2026-12-06 18:13 | repro  | U1 MC dropout on P3 (T=30, DS2): det 0.690, MC mean 0.697; answered-beat macro F1 0.723/0.731/0.720 at 95/90/80% coverage; refer 5%/10% → catch 46%/66% of errors; referred mostly S/F → doc §10, README
2026-12-06 18:13 | report | NIT-format report (Projects_Report Format .doc, Annexures 1-4 + ch. 1-7) drafted as markdown from LITERATURE_VS_OUR_WORK, README, metrics.json of all 7 runs (+ record-232 analysis incl. P3/P4) → docs_and_agents/reports/drafts/report_nits_format/FYP_Report_NITS_Format.md (src REPORT_src.md, scripts/build_md.py IEEE order-of-use refs, scripts/make_ladder_figure.py)
2026-12-06 19:17 | repro  | P5 result (adversarial λ=0.1): macro F1 0.615 < P3 0.690 (S 0.55→0.40, V 0.92→0.87, F 0.31→0.22; train loss ≈ ln22 → patient hidden but class info lost, labels correlated with patients) → negative, P3 stays frozen; docs updated
2026-12-06 19:19 | admin  | Day summary written: docs_and_agents/progress/DAY_SUMMARY_2026-12-06.md (flow, tried, good, wrong, borrowed-from)
2026-12-06 19:21 | report | NIT-format WORD report built (43 pp: cover+title, declaration, certificate, abstract, ack, TOC/LoF/LoT fields, Gantt, ch.1-7; TNR, 1.5 spacing, 1.5in left margin, 'Page x of N', NIT header/footer) → docs_and_agents/reports/drafts/report_nits_format/FYP_Report_NITS_Format.docx + .pdf (scripts/build_docx.py, update_fields.ps1, make_flowchart.py; logo from mid-sem docx)
