# Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification

B.Tech. final-year project, Dept. of Electronics & Communication Engineering, NIT Silchar.
Team: Sidhesh Mahesh Tavare (2314037), Nikhil Kumar Singh (2314055). Supervisor: Dr. Arnab Nandi.

> **Draft project guide (2026-12-06).** It explains what the project is, where everything lives, and how the work
> progressed. Detailed, always-current status: `CLAUDE.md` §2, `docs_and_agents/progress/PROGRESS_LOG.md` and
> `docs_and_agents/action_plan/ACTION_PLAN.md`.

---

## 1. The project in one paragraph
A deep-learning model reads one heartbeat from an ECG (MIT-BIH Arrhythmia Database, lead II) and sorts it into 4 AAMI
classes:
- **N:** normal
- **S:** supraventricular ectopic
- **V:** ventricular ectopic
- **F:** fusion

Two things make the project more than "another 99% classifier":
1. **We test on patients the model has never seen** (inter-patient, DS1 → DS2), which is how it would be used in a hospital.
2. **We explain the model's decisions** (Grad-CAM, SHAP) and check that it looks at the medically meaningful parts of the
   beat (P wave, QRS, RR timing).

Robustness to noise and a small demo app follow.

## 2. Objectives and status
| # | Objective | Status |
|---|---|---|
| 0 | Reproduce one published paper (supervisor's rule): **Ahmed et al. 2023**, 1D CNN | ✅ macro F1 0.929 vs paper 0.93 |
| 1 | Preprocessing of raw MIT-BIH (filter, beats, RR features, AAMI N/S/V/F) | ✅ |
| 2 | Classifier that works on new patients (inter-patient) | ✅ 0.407 → **0.690** (P3, frozen) |
| 3 | Explainability: Grad-CAM + SHAP, region share (P/QRS/T), deletion test | ⏳ next |
| 4 | Robustness: NSTDB noise at 18/6/0 dB, accuracy and explanation stability | ⏳ |
| 5 | Streamlit demo | ⏳ |
| — | Stretch goals from the mid-sem report: INCART external test, MC-dropout uncertainty | optional |

The mid-sem report promised 3 objectives. The 5 above are the same work split into steps:
- report objective 1 = objectives 1 + 2
- report objective 2 = objective 3
- report objective 3 = objective 4

## 3. How the work progressed (timeline)
| When | Step | Result |
|---|---|---|
| Oct 2026 | Literature survey: 37 papers sorted into 6 topics | `docs_and_agents/literature/papers/` |
| Oct 2026 | V1 / V2 notebooks on the pre-segmented Kaggle MIT-BIH data (5 classes, intra-patient) | V1 76.29% → V2 91.10% macro F1 |
| 6 Oct 2026 | **Mid-sem report + PPT submitted** | `docs_and_agents/reports/submitted/` |
| 11 Nov 2026 | Own pipeline on raw MIT-BIH (`code/src/ecgxai`): 100,630 beats, 4 classes | Obj 1 done |
| 11 Nov 2026 | v0/v1 experiments: CNN, CNN-LSTM+RR, ResNet, RR-only logistic regression; random and DS1/DS2 splits | intra ≈ 88–93%, inter 37–53%; best inter CNN+RR 52.67%; **LSTM hurt on new patients** |
| 6 Dec 2026 | Folder reorganised into `docs_and_agents/` + `code/` | this layout |
| 6 Dec 2026 | Supervisor rule: reproduce one paper first → **Ahmed 2023 chosen and reproduced** | intra macro F1 **0.929** (paper 0.93) |
| 6 Dec 2026 | Same paper model on new patients (A) | **0.407**: the paper's score mostly came from seeing the same patients |
| 6 Dec 2026 | + RR timing features (B) | 0.641 |
| 6 Dec 2026 | Proposed ladder P1 (template) → P2 (+ neighbour beats) → **P3 (+ augmentation)** | 0.556 → 0.633 → **0.690** |
| 6 Dec 2026 | P4: P3 + epoch chosen on 4 validation patients | 0.604 (worse; the 4-patient validation is too small) → **P3 frozen** |
| 6 Dec 2026 | Literature comparison of inter-patient results | `docs_and_agents/planning/LITERATURE_VS_OUR_WORK.md` |
| 10 Dec 2026 | Progress presentation | draft report in `docs_and_agents/reports/drafts/progress_report_10dec/` |
| from 11 Dec | Explainability (Obj 3) on P3, then noise (Obj 4), then demo (Obj 5) | planned |

### Results summary (seed 42, Ahmed 2023 model family)
| Run | Protocol | Macro F1 | F1 N / S / V / F |
|---|---|---|---|
| Paper reproduction | intra (random beats) | 0.929 | 0.995 / 0.895 / 0.977 / 0.850 |
| A: paper model | **inter (new patients)** | 0.407 | 0.878 / 0.166 / 0.574 / 0.009 |
| B: + RR | inter | 0.641 | 0.963 / 0.636 / 0.824 / 0.140 |
| P1: + template | inter | 0.556 | 0.969 / 0.322 / 0.896 / 0.038 |
| P2: + neighbours | inter | 0.633 | 0.974 / 0.433 / 0.895 / 0.230 |
| **P3: + augmentation (proposed)** | inter | **0.690** | 0.976 / 0.550 / 0.923 / 0.310 |
| P4: + validation-chosen epoch | inter | 0.604 | 0.971 / 0.481 / 0.925 / 0.039 |

Intra-patient and inter-patient numbers are **not** directly comparable. See
`docs_and_agents/planning/WHAT_WE_CHANGED_FROM_AHMED_2023.md`.

## 4. Folder map: what is what
```
FYP/
├─ README.md            ← this guide
├─ CLAUDE.md            ← rules + live status for the AI assistant (also a good human summary)
├─ .claude/skills/      ← 6 assistant "skills" (preprocess, train, log, kaggle, report, viva); index in docs_and_agents/agents/
├─ .gitignore
│
├─ docs_and_agents/     ← EVERYTHING YOU READ OR WRITE AS TEXT
│   ├─ progress/PROGRESS_LOG.md      ← append-only diary: one line per action, timestamped
│   ├─ action_plan/ACTION_PLAN.md    ← dated next steps (who does what, when)
│   ├─ planning/
│   │   ├─ PLAN.md, PIPELINE.md      ← overall plan; data/code contracts
│   │   ├─ experiment_log.md         ← interpretation of the v0/v1 experiments
│   │   ├─ WHAT_WE_CHANGED_FROM_AHMED_2023.md  ← paper → reproduction → inter-patient → RR → P1–P4, explained
│   │   ├─ LITERATURE_VS_OUR_WORK.md ← how other papers' inter-patient results compare with ours
│   │   └─ next_to_do/               ← Scope v4 (01 scope … 05 report wording), checklist, archives
│   ├─ studyguide/FYP_Study_Guide.md ← teaching notes for the viva (append-only; Stage 7 = paper reproduction)
│   ├─ literature/
│   │   ├─ papers/                   ← 39 PDFs sorted by topic + literature_review.csv (citation source [n] = row n)
│   │   ├─ papers_raw/               ← original downloads (duplicates, kept as-is)
│   │   ├─ implementations/          ← Hannun et al. 2019
│   │   └─ resources.txt             ← dataset links
│   ├─ reports/
│   │   ├─ submitted/                ← WHAT WAS GRADED (read-only, never edit)
│   │   ├─ drafts/report_and_ppt_filled/  ← mid-sem report/PPT versions + build scripts + figures
│   │   ├─ drafts/progress_report_10dec/  ← 10 Dec progress report (docx/pdf + figure/build scripts)
│   │   ├─ drafts/almost_final_report_and_ppt/  ← earliest drafts (historical)
│   │   └─ templates/                ← NIT Silchar report + PPT templates
│   └─ agents/README.md              ← what each assistant skill does
│
└─ code/                ← EVERYTHING THAT RUNS
    ├─ recreated_paper/  ← ★ Ahmed 2023 reproduction + our extensions (current main line)
    │   ├─ README.md               ← targets, deviations, all results (§6–§8)
    │   ├─ build_dataset.py        ← raw MIT-BIH → 180-sample beats, 4 classes (data/ahmed2023_beats.npz)
    │   ├─ add_rr_features.py      ← 5 RR timing features per beat
    │   ├─ model.py                ← the paper's 1D CNN (+ optional RR branch, extra channels, augmentation)
    │   ├─ train.py                ← training/evaluation; flags --split --rr --template --context --augment --val --select
    │   ├─ test_recreated.py       ← 10 tests
    │   ├─ kaggle_train*.ipynb     ← GPU notebooks: paper run, A/B, P1–P3, P4
    │   ├─ make_kaggle_bundle.py   ← zips code + data for Kaggle (into dist/, not in git)
    │   └─ results/                ← results-ahmed, results-ext (A, B), results-proposed (P1–P3), results-p4
    │                                 each run: metrics.json, history.csv, confusion matrices, curves, predictions
    ├─ src/ecgxai/       ← the earlier general pipeline (Obj 1/2 v0–v1): config, data, models, train, evaluate, xai/gradcam
    ├─ scripts/          ← prepare_data.py, run_experiment.py, summarise_results.py, make_kaggle_bundle.py
    ├─ configs/          ← one YAML per v0/v1 experiment
    ├─ results/          ← v0/v1 results: experiments.csv, RESULTS.md, runs/
    ├─ kaggle/           ← GPU driver notebook for the general pipeline
    ├─ notebooks/        ← V1, V2 (mid-sem, historical), V3 preprocessing demo
    ├─ tests/            ← pytest for the general pipeline
    ├─ data/             ← not in git (re-create with scripts/prepare_data.py)
    └─ requirements.txt
```

**Which files to read first:**
1. This README.
2. `docs_and_agents/planning/WHAT_WE_CHANGED_FROM_AHMED_2023.md`
3. `code/recreated_paper/README.md`
4. `docs_and_agents/planning/LITERATURE_VS_OUR_WORK.md`
5. The study guide, Stage 7.

## 5. Key ideas in plain words
- **Intra- vs inter-patient.** With a random beat split, the same person's beats are in both training and test, so the
  model can recognise *the person* instead of *the arrhythmia*. Inter-patient (DS1 → DS2) uses 22 patients for training
  and 22 different ones for testing. The paper model drops from 0.93 to 0.41 there.
- **RR features.** S beats come early. The time to the previous and next beat, divided by the patient's average,
  exposes that.
- **Template channel.** Each beat minus the patient's median beat: "how unusual is this beat *for this person*".
- **Neighbour beats.** The previous and next beat are given as extra channels.
- **Augmentation.** During training only, beats are randomly scaled and shifted and noise is added, imitating
  patient-to-patient differences.
- **Macro F1.** The average of the 4 per-class F1 scores, so the rare classes S and F count as much as N.

## 6. How to run (short)
```bash
python -m venv .venv && ./.venv/Scripts/python -m pip install -r code/requirements.txt
cd code/recreated_paper
../../.venv/Scripts/python build_dataset.py && ../../.venv/Scripts/python add_rr_features.py
../../.venv/Scripts/python -m pytest test_recreated.py -q
# full training: use the Kaggle notebooks (GPU T4), e.g. kaggle_train_proposed.ipynb for P3
```

## 7. Rules we follow
- The test set is never used to choose anything.
- Results are always labelled intra- or inter-patient.
- Macro F1 is the headline metric, with per-class P/R/F1 always reported.
- Negative results are reported honestly (P1, P4).
- Seed 42 for every run.
- Records 201/202 are the same patient (a small DS1/DS2 leak), and we say so.
