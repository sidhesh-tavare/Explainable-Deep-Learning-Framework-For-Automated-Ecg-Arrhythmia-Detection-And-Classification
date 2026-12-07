# CLAUDE.md: ECG XAI Final-Year Project

This file is the single entry point for any Claude session working in this folder. Read it fully before acting.
Detailed plan: `docs_and_agents/planning/PLAN.md`. Data and code contracts: `docs_and_agents/planning/PIPELINE.md`. Results: `code/results/RESULTS.md`.

---

## 1. Project identity

| | |
|---|---|
| **Title** | *Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification* |
| **Degree** | B.Tech. final-year project, Dept. of Electronics & Communication Engineering, NIT Silchar |
| **Team** | Sidhesh Mahesh Tavare (2314037), Nikhil Kumar Singh (2314055) |
| **Supervisor** | Dr. Arnab Nandi |
| **Mid-sem evaluation** | Done, submitted 6 Oct 2026 (`docs_and_agents/reports/submitted/Final 6 Oct 2026/`) |
| **Final evaluation** | Around Jan 2027 (exact date unknown; ask the user) |
| **Student level** | Basic ML knowledge. Everything must be explainable at the viva, from first principles. |

## 2. Status snapshot (update this section when a milestone changes)

**2026-12-06:** the folder was reorganised into `docs_and_agents/` (text) and `code/` (everything that runs), on branch `reorg-folders`. Old top-level paths in older notes map as follows: `docs/` → `docs_and_agents/planning/`, `next to do/` → `docs_and_agents/planning/next_to_do/`, `papers/` → `docs_and_agents/literature/papers/`, `submitted or under review/` → `docs_and_agents/reports/submitted/`, `src|scripts|configs|tests|results|data|notebooks|kaggle/` → `code/...`.

**Paper reproduction (2026-12-06, `code/recreated_paper/`, seed 42 only per user rule):** Ahmed 2023 reproduced, intra-patient macro F1 0.929 (paper 0.93). Same model inter-patient (DS1→DS2) 0.407; + RR 0.641. Proposed ladder (inter, seed 42): P1 template 0.556, P2 + context 0.633, **P3 + augment 0.690 = FROZEN proposed model**; P4 (P3 + record-wise val + best epoch) 0.604, worse: noisy 4-patient validation; P5 (P3 + adversarial patient head) 0.615, worse; MC dropout on P3: refer 10% of beats → 66% of errors caught, answered macro F1 0.731 (README §8, LITERATURE_VS_OUR_WORK.md §10).

**Done before this repo setup (Oct 2026):**
- Literature survey: 36–37 papers in `docs_and_agents/literature/papers/` (index in `docs_and_agents/literature/papers/literature_review.csv`).
- V1 and V2 notebooks (`code/notebooks/V1`, `code/notebooks/V2`) on the **pre-segmented Kaggle MIT-BIH dataset** (Kachuee et al.): 187 samples at 125 Hz, 5 classes, **intra-patient**.
  - V1 baseline 1D CNN: accuracy 94.41%, macro F1 76.29%.
  - V2 final model (residual CNN, sqrt class weights, epoch chosen on val macro F1, tuned scales): accuracy 98.41%, macro F1 91.10%.
  - These are development baselines only. They are not comparable with raw-MIT-BIH, 4-class or inter-patient results.

**Current milestone, Milestone 1 = Objectives 1 + 2 (Scope v4):**
- [x] Code skeleton `code/src/ecgxai/`, configs, tests, Kaggle driver, docs, skills.
- [x] Obj 1: raw MIT-BIH preprocessing → `code/data/processed/mitdb_beats.npz` + class-count table (2026-11-11).
  100,630 beats; DS1 N/S/V/F = 45,824 / 943 / 3,788 / 414; DS2 = 44,218 / 1,836 / 3,219 / 388.
- [~] Obj 2: CNN vs CNN-LSTM+RR (+ ResNet comparison), on random (intra) and DS1/DS2 (inter) splits; results in `code/results/`.
  - v0 → v1 done (see `docs_and_agents/planning/experiment_log.md`). Intra-patient ≈ 88–93% macro F1, inter-patient 37–53%.
  - Best inter-patient so far: **CNN + RR branch 52.67%**. The RR-only logistic regression gets 47.35% and has the best S recall.
  - The LSTM *hurts* on unseen patients (it memorises patient shape). F ≈ 0 for all models (F lives in records 208/213 only).
  - **v2 NOT finished** (checked 2026-12-06): the local run of 3-fold record-wise CV on DS1 (`val_mode: cv`, default since v2) stopped at fold 1, epoch 8 (`code/results/milestone1_v2_run.log`). It left an incomplete run folder `code/results/runs/20261111-113029_cnnlstm_rr_ds_s42/` (config + figures, no metrics). No v2 row in `experiments.csv`. Re-run, preferably on Kaggle.
  - `docs_and_agents/planning/next_to_do/03_checklist.md` is behind reality (Week 2+ items not ticked although the v0/v1 runs exist).
  - Open decision for the report: the "proposed" model may become CNN + RR rather than CNN-LSTM + RR. Discuss with the user once v2 and the seeds are in.
- [ ] Study-guide sections for Obj 1 and 2, and report-ready tables.

**Next milestones:**
- Obj 3: Grad-CAM + Gradient SHAP + region-share + deletion test.
- Obj 4: NSTDB noise robustness + heatmap stability.
- Obj 5: Streamlit demo.

## 3. Objectives: two lists exist, know both

The **submitted mid-sem report** promises **3 objectives**:
1. A patient-independent hybrid classifier (DS1/DS2) **with external testing on a second database (INCART)**.
2. Validated explanations (SHAP, Grad-CAM; consistency and agreement with P/QRS/RR).
3. Robustness of predictions and explanations under NSTDB noise, **with uncertainty (MC dropout)**.

**Scope v4** (`docs_and_agents/planning/next_to_do/05_report_wording.md`, what we actually build) splits this into **5 objectives**:

| # | Scope v4 objective | Maps to report objective | Status |
|---|---|---|---|
| 1 | Preprocessing pipeline for raw MIT-BIH (filter, segment, RR, AAMI N/S/V/F) | 1 | Milestone 1 |
| 2 | CNN baseline vs CNN-LSTM+RR on intra- and inter-patient splits, per-class P/R/F1 | 1 | Milestone 1 |
| 3 | Grad-CAM + SHAP, with region share (P/QRS/T) and deletion test | 2 | next |
| 4 | NSTDB muscle-artefact noise at SNR 18/6/0 dB, F1 and explanation stability | 3 | next |
| 5 | Streamlit dashboard | (presentation) | last |

The report wrote **INCART external test** and **MC dropout** as "stretch goal / if time permits". Treat them as stretch goals. The **final report must reconcile** the 3-objective and 5-objective wording; raise this with the user when writing it.

## 4. Directory map and sources of truth

```
FYP/                         ← open Claude Code HERE (CLAUDE.md + .claude/ auto-load only from this level)
├─ CLAUDE.md                 ← you are here
├─ .claude/skills/           ← the 6 project skills ("agents"); index: docs_and_agents/agents/README.md
├─ .venv/                    ← project venv (stays at top level; run code as ./.venv/Scripts/python code/...)
│
├─ docs_and_agents/          ← EVERYTHING YOU READ / WRITE AS TEXT
│   ├─ agents/README.md      ← what each skill does, when to use it, which files it touches
│   ├─ progress/PROGRESS_LOG.md  ← APPEND-ONLY timestamped log: one line per action (see §12)
│   ├─ action_plan/ACTION_PLAN.md ← dated next steps (phases A–G), tick + re-date, never delete
│   ├─ planning/             ← PLAN.md (living plan), PIPELINE.md (data/code contracts), experiment_log.md
│   │   └─ next_to_do/       ← Scope v4 (01_scope … 05_report_wording), 03_checklist.md, archive_*/
│   ├─ studyguide/FYP_Study_Guide.md  ← teaching notes, APPEND-ONLY, progress log at the top
│   ├─ literature/
│   │   ├─ papers/           ← sorted PDFs (01_xai … 06_robustness, _unsorted) + index.csv + literature_review.csv/.md (citation source)
│   │   ├─ papers_raw/       ← original downloads (≈ duplicates of papers/, kept as-is)
│   │   ├─ implementations/  ← Hannun et al. 2019 (Nature Med)
│   │   └─ resources.txt     ← dataset links
│   └─ reports/
│       ├─ submitted/        ← SUBMITTED FILES: READ-ONLY, never modify ("Final 6 Oct 2026/" = what was graded)
│       ├─ drafts/report_and_ppt_filled/  ← mid-sem drafts + build scripts (scripts/*.py) + figures/
│       ├─ drafts/almost_final_report_and_ppt/  ← earliest drafts (do not rebuild from these)
│       └─ templates/        ← NIT Silchar report and PPT templates
│
└─ code/                     ← EVERYTHING THAT RUNS (self-contained: config.ROOT = code/)
    ├─ src/ecgxai/           ← ALL pipeline code (importable package)
    │   ├─ config.py         ← constants: FS, window, classes, AAMI map, DS1/DS2, paced records, paths
    │   ├─ data/             ← download.py, preprocess.py (Obj 1), splits.py
    │   ├─ models/           ← cnn.py, cnn_lstm_rr.py, resnet.py, common.py (shared front end / head)
    │   ├─ train.py          ← training loop (best epoch on val macro F1, sqrt class weights)
    │   ├─ evaluate.py       ← metrics, confusion matrix and plots, tune_scales
    │   ├─ experiment.py     ← config → run folder + CSV row (DEFAULTS live here)
    │   ├─ viz/preprocessing_figs.py  ← Obj-1 figures
    │   └─ xai/gradcam.py    ← ported from V2, for Obj 3
    ├─ scripts/              ← prepare_data.py, run_experiment.py, summarise_results.py, make_kaggle_bundle.py, make_preprocessing_pdf.py
    ├─ configs/              ← one YAML per experiment (+ configs/ablation/)
    ├─ kaggle/train_on_kaggle.ipynb  ← thin GPU driver
    ├─ tests/                ← pytest
    ├─ results/              ← experiments.csv, RESULTS.md, runs/<run_id>/ (git keeps metrics and figures, not models)
    ├─ data/                 ← git-ignored; raw/mitdb + processed/mitdb_beats.npz (re-create with prepare_data.py)
    ├─ notebooks/V1, V2      ← mid-sem notebooks + their analysis .md (historical, do not edit)
    ├─ notebooks/V3_preprocessing_demo/  ← Obj-1 walkthrough notebook; PDF: code/data/preprocessing_demo.pdf
    └─ requirements.txt
```

**Rules for sources of truth:**
- `docs_and_agents/reports/submitted/` is **never edited**. To build on it, copy it to a new versioned file.
- `docs_and_agents/reports/drafts/report_and_ppt_filled/`: do **not** rebuild from `docs_and_agents/reports/drafts/almost_final_report_and_ppt/`, because the user hand-edited later versions. New report versions are always new files (`..._v6.docx`), made by a script in `docs_and_agents/reports/drafts/report_and_ppt_filled/scripts/`.
- `docs_and_agents/studyguide/FYP_Study_Guide.md` is **append-only**. Add a new stage or section and update the progress log at the top. Never rewrite earlier stages unless the user asks.
- `code/notebooks/` are historical. New code goes in `code/src/`.
- Design constants (window, filter band, classes, DS lists) live **only** in `code/src/ecgxai/config.py`, and must match the report's Methodology chapter.

## 5. How to run the pipeline

Use the project venv (Python 3.12, TF 2.20 CPU, Keras 3). On Windows, prefix with `PYTHONIOENCODING=utf-8` when printing non-ASCII.

```bash
# one-time setup
python -m venv .venv && ./.venv/Scripts/python -m pip install -r code/requirements.txt

# Objective 1: download MIT-BIH (~100 MB) and build the beat dataset + class-count table
./.venv/Scripts/python code/scripts/prepare_data.py

# tests (data-dependent tests skip until the npz exists)
./.venv/Scripts/python -m pytest code/tests -q

# Objective 2: local CPU smoke test (1 epoch, ~3k beats), writes to code/results/smoke/
./.venv/Scripts/python code/scripts/run_experiment.py --config code/configs/cnn_ds.yaml --smoke

# full run (Kaggle GPU recommended; local CPU works but is slow, ~30-60 min per config)
./.venv/Scripts/python code/scripts/run_experiment.py --config code/configs/cnnlstm_rr_ds.yaml [--seed 43]

# tables for the report
./.venv/Scripts/python code/scripts/summarise_results.py      # -> code/results/RESULTS.md
```

**Kaggle (full training):** see the `kaggle-run` skill. In short: `code/scripts/make_kaggle_bundle.py --with-data`, upload it as a dataset, run `code/kaggle/train_on_kaggle.ipynb` with GPU T4 and Internet on, then download `results.zip` and unzip it into `code/` (it contains `results/`).

## 6. Experiment rules (non-negotiable; examiners check these)

1. **The test set is never used for any choice**: not for epoch, model, threshold or hyper-parameter. Epoch is chosen on **validation macro F1**. `tune_scales` is fitted on validation only, and its result is reported **separately** (`test_tuned`).
2. **Inter-patient validation is record-wise inside DS1.** `splits.choose_val_records` picks 4 DS1 records deterministically. **DS2 is never looked at** before final testing.
3. **Class weights are computed from the training partition only.** The default is sqrt-balanced (report Table 7).
4. **Always label results as intra-patient or inter-patient.** Never put the two in the same comparison without saying so. Inter-patient (DS1→DS2) is the main result.
5. **Macro F1 is the headline metric.** Always also report per-class P/R/F1, because S and F are what matter.
6. **Every run is reproducible.** The resolved config, seed, metrics, history and predictions are saved in `code/results/runs/<run_id>/`, with one row in `code/results/experiments.csv`. Smoke runs go to `code/results/smoke/` and never reach the main CSV.
7. **Change one thing at a time** when comparing (V2 style). Record what changed in `docs_and_agents/planning/experiment_log.md`.
8. **Report negative results honestly.** If something gets worse, say so (as V2 did for E2 and E4).
9. **Records 201 and 202 are the same patient**, a known small DS1/DS2 leak. Mention it before an examiner does.

## 7. Coding conventions

- **TensorFlow / Keras only** (matches the report's Tools section). No PyTorch.
- Logic goes in `code/src/ecgxai/` as plain functions. Scripts and notebooks are thin drivers.
- All builders share `build(n_samples, n_classes, bn_momentum, use_rr, n_rr)`. Two-input models take `[beat, rr]`.
- The last conv activation is always named **`gradcam_target`** (needed by `xai/gradcam.py`).
- Paths come from `config.py`, with env-var overrides `ECGXAI_DATA_DIR`, `ECGXAI_RESULTS_DIR` and `ECGXAI_BEATS_NPZ` for Kaggle. Never hard-code Windows paths in `code/src/`.
- New config keys must be added to `experiment.DEFAULTS`. Unknown keys raise an error on purpose.
- Add or adjust a test in `code/tests/` when changing preprocessing or splits.
- Keep comments short and viva-oriented: say *why*, and cite the report or study-guide section.

## 8. Writing conventions (report, PPT, study guide)

- Citation `[n]` = row *n* of `docs_and_agents/literature/papers/literature_review.csv`. `p.X` = **PDF page number**. Every quoted number needs a page, otherwise write "not stated in paper".
- If the CSV and the PDF disagree, **trust the PDF** and fix the CSV (back it up first).
- The submitted report uses **its own** reference numbering ([1]–[38]). When writing report text, use the report's numbers, not CSV rows. Check the report's reference list.
- Plain, explainable wording with worked numbers. Teaching material gets **"Say it in the viva"** boxes.
- Never invent results or numbers. If a value isn't in `code/results/` or a paper, don't write it.
- Do not copy the de Chazal class counts or literature numbers from memory into the report. Verify them against our `class_counts.csv` or the paper PDF.

## 9. Gotchas

- **Windows console encoding:** printing docx or pptx text with `−`, `•`, `≈` crashes cp1252. Set `PYTHONIOENCODING=utf-8`.
- **python-pptx:** new text boxes already contain `<a:spAutoFit>`. Adding a second one makes PowerPoint refuse to open the file.
- **Office lock files** (`~$*.docx/pptx`) are git-ignored. Never commit them.
- **TensorFlow on native Windows is CPU-only.** The RTX 3050 is not usable by TF here. Use Kaggle for full training.
- **Kaggle:** turn Internet on (pip install wfdb, PhysioNet download). `/kaggle/input` is read-only; outputs go to `/kaggle/working`.
- **MIT-BIH:** records 102 and 104 have no MLII lead, and 102/104/107/217 are paced and excluded. Beat windows near record edges are dropped, so counts differ slightly from papers.
- **Notebooks:** use the kernel "Python (FYP .venv)" (`fyp-venv`, installed inside `.venv`). To run headless:
  `JUPYTER_PATH=.venv/share/jupyter .venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace <nb>`.
  The default `python3` kernel is the system Python, which has no wfdb or TF.
- **`code/data/` is git-ignored**, including `code/data/preprocessing_demo.pdf`. Copy figures to `docs_and_agents/reports/drafts/report_and_ppt_filled/figures/` if they must be versioned.
- **Keras 3:** save with `.keras`. The V1/V2 `.h5` files are legacy.
- **Do not reuse the V2 `augment` as-is**, because it assumed zero-padded beats. `train.augment` is the z-score version, off by default.

## 10. Project skills (`.claude/skills/`)

Full index with inputs/outputs: `docs_and_agents/agents/README.md`. The skill files must stay in `.claude/skills/` at the top level, because that is the only place Claude Code loads them from.

| Skill | Use when |
|---|---|
| `preprocess-mitbih` | Building, changing or checking the Obj-1 data stage (npz, class counts, AAMI map) |
| `train-evaluate` | Creating or adjusting a config, smoke-testing, running a full experiment locally |
| `log-experiment` | Right after any non-smoke run: log the CSV, RESULTS.md and experiment_log.md interpretation |
| `kaggle-run` | Moving training to Kaggle GPU and bringing results back |
| `report-sync` | Turning results into report or PPT tables, figures and wording (final report) |
| `viva-explain` | Teaching a new stage in the study guide (first-principles, worked numbers, viva boxes) |

## 11. Definition of done: Milestone 1

- `pytest code/tests -q` passes with the real npz present (no skips).
- `code/data/processed/class_counts.csv` exists, and the counts are plausible against the de Chazal DS1/DS2 numbers (checked against a paper before citing).
- All 6 configs in `code/configs/*.yaml` have a non-smoke row in `code/results/experiments.csv`, and `code/results/RESULTS.md` is regenerated.
- `docs_and_agents/planning/experiment_log.md` interprets the results. Expected, not guaranteed: inter-patient macro F1 clearly below intra-patient, and RR features raising S recall.
- The study guide has appended sections for Obj 1 and 2. `docs_and_agents/planning/next_to_do/03_checklist.md` is ticked.

## 12. Working with this user

- **After every meaningful action** (run started or finished, file or feature created, decision taken, result obtained), append one line to `docs_and_agents/progress/PROGRESS_LOG.md`: `YYYY-MM-DD HH:MM | area | what → result/file` (time from `date`). Never edit old lines.
- Keep `docs_and_agents/action_plan/ACTION_PLAN.md` current: tick finished steps and re-date slipped ones. When the user asks "what next", answer from it.
- **Paper reproduction** (supervisor requirement): Ahmed et al. 2023 in `code/recreated_paper/` (README has targets + deviations). Results there are intra-patient (random beat split).
- Explain before doing anything large. Plan first, and document plans in `docs_and_agents/planning/`.
- Ask for missing facts (dates, supervisor requirements) rather than guess.
- Commit only when asked, on a branch, never on `main` directly.
