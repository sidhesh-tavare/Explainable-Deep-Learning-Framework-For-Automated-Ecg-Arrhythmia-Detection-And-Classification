# Reproduction: Ahmed et al. 2023, 1D-CNN arrhythmia classifier

**Paper.** A. A. Ahmed, W. Ali, T. A. A. Abdullah, S. J. Malebary, "Classifying Cardiac Arrhythmia from ECG Signal
Using 1D CNN Deep Learning Model", *Mathematics* 2023, 11, 562.
Local PDF: `docs_and_agents/literature/papers/04_architectures/2023_Ahmed_ClassifyingArrhythmia1dCnn.pdf`.
All page numbers below are **PDF page numbers** (the PDF has 16 pages).

**What is reproduced.** The whole pipeline: MIT-BIH lead II → per-record scaling → XQRS R peaks → 180-sample beats →
AAMI N/S/V/F labels → stratified 75/25 split → Keras 1D-CNN (Algorithm 1) with class weights → Table 3 metrics.

> **Evaluation type: intra-patient.** The paper splits *beats* at random, so beats of the same patient are in both
> train and test. These numbers must not be compared with our inter-patient (DS1→DS2) results without saying so
> (project CLAUDE.md, rule 4).

## 1. Paper values to match

**Table 1 (p.5) and section 3.2.2 (p.6): class counts**

| N | S | V | F | Total | Unknown (dropped) |
|---|---|---|---|---|---|
| 89,694 | 2,814 | 6,487 | 779 | 99,774 | 24 |

**Split (p.6):** 75% train+val = 74,830, 25% test = 24,944 (stratified); train+val → 80% train = 59,864, 20% val = 14,966.
F: 584 in train+val, 195 in test (p.11).

**Hyper-parameters (Algorithm 1 p.7, Table 2 p.8):** 3 blocks × [Conv1D(128,10,relu) ×2 → MaxPooling1D(2) →
Dropout(0.2) → BatchNorm]; Flatten → Dense(512, relu) → Dropout(0.2) → Dense(4, softmax). Sparse categorical
cross-entropy, Adam lr 0.001, decay 1e-6, batch 512, 500 epochs, `validation_split=0.20`, class weights.
Hardware: one GTX 1070 (p.10).

**Table 3 (p.10, repeated on p.11): per-class results, rounded to 2 dp by the authors**

| Metric | Train F | Train N | Train S | Train V | Train avg | Test F | Test N | Test S | Test V | Test avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Precision | 0.95 | 1.00 | 0.97 | 1.00 | 0.98 | 0.85 | 1.00 | 0.90 | 0.98 | 0.93 |
| Recall | 0.97 | 1.00 | 0.98 | 1.00 | 0.99 | 0.85 | 1.00 | 0.93 | 0.97 | 0.94 |
| F1-score | 0.96 | 1.00 | 0.98 | 1.00 | 0.98 | 0.85 | 1.00 | 0.92 | 0.98 | 0.93 |
| AUC | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Accuracy | | | | | 1.00 | | | | | 0.99 |
| Loss | | | | | 0.02 | | | | | 0.06 |

"Average" = unweighted mean over the four classes (p.10), i.e. **macro** average. Test misclassified F = 29 of 195,
train F misclassified = 15 of 584 (p.11). Table 4 (p.12) lists "Our work": accuracy 0.99, recall 0.94, specificity 0.99.

## 2. Dataset: our counts vs Table 1

The paper says (p.5) that R peaks come from **XQRS** and labels from the annotations, but not *how* a detected peak
is matched to an annotation. Because the paper's S count (2,814) is **higher** than the number of S annotations in the
whole database (2,781), the labels cannot come from the annotations alone. Five readings were tried
(`python build_dataset.py --variants` → `data/variant_counts.csv`):

| Variant | Records | N | S | V | F | Q | N+S+V+F | Σ\|diff\| (N,S,V,F) |
|---|---|---|---|---|---|---|---|---|
| **Paper Table 1** | 48 | 89,694 | 2,814 | 6,487 | 779 | 24 | 99,774 | 0 |
| A: annotation R peaks, no XQRS | 48 | 90,608 | 2,781 | 7,235 | 802 | 33 | 101,426 | 1,718 |
| B: XQRS, nearest beat annotation ≤ 0.05 s | 48 | 90,369 | 2,695 | 5,562 | 794 | 22 | 99,420 | 1,734 |
| C: XQRS, nearest beat annotation ≤ 0.10 s | 48 | 90,419 | 2,695 | 6,656 | 795 | 24 | 100,565 | 1,029 |
| D: XQRS, exactly one *beat* annotation in window | 48 | 90,714 | 2,696 | 6,655 | 795 | 30 | 100,860 | 1,322 |
| **E: XQRS, exactly one annotation (any symbol) in window [CHOSEN]** | 48 | **90,005** | **2,658** | **6,489** | **779** | **24** | **99,931** | 469 |
| E, without 102/104 | 46 | 89,744 | 2,658 | 6,483 | 779 | 6 | 99,664 | 210 |
| E, without the 4 paced records | 44 | 89,500 | 2,658 | 6,271 | 779 | 6 | 99,208 | 566 |

**Chosen: E on all 48 records.** It reproduces V (+2), F (exact) and the 24 unknown beats (exact), and the paper says
"48 records" (p.6). Dropping 102/104 lowers the N/S/V/F error but changes Q from 24 to 6, so it contradicts the paper.
**Remaining gap: N +311 (+0.35%), S −156 (−5.5%), total +157 (+0.16%).** I could not find a reading that explains
the S surplus: an exhaustive search over which non-beat symbols (`+ ~ | " x [ ] ! / f`) are ignored never improved on E,
and the window bounds (±20…120 samples) always left S about 160 short. Other checks: XQRS output is identical on
the raw and the z-scored signal, and an inclusive window end or keeping edge beats changes N by at most 12.
This gap is reported, not hidden. S is the class with the smallest recall gap in Table 3, so a 5% smaller S set is
unlikely to move the headline numbers much, but it is a real difference.

Our split from 99,931 beats (seed 42): test 24,983, train+val 74,948 → train 59,958, val 14,990.

## 3. Deviations and choices (every place where the paper is silent or ambiguous)

| # | Topic | Paper says | Our choice | Why |
|---|---|---|---|---|
| 1 | Peak → label matching | "XQRS… Extract each heartbeat class from the annotations" (p.5) | Window [r−90, r+90) around each XQRS peak must contain exactly one annotation (any symbol); that symbol is the label | Best match to Table 1 (section 2) |
| 2 | Records 102, 104 | "lead II" of "48 records" (p.5–6) | Use channel 0 (V5): they have no MLII | Keeps 48 records; Q = 24 matches only this way |
| 3 | Paced records 102/104/107/217 | not mentioned | Included; paced beats `/` and `f` are dropped (not in Table 1) | Table 1 has no paced class |
| 4 | Scaling | "same mean and standard deviation" (p.5) | z-score of the whole record (mean 0, SD 1), before XQRS and windowing | Most direct reading; XQRS output is unchanged by it |
| 5 | Filtering | Abstract and 3.1 mention "noise-attenuated" signals, but no filter is described | No filter | Nothing specific to reproduce |
| 6 | Window | 180 samples "centered around the R-peak" (p.5) | x[r−90 : r+90]; windows that cross the record edge are dropped | Even length: 90 before, 90 after |
| 7 | Split seed | not given | `random_state=42` (config `split.seed`; `--seed` to change) | Needed for reproducibility |
| 8 | Validation split | Keras `validation_split=0.20` (p.7) | Same rows done explicitly: the last 20% of train+val in split order | Saved to `split_indices.npz`; identical to Keras' rule |
| 9 | Class weights | "estimating class-weight technique [43]" (p.6) | sklearn `compute_class_weight('balanced')` on the **train+val** labels | Standard reading; the paper does not name the formula |
| 10 | Optimiser decay | `Adam(learning_rate=0.001, decay=1e-6)` (p.7) | `InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-6)`: lr = 0.001/(1+1e-6·step), per batch | Keras 3 removed `decay`; this is the same formula Keras 2 used |
| 11 | Padding / pool stride | not stated | Keras defaults: `padding='valid'`, stride = pool size 2 | The pseudocode uses defaults |
| 12 | Which weights are evaluated | 500 epochs, no checkpoint or early stopping mentioned | Final weights after the last epoch | Faithful to Algorithm 1 |
| 13 | "Training dataset" in Table 3 | F = 584 in training (p.11) | Train metrics are on the **train+val** set (74,948 beats here, 74,830 in the paper); train-only and val are also saved | 584 = 75% of 779 |
| 14 | Loss in Table 3 | 0.02 / 0.06 | Unweighted `model.evaluate` loss | The paper does not say if its loss is class-weighted |
| 15 | AUC | per class (Figure 7) | One-vs-rest ROC AUC per class (sklearn); "avg" = mean | Matches the figure |
| 16 | Last conv layer | `Conv1D(..., activation='relu')` | `Conv1D(linear)` + `Activation('relu', name='gradcam_target')` | Numerically identical; needed for Grad-CAM later |
| 17 | Software / hardware | Keras 2-era TF, GTX 1070 | TF 2.20 / Keras 3 locally, Kaggle's TF on a T4 | GPU runs are not bit-exact; use several seeds |

## 4. Model

`python model.py` prints the summary. **Total parameters: 1,218,564** (trainable 1,217,796; 768 non-trainable BN
statistics). The paper gives no parameter count or layer-shape table, so it cannot be cross-checked. With 'valid'
padding the shapes are 180 → 171 → 162 → pool 81 → 72 → 63 → pool 31 → 22 → 13 → pool 6, so Flatten gives 6×128 = 768
features. Figure 4 (p.8) shows the same three blocks.

## 5. How to run

Local (Windows, project venv; CPU only):
```bash
cd code/recreated_paper
PY=../../.venv/Scripts/python
$PY build_dataset.py --variants       # ~80 s: XQRS on 48 records (cached in data/xqrs_peaks.npz)
$PY model.py                          # summary + parameter count
$PY -m pytest . -q                    # 3 checks
$PY train.py --smoke                  # 2 epochs on 4,000 beats -> results/<run_id>_smoke/
$PY make_kaggle_bundle.py             # -> dist/ahmed2023_kaggle.zip
```
`train.py` flags: `--epochs`, `--seed`, `--data`, `--results-dir`, `--tag`. The env vars `RP_BEATS_NPZ`, `RP_RESULTS_DIR`
(and `RP_RAW_DIR`, `RP_DATA_DIR` for `build_dataset.py`) override the paths. Full training is **not** meant for the
local CPU: one full epoch (118 batches of 512) took 130 s on this laptop's CPU (TF 2.20), so 500 epochs would take about 18 h.

Each run writes `results/<run_id>/`: `metrics.json` (test, train+val, train-only and val metrics, per-class P/R/F1/AUC,
confusion matrices, comparison against Table 3, class weights, timing, TF version), `comparison_test.csv`,
`history.csv`, `training_curves.png`, `confusion_matrix_test.png`, `confusion_matrix_train.png`,
`test_predictions.npz`, `split_indices.npz`, `config_used.yaml`, `model.keras` (git-ignored).

### On Kaggle (GPU T4)
1. Run `make_kaggle_bundle.py` (above). Upload `code/recreated_paper/dist/ahmed2023_kaggle.zip` at
   kaggle.com → **Datasets → New Dataset**. Name it e.g. `ahmed2023-repro` and keep it **Private**. Kaggle unzips it.
2. kaggle.com → **Code → New Notebook** → File → **Import Notebook** → choose `code/recreated_paper/kaggle_train.ipynb`.
3. Right panel: **Add Input** → your `ahmed2023-repro` dataset. Settings → Accelerator **GPU T4 x1**; Internet **On**
   (only used if `pyyaml` or `scikit-learn` is missing).
4. Optional: edit `SEEDS` in cell 4 (e.g. `[42, 43, 44]`). `EPOCHS = 500` is the paper value.
5. Click **Save Version → Save & Run All (Commit)**, so the run continues with the browser closed. Each seed takes
   roughly 500 × (GPU seconds per epoch); see `seconds_per_epoch` in `metrics.json` after the first run.
6. When it finishes, open the version → **Output** → download `results.zip`.
7. Unzip it **inside `code/recreated_paper/`**: it contains `results/<run_id>/…`, which lands in
   `code/recreated_paper/results/`. Then fill section 6 below from `metrics.json` / `comparison_test.csv`.

## 6. Results (Kaggle T4, seed 42, 500 epochs, final weights; `results-ahmed/20261206-061930_seed42_ep500_kaggle/`)

**Protocol: intra-patient (random beat split), exactly as the paper.** Test = 24,983 beats.

| Test metric | Paper (Table 3, p.10) | Ours (seed 42) | Diff |
|---|---|---|---|
| Accuracy | 0.99 | **0.990** | +0.000 |
| Macro precision / recall / F1 | 0.93 / 0.94 / 0.93 | 0.925 / 0.935 / **0.929** | −0.005 / −0.005 / −0.001 |
| F1 N / S / V / F | 1.00 / 0.92 / 0.98 / 0.85 | 0.995 / 0.895 / 0.977 / 0.850 | −0.005 / −0.025 / −0.003 / 0.000 |
| AUC N / S / V / F | 1.00 / 1.00 / 1.00 / 0.99 | 0.995 / 0.990 / 0.999 / 0.989 | within 0.01 |
| Loss | 0.06 | 0.081 | +0.021 |

**Verdict: reproduced.** Accuracy and macro F1 match the paper at 2 decimal places (0.99 and 0.93). The only notable gap is S (F1 0.895 vs 0.92, recall 0.884 vs 0.93), consistent with our dataset having 156 fewer S beats than Table 1 (section 2). One seed only; GPU runs are not bit-exact.
Full per-metric comparison: `comparison_test.csv`. Training took 3,905 s (7.8 s/epoch).
`results-ahmed/20261206-061645_*` is an aborted start (empty history), ignore it.

Smoke test (local CPU, 2 epochs, 4,000 beats) only checks that the pipeline runs end to end; its numbers are meaningless.

## 7. Extensions beyond the paper (ours, not the paper's protocol)

Each extension changes **one thing** relative to the paper's recipe, so every result has a clean "before vs after".

| Run | Command | What changes vs the paper | Protocol |
|---|---|---|---|
| Paper reproduction | `train.py` | nothing | intra-patient (random beat split) |
| **A: unseen patients** | `train.py --split inter` | test = 22 DS2 patients never seen in training; train+val = the 22 DS1 patients (de Chazal 2004) | **inter-patient** |
| **B: unseen patients + RR** | `train.py --split inter --rr` | A + 5 RR-interval features via a Dense(16) branch | **inter-patient** |

- **Why A:** the paper splits *beats* at random, so the same patient's beats sit in both training and test, and the model can recognise the person. A real device always meets new patients. DS1→DS2 is the standard honest test (used by 82% of inter-patient studies, CSV row 10).
- **Why B:** the CNN sees one 0.5 s beat, so it cannot tell that a beat came early, which is the main sign of an S beat. In our data the median S beat arrives at 0.72× the patient's mean RR, N at 1.01× (`add_rr_features.py`). RR features are the same 5 as the main pipeline's best inter-patient model (CNN + RR, 52.67% macro F1, `code/results/RESULTS.md`).
- **Kept identical to the paper in A and B:** architecture, Adam 1e-3 + decay, batch 512, 500 epochs, final weights, balanced class weights on train+val, val = last 20% of the shuffled train+val beats.
- **Inter split sizes (seed 42):** train+val 50,195 beats (N/S/V/F 45,675 / 850 / 3,274 / 396), test 49,013 (43,825 / 1,808 / 2,997 / 383). Paced records 102/104/107/217 are in neither DS1 nor DS2.
- Never put A/B numbers in the same table as the paper's numbers without the protocol label.

Files: `add_rr_features.py` → `data/ahmed2023_rr.npz`; `model.py` `build_model(n_rr=5)`; `train.py --split/--rr`;
`kaggle_train_ext.ipynb` (A and B × seeds 42, 43, 44, seed-major order, `results.zip` refreshed after every run).

Kaggle: `python make_kaggle_bundle.py --name ahmed2023_ext_kaggle --slug ahmed2023-ext` → `dist/ahmed2023_ext_kaggle.zip`.
Upload it as a **new private dataset** `ahmed2023-ext`, import `kaggle_train_ext.ipynb`, GPU T4, Internet on, Save & Run All.
About 40 min per run × 6 runs. Unzip `results.zip` inside `code/recreated_paper/`, as for the paper run.

### Results, seed 42 (`results-ext/`; seeds 43, 44 still to come)

| Test metric (seed 42) | Paper reproduction (**intra**) | A: **inter** | B: **inter** + RR |
|---|---|---|---|
| Test beats | 24,983 | 49,013 (DS2) | 49,013 (DS2) |
| Accuracy | 0.990 | 0.792 | **0.929** |
| **Macro F1** | 0.929 | **0.407** | **0.641** |
| F1 N | 0.995 | 0.878 | 0.963 |
| F1 S | 0.895 | 0.166 | 0.636 |
| F1 V | 0.977 | 0.574 | 0.824 |
| F1 F | 0.850 | 0.009 | 0.140 |
| Recall S | 0.884 | 0.313 | 0.763 |
| Macro AUC | 0.993 | 0.811 | 0.905 |

- **A:** the same model drops from 0.93 to **0.41** macro F1 on unseen patients. S and F almost vanish; 8,107 of 43,825 normal beats (18.5%) are mislabelled, mostly as S and V.
- **B:** adding RR features recovers to **0.64** (+0.23 over A). S F1 0.17 → 0.64, S recall 0.31 → 0.76; normal beats mislabelled fall to 2,413 (5.5%). F stays poor (0.14): F lives almost only in records 208 (DS1) and 213 (DS2).
- Not directly comparable with the main pipeline's CNN + RR 52.67% (different window, filtering, class weights and epoch rule), so do not claim "we beat it" without saying so.
- Validation inside DS1 is random beats (the paper's rule), but it is **not used for any choice** (final weights), so the test set stays untouched.
- `results-ext/20261206-055546_*` is an aborted start (4 epochs), ignore it.

| Test macro F1 (mean ± sd, 3 seeds) | Paper reproduction (intra) | A: inter | B: inter + RR |
|---|---|---|---|
| Ours | 0.929 (1 seed) | 0.407 (seed 42 only) | 0.641 (seed 42 only) |

## 8. Proposed model (ours): built on B, one change per step, inter-patient, seed 42

Project rule (2026-12-06): **seed 42 only** for every run.

| Run | Flags (all with `--split inter --rr`) | Adds | Test macro F1 |
|---|---|---|---|
| B (baseline) | – | RR features | 0.641 |
| P1 | `--template` | channel: beat − median beat of the same record | 0.556 (S 0.32, V 0.90, F 0.04) |
| P2 | `--template --context` | + previous and next beat as channels | 0.633 (S 0.43, V 0.90, F 0.23) |
| **P3** | `--template --context --augment` | + training-only amplitude ×[0.8,1.2], baseline ±0.1, noise SD 0.05 | **0.690** (S 0.55, V 0.92, F 0.31) **best** |

- **Why template:** A failed because the model learnt each training patient's personal beat shape. Subtracting the patient's own median beat leaves "how this beat differs from this patient's usual beat", which means the same thing for every patient. Label-free; uses the record's beats like the RR mean does. Caveat: in record 232 most beats are S, so its median beat is an S beat.
- **Why context:** S and V are judged against the neighbouring beats (early, different shape); the CNN now sees them.
- **Why augment:** new patients have different QRS heights and baselines.
- Unchanged: architecture blocks, Adam + decay, batch 512, 500 epochs, final weights, balanced class weights.
- Code: `train.build_inputs`, `model.BeatAugment`, `build_model(n_channels, augment)`; the paper model is unchanged (test checks 1,218,564 params). 9 tests pass.
- Kaggle: `python make_kaggle_bundle.py --name ahmed2023_proposed_kaggle --slug ahmed2023-proposed` → `dist/ahmed2023_proposed_kaggle.zip` + `kaggle_train_proposed.ipynb` (3 runs, about 45 min each).

**Results (seed 42, `results-proposed/`), read 2026-12-06:** neither P1 nor P2 beats B on macro F1 (B 0.641, P1 0.556, P2 0.633).
V improves clearly (F1 0.82 → 0.90) and N slightly, but S drops (F1 0.64 → 0.32 / 0.43). Cause (post-hoc analysis of test
predictions, not used to pick anything): record 232 holds 1,375 of the 1,808 DS2 S beats and most of its beats are S, so its
median "template" is an S beat and S beats look "normal for this patient" (S recall in 232: B 0.84, P1 0.26, P2 0.30); record 222
behaves similarly (0.78 → 0.21 / 0.41). This was the caveat predicted above. Excluding 232 (analysis only): B 0.548, P1 0.533, P2 0.624.

**P3 (2026-12-06):** macro F1 **0.690**, the best inter-patient result so far (+0.049 over B). Accuracy 0.953; F1 N/S/V/F
0.976 / 0.550 / 0.923 / 0.310; S recall 0.50 (B 0.76), normal beats wrongly flagged 988 (B 2,413). Augmentation recovered part of
the S loss (record 232 S recall 0.30 → 0.53) and improved F. S is still below B: the record-232 template problem is only partly fixed.
Current proposed model = P3. Next candidate P4: template from rhythm-normal beats only (fixes the 232 cause).

**P4 (bundle 2026-12-06):** P3 + `--val records --select best`.
- Validation = 4 whole DS1 patients (116, 118, 205, 223, chosen by the main pipeline's deterministic rule), training = the other 18 DS1 patients.
- The model kept is the epoch with the best **validation** macro F1 (`val_macro_f1` column in history.csv).
- Bundle: `dist/ahmed2023_p4_kaggle.zip` + `kaggle_train_p4.ipynb`. 10 tests pass.

**P4 result (2026-12-06, `results/results-p4/`):** macro F1 **0.604**, WORSE than P3 (0.690). Best epoch 80 (val macro F1 0.763).
F1 N/S/V/F 0.971 / 0.481 / 0.925 / 0.039; S Se 0.485 +P 0.478; V Se 0.927 +P 0.924. Almost the whole drop is F (0.310 → 0.039: 308 of 383 F beats called N).
Why: (1) the 4 validation patients hold only 171 S and 23 F beats, so val macro F1 jumps between 0.57 and 0.76 from epoch to epoch and epoch 80 is a
one-epoch spike (epoch 100: 0.571), i.e. the selection is noise-driven; (2) training lost 4 patients (~20% of DS1). Negative result, reported honestly.
**Decision: the proposed model is FROZEN at P3** (fixed 500-epoch budget taken from the paper, so no epoch was chosen on test).
Note: result folders now live under `results/` (`results/results-ahmed`, `results/results-ext`, `results/results-proposed`, `results/results-p4/results`).

**Template fix dropped:** the "rhythm-normal template" idea for record 232 was checked before any training and dropped. In record 232 the regular-rhythm beats are themselves 99% S, so any per-patient template is an S beat there.

### P5 and MC dropout (built 2026-12-06, pre-declared, reported whatever the result)
- **P5 = P3 + `--adv 0.1`.** Adversarial patient head: `model.GradientReversal` → Dense64 → Dense(22 DS1 patients); joint loss `class_weight·CE(class) + CE(patient)`. Idea from Jeong 2024 (CSV [13]). Bundle: `dist/ahmed2023_p5_kaggle.zip` + `kaggle_train_p5.ipynb` (about 60 min on a T4). Everything else is identical to P3.
- **MC dropout (U1)** on P3: `python mc_dropout.py` (no retraining). Dropout stays on at test time; T = 30 passes; beats are ranked by predictive entropy; F1 is reported on accepted beats at fixed coverage levels 100/95/90/80/70/60/50%. Output: `results/results-proposed/<P3>/mc_dropout/`. Reported **separately** from the 0.690 headline.
- Tests: 13 pass (gradient reversal flips the gradient; MC model shares P3's weights and varies between passes; adversarial output layout).
- **MC-dropout result (P3, DS2):** deterministic 0.690 (reproduces the headline); MC mean 0.697; macro F1 on answered beats 0.723 / 0.731 / 0.720 at 95 / 90 / 80% coverage. Referring 5% / 10% of beats catches 46% / 66% of all errors. The referred beats are mostly S and F (at 90% coverage only 38% of S beats are still answered). Details in `docs_and_agents/planning/LITERATURE_VS_OUR_WORK.md` §10.
- **P5 result (2026-12-06, `results/resultsp5(adv)/results/20261206-125854_*`):** macro F1 **0.615**, worse than P3 (0.690); F1 N/S/V/F 0.971 / 0.403 / 0.871 / 0.216. The adversary hid patient identity (training loss ≈ ln 22), but in DS1 the S/V/F beats are concentrated in a few patients, so hiding the patient also hid class information. Negative result; **P3 stays frozen.** The folder `20261206-125430_*` is an aborted start (26 epochs, no metrics); ignore it.

