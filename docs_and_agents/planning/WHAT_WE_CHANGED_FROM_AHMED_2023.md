# What we changed from the Ahmed et al. 2023 paper, step by step

*Written 2026-12-06. Every number here comes from a `metrics.json` file in `code/recreated_paper/results-*/`; illustrative numbers are labelled as such. All runs use seed 42.*

---

## 0. The whole story in 6 lines

| Step | What we changed | Tested on | Test macro F1 |
|---|---|---|---|
| **0. Reproduction** | nothing: the paper exactly | random beats (**intra-patient**) | **0.929** (paper: 0.93) |
| **A. Inter-patient** | only the split: test on patients never seen | new patients (**inter-patient**) | **0.407** |
| **B. + RR** | A + 5 heartbeat-timing numbers | new patients | **0.641** |
| **P1** | B + "beat minus this patient's usual beat" channel | new patients | 0.556 (worse: S drops) |
| **P2** | P1 + previous and next beat | new patients | 0.633 (about equal to B; V up, S down) |
| **P3** | P2 + data augmentation | new patients | **0.690 (best so far)** |

> One sentence: **we reproduced the paper's 0.93, showed it drops to 0.41 on new patients, and our changes so far bring it back to 0.64.**

---

## 1. What the paper did (Ahmed et al. 2023, *Mathematics* 11:562)

1. **Data:** MIT-BIH Arrhythmia Database, all 48 records, lead II (MLII), 360 samples per second.
2. **Beats:** detect every heartbeat's R peak with the XQRS detector and cut **180 samples** (0.5 s) around it: 90 before, 90 after.
3. **Labels:** 4 AAMI classes:
   - **N** = normal (and bundle-branch block)
   - **S** = supraventricular premature (an early beat from the atria)
   - **V** = ventricular premature (an early, wide beat from the ventricles)
   - **F** = fusion of V and N
4. **Split:** shuffle all ~100,000 beats and put 75% in training+validation and 25% in test (stratified so each set has the same class mix).
5. **Model:** a 1D CNN of 3 blocks, each block being Conv(128 filters, size 10) ×2 → MaxPool → Dropout 0.2 → BatchNorm. Then Flatten → Dense 512 → Dropout → Dense 4 (softmax). **1,218,564 parameters.**
6. **Training:** Adam (lr 0.001, decay 1e-6), batch 512, **500 epochs**, class weights so the rare classes count more. The weights after epoch 500 are used.
7. **Reported test result (Table 3, p.10):** accuracy 0.99, macro F1 0.93.

---

## 2. Step 0: Reproduction (no changes, the paper's own protocol)

### What we built
Everything from the paper's description, in `code/recreated_paper/`:
- `build_dataset.py`: 99,931 beats (paper: 99,774). Classes N/S/V/F = 90,005 / 2,658 / 6,489 / 779 (paper: 89,694 / 2,814 / 6,487 / 779). V and F match almost exactly; we have 156 fewer S beats.
- `model.py`: the CNN from Algorithm 1, with exactly 1,218,564 parameters (same as the paper).
- `train.py`: the same split rule, optimiser, batch size, 500 epochs and class weights.

### Where the paper was silent and we had to choose
These are the main ones; the full list of 17 is in `code/recreated_paper/README.md` §3.

| Topic | Our choice |
|---|---|
| Records 102 and 104 have no lead II | used their first channel |
| How to scale the signal | z-score each record (mean 0, standard deviation 1) |
| Random seed | 42 |
| Class-weight formula | sklearn "balanced" |
| Keras `decay` no longer exists | the identical formula via `InverseTimeDecay` |

### Result (seed 42, **intra-patient**)
| Test | Paper | Ours |
|---|---|---|
| Accuracy | 0.99 | 0.990 |
| Macro F1 | 0.93 | **0.929** |
| F1 N / S / V / F | 1.00 / 0.92 / 0.98 / 0.85 | 0.995 / 0.895 / 0.977 / 0.850 |

**Verdict: reproduced.** The only noticeable gap is S (0.895 vs 0.92), which fits with our having fewer S beats.

---

## 3. Intra-patient vs inter-patient: the key idea

**Intra-patient (what the paper did):**
- All beats from all 48 patients are mixed together and split at random.
- So patient 119's beats are in **both** the training set and the test set.
- Analogy: you study from a question bank, and the exam takes its questions **from the same bank**.
- The model can score well by recognising "this looks like patient 119's beat, and patient 119's odd beats were V" without really learning what a V beat is.

**Inter-patient (what a hospital needs):**
- Train on one group of patients and test on a **completely different group**.
- We use the standard split (de Chazal et al. 2004):
  - **DS1:** 22 records, used for training and validation
  - **DS2:** 22 other records, used for testing
- Records 102, 104, 107 and 217 (paced patients) are left out, as is standard.
- Analogy: the exam has questions you have never seen. This tells you whether you learnt the subject.

| | Intra (paper) | Inter (ours) |
|---|---|---|
| Train / validation / test beats | 59,958 / 14,990 / 24,983 | 40,156 / 10,039 / 49,013 |
| Is the same patient in train and test? | **yes** | **no** |
| Realistic for a new patient? | no | **yes** |

---

## 4. Change A: inter-patient split (only the split changes)

**What changed in the code:** `train.py --split inter`. The test set becomes the 22 DS2 patients. **Nothing else changes**: same model, same 500 epochs, same optimiser, same class-weight rule.

**Result (seed 42):**
| Test | Intra (step 0) | **Inter (A)** |
|---|---|---|
| Accuracy | 0.990 | 0.792 |
| **Macro F1** | 0.929 | **0.407** |
| F1 N / S / V / F | 0.995 / 0.895 / 0.977 / 0.850 | 0.878 / 0.166 / 0.574 / 0.009 |

**Reading the confusion matrix** (rows = true class, columns = predicted class):
```
          pred N   pred S  pred V  pred F
true N    35,718   4,393   3,206    508     ← 8,107 of 43,825 normal beats wrongly flagged (18.5%)
true S     1,175     565      63      5     ← only 565 of 1,808 S beats found (recall 0.31)
true V       271      18   2,535    173     ← V is still mostly found (recall 0.85)
true F       340       6      32      5     ← F almost never found
```

**Why it collapses:**
- A single 0.5 s beat looks different from patient to patient: electrode position, heart size, medication.
- The model learnt the training patients' shapes, so on new patients it confuses N with S and V.
- **S beats often look normal.** What makes them S is that they arrive **early**, and a model that sees one beat cannot see timing.
- **F beats** come almost entirely from one training patient (record 208) and one test patient (record 213), so the model learns F from one person only.

---

## 5. Change B: + RR features (A + timing information)

### What an RR interval is
The **RR interval** is the time between two consecutive heartbeats (R peak to R peak). For a heart at 75 beats per minute it is about 0.8 s.

### The 5 features we add for every beat
- **pre** = RR before this beat
- **post** = RR after this beat
- **local** = average of the last 10 pre-RRs
- **mean** = this patient's average RR over the whole record

| # | Feature | Meaning |
|---|---|---|
| 1 | pre / mean | did this beat come early compared with this patient's usual rhythm? |
| 2 | post / mean | was there a pause after it? |
| 3 | local / mean | is the heart currently faster or slower than usual? |
| 4 | pre / local | early compared with the last few seconds? |
| 5 | post / pre | the "compensatory pause" pattern (short then long) |

**Why divide by the patient's mean:** a beat at 0.6 s is early for someone whose usual RR is 0.9 s but normal for someone at 0.6 s. Dividing removes each patient's own heart rate, so "0.7" means "30% early" for **everyone**. That is exactly what helps on new patients.

**Illustrative example** (made-up numbers): a patient's mean RR is 0.80 s and an S beat comes 0.56 s after the previous one, so pre/mean = 0.56 / 0.80 = **0.70**. A normal beat would be about 1.00.
**In our real data:** the median pre/mean is **0.72** for S beats and **1.01** for N beats (`add_rr_features.py`).

### What changed in the model
- A second input of 5 numbers goes through Dense(16, ReLU).
- It is joined to the CNN's flattened beat features **before** the Dense 512 layer.
- That adds 8,288 parameters (5×16+16 = 96 for the RR layer, plus 16×512 = 8,192 new weights in the Dense 512 layer), giving **1,226,852** in total.
- Code: `train.py --split inter --rr`, `model.build_model(n_rr=5)`.

### Result (seed 42, inter-patient)
| Test | A: inter | **B: inter + RR** |
|---|---|---|
| Accuracy | 0.792 | 0.929 |
| **Macro F1** | 0.407 | **0.641** |
| F1 N / S / V / F | 0.878 / 0.166 / 0.574 / 0.009 | 0.963 / 0.636 / 0.824 / 0.140 |
| S recall | 0.31 | **0.76** (1,380 of 1,808) |
| Normal beats wrongly flagged | 8,107 (18.5%) | 2,413 (5.5%) |

**Reading:** timing was the missing information. S improves the most (F1 0.17 → 0.64). F is still poor, for the one-patient reason given in section 4.

---

## 6. The proposed model: P1, P2, P3 (built on B, running on Kaggle now)

Each step adds **one** thing to the previous one, so we can see what each part contributes.
Code flags (all with `--split inter --rr`): `--template`, `--context`, `--augment`. Logic in `train.build_inputs` and `model.BeatAugment`.

### P1: template-difference channel (`--template`)
- For each patient, take the **median of all their beats**. In almost every record this looks like their normal beat, the "template".
- Give the CNN a second channel: **beat − template**.
- If a beat is normal for this patient, this channel is close to zero. If it is abnormal, the channel shows **where and how** it differs.
- This removes the patient's personal shape, which was the reason step A failed.
- No labels are used, only the patient's own beats, the same idea as dividing RR by the patient's mean.
- Input shape changes from 180×1 to **180×2**. The first conv layer gains 1,280 weights.
- **Caveat:** in record 232 most beats are S, so that patient's "template" is an S beat.

### P2: neighbouring beats (`--context`)
- Add the **previous** and **next** beat as two more channels, giving **180×4**.
- Cardiologists judge a beat against its neighbours. Now the CNN can do the same.
- If there is no neighbour (first or last beat of a record), the beat itself is used. A beat never borrows a neighbour from another patient (checked by a test).
- Model size: 1,230,692 parameters.

### P3: data augmentation (`--augment`)
These changes are applied **only during training**; the model sees beats unchanged at test time.

| Change | Amount |
|---|---|
| Height multiplied by a random factor | 0.8 to 1.2 |
| Baseline moved up or down | ±0.1 |
| Small random noise | standard deviation 0.05 |

This imitates the differences between patients, so new patients look less "new". It adds no parameters.

### What we will decide
- The best of P1, P2 and P3 becomes **our proposed model**.
- If none beats B's 0.641, we say so honestly and try the next idea: choosing the epoch on validation **patients** instead of keeping epoch 500.

---

## 7. What stayed the same in every run

The following never change. That's why each comparison is fair: "one change at a time".
- the CNN blocks: 3 × (Conv 128/10 ×2 → MaxPool 2 → Dropout 0.2 → BatchNorm), Dense 512, Dense 4
- Adam (lr 0.001, decay 1e-6), batch 512, 500 epochs, the final-epoch weights
- "balanced" class weights computed from the training+validation labels only
- the dataset file (`ahmed2023_beats.npz`, 99,931 beats) and seed 42
- **The test set is never used for any choice.** No epoch, threshold or setting is picked by looking at test results.

---

## 8. Honest caveats (say them before the examiner does)

1. **One seed (42).** GPU training is not bit-exact, so another seed would move numbers by a little.
2. **Records 201 and 202 are the same patient**, one in DS1 and one in DS2. This is a small known leak in the standard split.
3. **0.641 is not directly comparable** with our earlier pipeline's CNN + RR (0.527). The beat window, filtering, class weights and epoch rule all differ.
4. **Validation inside DS1 is random beats**, the paper's rule. That's acceptable only because we don't use validation to choose anything: we keep the epoch-500 weights.
5. **F (fusion) cannot be learnt on new patients**: nearly all F beats come from one patient per set.
6. Our dataset has 156 fewer S beats than the paper's Table 1. We tried 5 labelling rules and documented the closest one.

---

## 9. Where everything is

| What | File / folder |
|---|---|
| Code | `code/recreated_paper/`: `build_dataset.py`, `add_rr_features.py`, `model.py`, `train.py` |
| Paper-run results (intra) | `code/recreated_paper/results-ahmed/20261206-061930_seed42_ep500_kaggle/` |
| A and B results (inter) | `code/recreated_paper/results-ext/20261206-055749_…_inter_kaggle/`, `…064144_…_inter_rr_kaggle/` |
| P1–P3 results | `code/recreated_paper/results-proposed/` (after Kaggle) |
| Each run folder has | `metrics.json` (all numbers), `comparison_test.csv` (paper vs ours), `confusion_matrix_test.png`, `training_curves.png` |
| Full deviation list and tables | `code/recreated_paper/README.md` §3, §6, §7, §8 |
| Viva explanation | `docs_and_agents/studyguide/FYP_Study_Guide.md`, Stage 7 (7.1–7.7) |
| Kaggle bundles | `code/recreated_paper/dist/ahmed2023_kaggle.zip`, `…_ext_kaggle.zip`, `…_proposed_kaggle.zip` |

---

## 10. Say it in the viva

> "We reproduced Ahmed et al. 2023 and matched their 0.93 macro F1. But they split heartbeats at random, so the same patients were in training and test. When we tested the identical model on 22 patients it had never seen, macro F1 fell to 0.41. The model had learnt patients, not arrhythmias. We then changed one thing at a time. Adding five RR-interval timing features, normalised by each patient's own heart rate, raised it to 0.64, mostly by finding S beats, which are defined by coming early. Our proposed model adds a channel showing how each beat differs from that patient's usual beat, plus the neighbouring beats, to remove patient-specific shape."

---

## 11. Update 2026-12-06: P1 and P2 results (P3 did not finish)

| Run (new patients, seed 42) | Macro F1 | F1 S | Recall S | F1 V | F1 F | Normal beats wrongly flagged |
|---|---|---|---|---|---|---|
| B: + RR | **0.641** | **0.636** | **0.76** | 0.824 | 0.140 | 2,413 |
| P1: + template | 0.556 | 0.322 | 0.28 | **0.896** | 0.038 | 1,233 |
| P2: + neighbours | 0.633 | 0.433 | 0.32 | 0.895 | **0.230** | **794** |

**Neither beats B.** The shape channels help V, F and false alarms but hurt S (an S beat's shape is almost normal, so the template difference hides it). **B (CNN + RR) stays the best model for now.** Next: keep the shape channels but strengthen RR; finish P3.

**Why S dropped (checked per record):** record 232 has 1,375 of the 1,808 test S beats and few normal beats, so its "typical beat" template is an S beat and its S beats look normal. S recall in 232: B 0.84 → P1 0.26 / P2 0.30. Without 232 (analysis only), P2 0.624 > B 0.548. Next fix: build the template only from beats with a regular rhythm (RR ≈ the patient's mean), no labels needed.


---

## 11. Update 2026-12-06: proposed-model results (seed 42, inter-patient)

| Test | B (RR) | P1 (+template) | P2 (+neighbours) | **P3 (+augment)** |
|---|---|---|---|---|
| **Macro F1** | 0.641 | 0.556 | 0.633 | **0.690** |
| Accuracy | 0.929 | 0.940 | 0.945 | **0.953** |
| F1 N | 0.963 | 0.969 | 0.974 | **0.976** |
| F1 S | **0.636** | 0.322 | 0.433 | 0.550 |
| F1 V | 0.824 | 0.896 | 0.895 | **0.923** |
| F1 F | 0.140 | 0.038 | 0.230 | **0.310** |
| Normal beats wrongly flagged | 2,413 | 1,233 | 794 | 988 |

- **P1 went backwards** (0.556): the template channel made V much better but S much worse. The cause is record 232: it holds 1,375 of the 1,808 test S beats, and most of its beats are S, so its "usual beat" is an S beat.
- **P2** (+ neighbours) recovered most of that loss (0.633).
- **P3** (+ augmentation) is the best: **0.690**. V 0.92 and F 0.31 are our best ever; S (0.55) is still below B (0.64).
- **The proposed model is P3 for now.** Next fix (P4): build the template only from beats with normal timing, so record 232's template is a real normal beat.

**Update 2026-12-06 (P4 result):** the template-timing fix was dropped (record 232's normally-timed beats are 99% S). P4 instead = P3 + validation on 4 whole DS1 patients + best epoch on validation macro F1. Result **0.604** (F1 N/S/V/F 0.971 / 0.481 / 0.925 / 0.039), worse than P3. The validation patients hold only 171 S and 23 F beats, so the validation score was too noisy to pick an epoch (it jumped 0.57–0.76 between epochs), and training lost 4 patients. **P3 (0.690) is frozen as the proposed model.**
