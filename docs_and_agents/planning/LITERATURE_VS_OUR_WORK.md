# Literature vs our work: testing on new patients (inter-patient)

Written 2026-12-06. Sources: `docs_and_agents/literature/papers/literature_review.csv` (37 rows) and our own result folders in
`code/recreated_paper/results/`.

**Citation rule:** `[n]` = row *n* of `literature_review.csv`, and `p.X` = PDF page. The literature numbers below were copied
from the CSV notes. **Check each one against the PDF page before it goes into the report.** In the report, renumber the
citations to the report's own reference list.

---

## 1. The question
Does a heartbeat classifier still work on **patients it has never seen**?

| | Intra-patient (random beat split) | Inter-patient (new patients, DS1 → DS2) |
|---|---|---|
| How the split is made | All beats are shuffled; 75% train, 25% test | Train on 22 patients (DS1), test on 22 *other* patients (DS2) |
| The same patient in train and test? | **Yes** | **No** |
| What it measures | Recognising beats of people already seen | Real use: a new patient walks in |
| Ahmed 2023 [17] uses | ✅ (p.6) | ✗ |

## 2. What the literature found

### 2.1 Reviews: the drop on new patients is well known
| Paper | Finding | Pages |
|---|---|---|
| **[10] Xiao 2023**, review of 368 studies | Only 27 studies are inter-patient; 82% of them use DS1/DS2. In the 11 studies that report both protocols: F1 **95.52% (intra) vs 83.89% (inter)**, precision 92.78% vs 62.82%, sensitivity 93.51% vs 78.16%. Calls the inter-patient setting under-investigated. | p.14–16, p.18–20 |
| **[11] Silva 2025**, review of 122 studies | Only 37 (30.3%) follow the inter-patient rule. "Many high-accuracy studies use intra-patient evaluation, inflating metrics", and those are the most cited. The minority classes S, V and F stay weak inter-patient (Raj & Ray: F F1 4.08%). | p.7, p.11–12, p.21–26 |
| **[12] Kulkarni 2026**, review | 28% of studies are inter-patient; external validation in 18.5% of studies, with an F1 drop of 13.2 ± 3.4%. **Caution:** its pooled MIT-BIH accuracy is almost the same intra vs inter (98.58 vs 98.31), but heterogeneity is extreme (I² ≈ 100%). | p.17–19, p.42–50 |

### 2.2 The only paper that tested the same model both ways: Ibrahim 2026 [15]
| CNN + BiLSTM + GAN | Macro F1 | S recall | F recall |
|---|---|---|---|
| Beat-wise (random) split | 0.92 ± 0.08 | 0.74 | 0.73 |
| Patient-wise split | **0.547 ± 0.374** | 0.209 | 0.021 |

- The authors say beat-wise evaluation "substantially overestimates clinical performance due to data leakage". On new patients the model "functions mainly as a Normal-beat detector" (p.14–26).
- **Caveat:** its patient split is not standard DS1/DS2. Paced records are included, and the record list differs between p.13 and p.15.

### 2.3 Papers claiming about 97–99% on new patients, and why they are not comparable
| Paper | Claim | Problem |
|---|---|---|
| [16] Qin 2026 | 99.39% accuracy | Non-standard split, 11 test records; **only 4 F beats in test** (authors admit F is unreliable, p.14) |
| [25] Pramkeaw 2026 | CNN-LSTM 98.5% | 8 test records; text cites figures that do not exist in the paper |
| [14] Hassoon 2026 | 99.55% | 80/20 split by patient, not DS1/DS2 |
| [7] Kavitha 2026 | 99.87% on DS1/DS2 | Its own class F1 (77–88%) contradicts the accuracy; "No data was used" |
| [22] Lee 2025 | Macro F1 88.6% | Private dataset, only 3 classes (N/S/V) |

**Takeaway:** very high "inter-patient" numbers come from small or non-standard splits. On the standard DS1/DS2 split, results are much lower.

### 2.4 Papers that tried to fix the drop
| Paper | Idea | Result |
|---|---|---|
| [13] Jeong 2024 | Adversarial learning: remove patient-identity features | F1 75.0% → 85.7% on new patients (but a binary AFib task) |
| [33] Zhang 2024 | MC-dropout uncertainty; refuse to answer unsure cases | Macro F1 0.6635 → 0.8688 on the ~45% of cases it accepts |

## 3. Our work (Ahmed 2023 model, seed 42, `code/recreated_paper/results/`)
| Step | What changed | Protocol | Macro F1 | F1 N / S / V / F |
|---|---|---|---|---|
| Paper reproduction | Ahmed 2023 exactly | intra | **0.929** (paper 0.93) | 0.995 / 0.895 / 0.977 / 0.850 |
| A | Same model, new patients | inter | 0.407 | 0.878 / 0.166 / 0.574 / 0.009 |
| B | + RR timing features | inter | 0.641 | 0.963 / 0.636 / 0.824 / 0.140 |
| P1 | + patient template channel | inter | 0.556 | 0.969 / 0.322 / 0.896 / 0.038 |
| P2 | + neighbour beats | inter | 0.633 | 0.974 / 0.433 / 0.895 / 0.230 |
| **P3** | **+ augmentation (FROZEN proposed model)** | inter | **0.690** | 0.976 / 0.550 / 0.923 / 0.310 |
| P4 | + epoch chosen on 4 validation patients | inter | 0.604 | 0.971 / 0.481 / 0.925 / 0.039 |

## 4. Side-by-side comparison
| Point | Literature | Our work | Verdict |
|---|---|---|---|
| Does performance drop on new patients? | Yes: [10] F1 95.5 → 83.9; [15] 0.92 → 0.547 | Yes: **0.929 → 0.407** for the same paper model | **Agrees**: our result confirms the reviews |
| Size of the drop | [15]: −0.37 macro F1 | −0.52 macro F1 | Ours is larger: a plain CNN with no timing information |
| Minority classes on new patients | S and F weak ([11]; [15] S rec 0.21, F rec 0.02) | P3: S recall 0.50, F recall 0.32 | Same pattern; ours is higher than [15] |
| Do RR (timing) features help? | Common in inter-patient work ([10], [11]) | +0.234 (A → B), S F1 0.17 → 0.64 | **Agrees** |
| Do LSTMs help on new patients? | [15] CNN-BiLSTM still 0.547; very high LSTM claims use non-standard splits ([16], [25]) | Our earlier v1: CNN-LSTM+RR 44.8% < CNN+RR 52.7% | No evidence that an LSTM helps on new patients |
| Best macro F1 on new patients | [15] 0.547 (non-standard split); review average F1 79.48% [10] (mixed metrics and class sets) | **0.690** (standard DS1/DS2) | Above [15]; below the review average, which is not directly comparable |
| Removing patient-specific information | [13] adversarial training | Template channel + augmentation (P1–P3) | Same goal, simpler method |
| Uncertainty / rejection | [33] +0.21 macro F1 on accepted cases | Not done yet (stretch goal) | Future work |

## 5. What is new in our work
1. **One published model tested both ways on the standard DS1/DS2 split.** No paper in our folder does this for a reproduced model. [15] is the closest, but its split is non-standard.
2. **A step-by-step ladder with every step reported**, including the steps that went backwards (P1, P4).
3. **Root-cause analysis:** S is dominated by record 232 (1,375 of 1,808 test S beats). F comes from essentially one training patient (208) and one test patient (213).
4. **Next: explainability on new patients.** Does the model look at the P wave, QRS and RR, or at patient shape? [10] says interpretability is rarely addressed.

## 6. Honest limits
- 0.690 is **not state of the art** and must not be claimed as such.
- One seed (42), as decided by the user.
- Records 201/202 are the same patient (a small DS1/DS2 leak).
- F is too data-limited to fix with MIT-BIH alone.

## 7. Wording for the report and viva
> "Reviews [10][11] report that most high-accuracy ECG classifiers are evaluated with beats from the same patients in
> training and test, and that performance drops on unseen patients. We confirmed this on Ahmed et al. [17]: its macro F1
> falls from 0.93 to 0.41 under the standard DS1→DS2 protocol. RR features, a patient-template channel, neighbour beats and
> amplitude augmentation raise it to 0.69."

(Renumber the citations to the report's reference list before using this.)

---

## 8. Whole-folder comparison: all 37 papers vs our work (added 2026-12-06)
Grouping is based on the CSV columns `train_test_split`, `dataset_used` and `xai_technique`; verify against the PDFs before citing.

| Group | Papers [n] | Typical claim | How they evaluate | Versus us |
|---|---|---|---|---|
| Reviews | 8, 9, 10, 11, 12 | — | — | Support our protocol choice ([10], [11]: inter-patient drop; [9], [10]: interpretability overlooked) |
| MIT-BIH beat classifiers, random / unstated split | 1, 2, 4, 5, 17, 18, 20, 21, 23, 24, 26, 32, 34, 36, 37 | 97–99.7% accuracy, macro F1 0.86–0.94 | Same patients in train and test (or not stated) | Our own reproduction of [17] shows this setting gives 0.93 but only **0.41** on new patients. Their numbers are not comparable with our 0.69. |
| Inter-patient, MIT-BIH beats | 7, 14, 15, 16, 25 | 91.7–99.9% accuracy | Mostly non-standard patient splits; [7] internally inconsistent | Only [15] is credible and comparable: macro F1 0.547 vs our **0.690** (with a split caveat) |
| Inter-patient, other tasks | 13 (AFib binary), 22 (private, N/S/V), 28 (PTB-XL), 33 (rhythm, uncertainty) | — | Patient-separated | Ideas we can reuse: patient-invariance [13], uncertainty rejection [33] |
| Other datasets / tasks | 3, 19, 27, 29, 30 (12-lead diagnosis), 31, 35 (denoising) | — | — | Not comparable with beat classification |
| Use XAI | 1, 2, 3, 4, 5, 7, 19, 21, 28, 29 | SHAP / Grad-CAM / CAM / counterfactuals | Almost all on random splits; [28] on PTB-XL | **Gap:** XAI on a standard DS1/DS2 MIT-BIH beat model is essentially missing; this is our Objective 3 |

### What we improved
1. **Over the paper we reproduced [17]:** on new patients, macro F1 0.407 → **0.690** (+0.283); S F1 0.17 → 0.55, V 0.57 → 0.92, F 0.01 → 0.31.
2. **Evaluation honesty:** 15 of the MIT-BIH beat papers in our folder use random or unstated splits. We use the standard DS1/DS2 protocol and show how much that matters (0.93 → 0.41 for the same model).
3. **Among comparable inter-patient results:** higher than [15] (0.547 macro F1), with a simpler 1.23 M-parameter CNN (no LSTM, no GAN).
4. **Transparency:** every step is reported, including the negative ones (P1, P4), with a root cause (record 232; F concentrated in records 208/213). Most papers report only the final model.

### Where we did NOT improve
- Raw scores are below the random-split papers (97–99%). This is expected and not a like-for-like comparison.
- Below the review average F1 of 79.48% [10] (mixed tasks and metrics, so only indicative).
- S (0.55) and especially F (0.31) are still weak, as reported throughout the literature [11], [15].
- No XAI, noise or uncertainty results yet (Objectives 3–4, stretch goals).

---

## 9. Ibrahim 2026 [15] vs our model (added 2026-12-06)
*"A hybrid deep learning algorithm for ECG-based heart disease classification"*, Scientific Reports 16:29911 (2026).
It is the only paper in our folder that tests the **same model** on both mixed patients and new patients, so it is the
closest comparison to our work.

![Ibrahim [15] vs ours](figures/fig_ibrahim15_vs_ours.png)

| | Ibrahim [15] | Ours |
|---|---|---|
| Model | 1D-CNN (64 filters k=7, 128 filters k=5) + BiLSTM 64 | Ahmed 2023 1D-CNN (3×2 Conv128 k=10, Dense 512), 1.23 M params, no LSTM |
| Class-imbalance tricks | Conditional GAN for minority beats, focal loss, class weights ×2.5 for S/F | Balanced class weights only |
| Timing (RR) features | Not used (per CSV notes) | 5 RR features (B onwards) |
| Patient-specific handling | Per-record z-score | Per-record z-score + **template channel** (beat − patient median) + neighbour beats + amplitude augmentation |
| Classes | 5 (N, S, V, F, Q; paced beats as Q) | 4 AAMI (N, S, V, F); paced records removed |
| New-patient split | 34 training / 14 test records, non-standard (two different record lists, p.13 vs p.15) | Standard de Chazal DS1 (22) → DS2 (22) |
| **Mixed patients: macro F1** | 0.92 ± 0.08 | 0.929 (our reproduction of [17]) |
| Mixed patients: S / F recall | 0.74 / 0.73 | 0.88 / 0.89 |
| **New patients: macro F1** | **0.547** | **0.690** (P3) |
| New patients: S recall | 0.209 | **0.504** |
| New patients: F recall | 0.021 | **0.316** |
| New patients: V recall | 0.809 | **0.951** |
| Drop from mixed to new patients | −0.37 macro F1 | −0.52 for the plain paper model (0.929 → 0.407), recovered to −0.24 by P3 |
| Authors' conclusion | "beat-wise evaluation substantially overestimates clinical performance"; on new patients the model is "mainly a Normal-beat detector" | Same drop found; our additions halve it |

### Why we do better
1. **RR timing.** S beats are defined by coming early. [15] sees only beat shape. In our ladder, adding RR alone raised S F1 from 0.17 to 0.64 (A → B).
2. **Patient-relative input.** The template channel and augmentation attack patient-to-patient shape differences directly. [15]'s GAN only creates more beats from the *same* training patients, and its authors admit it "does not address patient-specific morphological variation".
3. **No LSTM.** More capacity memorises the training patients. Our earlier v1 run: CNN-LSTM+RR 44.8% < CNN+RR 52.7% on new patients.

### Fair wording for the report
"Under a stricter, standard DS1→DS2 protocol, our model's macro F1 on unseen patients (0.69) is higher than the
patient-wise result reported by [15] (0.547), although the class sets and record splits differ." Do **not** write "we beat [15]".

## 10. Next improvements taken from the literature (pre-declared 2026-12-06)
Only two additions, both decided **before** seeing any result and both reported whatever the outcome. P3 stays the
headline model unless one of them is clearly better.

| # | Method | Source | Why this one | Status |
|---|---|---|---|---|
| U1 | **MC-dropout uncertainty + rejection** on P3: dropout ON at test time, 30 passes, refer the most uncertain beats | [33] Zhang 2024 (macro F1 0.66 → 0.87 on accepted beats) | No retraining; fulfils the mid-sem report's MC-dropout stretch goal; reported **separately** at fixed coverage levels 100/95/90/80/70/60/50% | **Done**, results below |
| P5 | **Adversarial patient head** (gradient reversal, λ = 0.1 fixed): a head guesses the DS1 patient, and the CNN is trained to make that impossible | [13] Jeong 2024 (F1 75.0 → 85.7 on new patients) | Directly targets our failure mode: patient-specific shape | **Done**: 0.615, worse than P3 (see below) |

Rejected, with reasons: LSTM/BiLSTM (our v1 and [15]), GAN/SMOTE synthetic beats (they copy the same patients; [15] small gains),
transformers / multi-scale CNNs ([18], [36], [37]: evidence only on mixed patients), focal loss (weak evidence in [15]).

### U1 result: MC dropout on P3 (inter-patient DS2, 49,013 beats, T = 30, seed 42)
![MC dropout coverage](figures/fig_mc_dropout_coverage.png)

- Sanity check: the normal (deterministic) P3 prediction gives macro F1 **0.690**, the same as the headline.
- The average of 30 dropout passes, without rejecting anything, gives **0.697** (F1 N/S/V/F 0.977 / 0.566 / 0.923 / 0.321): a small gain.
- **The uncertainty is informative:** wrong predictions have a mean entropy of 0.423, against 0.046 for correct ones (about 9×). The most uncertain classes are S (0.390) and F (0.232).

| Coverage (beats answered) | Beats referred | Macro F1 on answered | F1 N / S / V / F | Share of S / F beats still answered | Share of all 2,193 errors that were referred |
|---|---|---|---|---|---|
| 100% | 0 | 0.697 | 0.977 / 0.566 / 0.923 / 0.321 | 100% / 100% | 0% |
| 95% | 2,451 | 0.723 | 0.987 / 0.625 / 0.957 / 0.321 | 61% / 77% | **46%** |
| 90% | 4,901 | **0.731** | 0.992 / 0.661 / 0.970 / 0.303 | 38% / 63% | **66%** |
| 80% | 9,803 | 0.720 | 0.996 / 0.716 / 0.981 / 0.185 | 17% / 34% | 84% |
| 50% | 24,507 | 0.698 | 0.999 / 0.800 / 0.992 / 0.000 | 3% / 8% | — |

**What it means:**
1. **As a safety net it works well.** Referring the 5% most uncertain beats to a cardiologist catches 46% of all the model's mistakes. Referring 10% catches 66%. The error rate on kept beats falls from 4.5% to 1.7%.
2. **As a macro-F1 booster it is modest:** at best +0.04 (0.731 at 90% coverage), much smaller than [33]'s +0.21. The reason is that the uncertain beats are mostly S and F, so rejection removes exactly the hard minority beats. At 90% coverage, only 38% of S beats are still answered by the model.
3. **Report it as "the model knows when it is unsure"**, with the coverage table, separately from the 0.690 headline. The coverage levels were fixed in advance, and no threshold was tuned on the test set.

### P5 result: adversarial patient head (inter-patient DS2, seed 42, `results/resultsp5(adv)/results/20261206-125854_*`)
| | P3 (frozen) | P5 = P3 + adversary | Change |
|---|---|---|---|
| Macro F1 | **0.690** | 0.615 | −0.075 |
| F1 N / S / V / F | 0.976 / 0.550 / 0.923 / 0.310 | 0.971 / 0.403 / 0.871 / 0.216 | all down |
| S recall / precision | 0.504 / 0.605 | 0.327 / 0.526 | S recall −0.18 |
| V recall / precision | 0.951 / 0.897 | 0.896 / 0.847 | 251 V beats called F |
| F recall / precision | 0.316 / 0.31 | 0.279 / 0.176 | |
| Normal beats wrongly flagged | 988 | 1,113 | |
| Record 232 S recall | 0.53 | 0.27 | |
| Macro F1 without record 232 | 0.632 | 0.610 | still worse |

- **The adversary did its job on the training data.** The total training loss stays around 2.9–3.0, close to ln 22 = 3.09, which is the loss of a random guess among 22 patients. So the shared features no longer reveal the patient.
- **But that removed useful information too.** In DS1, the S, V and F beats are concentrated in a few patients (F essentially in 208). A feature that recognises "S" or "F" therefore also partly recognises "which patient". The adversary penalises exactly those features. This is a known weakness of domain-adversarial training when the class labels are correlated with the domain. [13] avoided it by using a binary AFib task.
- **Conclusion:** a negative result, reported honestly. **P3 stays the frozen proposed model.**

