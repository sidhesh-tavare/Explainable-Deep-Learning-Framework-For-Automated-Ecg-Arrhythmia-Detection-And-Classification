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
