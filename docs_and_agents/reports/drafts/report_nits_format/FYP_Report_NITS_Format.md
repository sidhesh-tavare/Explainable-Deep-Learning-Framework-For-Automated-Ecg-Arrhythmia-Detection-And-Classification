<div align="center">

# EXPLAINABLE DEEP LEARNING FRAMEWORK FOR AUTOMATED ECG ARRHYTHMIA DETECTION AND CLASSIFICATION
<sub>(Font 22, bold, centred)</sub>

**A Project Report** <sub>(14, bold)</sub>

***Submitted by:*** <sub>(14, bold italic)</sub>

**SIDHESH MAHESH TAVARE (2314037)**
**NIKHIL KUMAR SINGH (2314055)** <sub>(16, bold)</sub>

**Supervisor: Dr. Arnab Nandi** <sub>(16, bold)</sub>

[LOGO of NIT Silchar]

**DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING**
**NATIONAL INSTITUTE OF TECHNOLOGY SILCHAR**
**SILCHAR, ASSAM (INDIA) – 788010**

**DECEMBER 2026** <sub>(10, bold)</sub>

</div>

*(Annexure 1. The title page repeats the cover page.)*

---

## DECLARATION
*(Annexure 2)*

We hereby declare that the project entitled **"Explainable Deep Learning Framework for Automated ECG Arrhythmia
Detection and Classification"** is our original work and the project has not formed the basis for the award of any
other degree, diploma, fellowship or any other similar titles.

| | |
|---|---|
| Signature of the Student: ____________________ | Signature of the Student: ____________________ |
| Sidhesh Mahesh Tavare (2314037) | Nikhil Kumar Singh (2314055) |
| Place: Silchar | Place: Silchar |
| Date: ____________ | Date: ____________ |

---

## CERTIFICATE
*(Annexure 3)*

This is to certify that the project titled **"Explainable Deep Learning Framework for Automated ECG Arrhythmia
Detection and Classification"** is the bona fide work carried out by **Sidhesh Mahesh Tavare (2314037)** and
**Nikhil Kumar Singh (2314055)**, students of B Tech (ECE) of National Institute of Technology Silchar (An Institute of
National Importance under MHRD, Govt. of India), Silchar, Assam, India during the academic year 2026-27.

| | |
|---|---|
| Name and Signature of the Supervisor | Name and Signature of the Co-Supervisor |
| Dr. Arnab Nandi | ____________________ |
| Place: | Place: |
| Date: | Date: |

---

## ABSTRACT

Automatic classification of heartbeats from the electrocardiogram (ECG) is usually reported with very high accuracy,
but most published models are tested on beats from the same patients they were trained on. This project asks how
such a model behaves on patients it has never seen, and how it can be made more patient-independent and, later,
explainable.

**Purpose.** (i) Reproduce a published deep-learning arrhythmia classifier and match its reported results;
(ii) test it under the standard inter-patient protocol; (iii) improve it for unseen patients one change at a time;
(iv) in the next phase, explain and stress-test the final model.

**Methodology.** The 1D convolutional neural network of Ahmed et al. (2023) [1] was re-implemented from its
published description on the MIT-BIH Arrhythmia Database [2], lead II, with 180-sample beats and four AAMI
classes (N, S, V, F) [3]. Every point where the paper is silent was recorded as a documented choice. The model was
then evaluated with the de Chazal DS1→DS2 patient split [4] and extended step by step: RR-interval timing
features, a patient-template difference channel, neighbouring-beat channels and amplitude augmentation. All runs use
seed 42, 500 epochs and the final weights; the test patients are never used for any choice.

**Major findings.** The reproduction reaches accuracy 0.990 and macro F1 0.929 against the paper's 0.99 and 0.93
(intra-patient). The same model scores only **0.407** macro F1 on unseen patients. RR features raise it to 0.641, and
the proposed model (RR + template + neighbour beats + augmentation, 1.23 M parameters) reaches **0.690**, with V F1
0.923 and normal beats wrongly flagged reduced from 8,107 to 988. Two steps made results worse (template alone 0.556;
epoch selection on four validation patients 0.604); their causes were traced to one S-dominated test patient
(record 232) and a noisy validation set, and both are reported. The next phase adds Grad-CAM/SHAP explanations,
noise robustness, uncertainty estimation and a demonstration dashboard.

---

## ACKNOWLEDGEMENT

We sincerely thank our supervisor, **Dr. Arnab Nandi**, Department of Electronics and Communication Engineering, NIT
Silchar, for his guidance, and in particular for the advice to reproduce a published paper before building our own
model, which shaped this work. We thank the Head of the Department and the faculty members of the department for
their support and for the evaluation feedback received at the mid-semester review. We acknowledge PhysioNet for
open access to the MIT-BIH Arrhythmia Database and Kaggle for the free GPU time used to train every model in this
report. Finally, we thank our families and friends for their constant encouragement.

Sidhesh Mahesh Tavare (2314037)  
Nikhil Kumar Singh (2314055)

---

## TABLE OF CONTENTS
*(Annexure 4. Page numbers are added when the document is laid out in Word.)*

| | | Page |
|---|---|---|
| | Title Page | i |
| | Declaration of the Student | ii |
| | Certificate of the Guide | iii |
| | Abstract | iv |
| | Acknowledgement | v |
| | List of Figures | vi |
| | List of Tables | vii |
| | Timeline / Gantt Chart | viii |
| **1** | **INTRODUCTION** | |
| 1.1 | Problem Definition | |
| 1.2 | Project Overview / Specifications | |
| 1.3 | Hardware Specification | |
| 1.4 | Software Specification | |
| **2** | **LITERATURE SURVEY** | |
| 2.1 | Existing System | |
| 2.2 | Proposed System | |
| 2.3 | Feasibility Study | |
| **3** | **SYSTEM ANALYSIS & DESIGN** | |
| 3.1 | Requirement Specification | |
| 3.2 | Flowcharts | |
| 3.3 | Design and Test Steps / Criteria | |
| 3.4 | Algorithms and Pseudo Code | |
| 3.5 | Testing Process | |
| **4** | **RESULTS / OUTPUTS** | |
| **5** | **CONCLUSIONS / RECOMMENDATIONS** | |
| **6** | **REFERENCES** | |
| **7** | **APPENDICES** | |

## LIST OF FIGURES

| No. | Title |
|---|---|
| 1.1 | ECG beats of the four AAMI classes |
| 2.1 | Patient-wise result of Ibrahim vs our proposed model |
| 3.1 | Overall workflow of the reproduction and extensions |
| 3.2 | Flowchart of the processing pipeline |
| 3.3 | Intra-patient vs inter-patient data splitting |
| 3.4 | Class counts: paper vs our dataset |
| 3.5 | Architecture of the reproduced 1D-CNN with the RR branch |
| 3.6 | Pre-RR / mean-RR feature by class |
| 3.7 | The template-difference channel |
| 4.1 | Paper vs reproduction, per-class precision, recall and F1 |
| 4.2 | Reproduction: confusion matrix and training curves |
| 4.3 | Confusion matrices of A and B on unseen patients |
| 4.4 | Test macro F1 of every run (the experiment ladder) |
| 4.5 | Confusion matrices of P1, P2, P3 and P4 |
| 4.6 | Training curves of the proposed model (P3) and of P4 |

## LIST OF TABLES

| No. | Title |
|---|---|
| 1.1 | Objectives and status |
| 1.2 | Hardware specification |
| 1.3 | Software specification |
| 2.1 | Comparison of key surveyed studies |
| 2.2 | Literature on unseen patients vs our work |
| 2.3 | Ibrahim (patient-wise) vs our proposed model |
| 3.1 | Functional and non-functional requirements |
| 3.2 | Mapping of MIT-BIH symbols to AAMI classes |
| 3.3 | Beats in each partition |
| 3.4 | Training settings |
| 3.5 | The five RR features |
| 3.6 | Parameter count of each model |
| 3.7 | Unit tests |
| 4.1 | Reproduction vs Table 3 of the paper |
| 4.2 | All runs: test results |
| 4.3 | Per-class precision / recall / F1 of every inter-patient run |
| 4.4 | Record-level analysis (records 232 and 222) |
| 4.5 | Earlier experiments with our own pipeline |
| 5.1 | Work plan for the next phase |

## TIMELINE / GANTT CHART

| Task | Aug | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May |
|---|---|---|---|---|---|---|---|---|---|---|
| Literature survey (37 papers) | ■ | ■ | ■ | | | | | | | |
| V1/V2 baseline notebooks (pre-segmented data) | | ■ | ■ | | | | | | | |
| Mid-semester report and presentation (6 Oct) | | | ■ | | | | | | | |
| Raw MIT-BIH pipeline and first model comparison | | | | ■ | | | | | | |
| Reproduction of Ahmed et al. [1] | | | | | ■ | | | | | |
| Inter-patient tests, RR, proposed model P1–P4 | | | | | ■ | | | | | |
| Progress evaluation (10 Dec) | | | | | ■ | | | | | |
| Uncertainty (MC dropout), adversarial patient head | | | | | ■ | ■ | | | | |
| Explainability: Grad-CAM, SHAP, region share, deletion test | | | | | | ■ | | | | |
| Noise robustness (NSTDB) | | | | | | | ■ | | | |
| External test (INCART) | | | | | | | | ■ | | |
| Streamlit demonstration | | | | | | | | | ■ | |
| Final report and viva | | | | | | | | | | ■ |

Shaded cells = done or scheduled. Months Aug–Dec 2026 and Jan–May 2027; tasks up to December are complete.

---

# CHAPTER 1: INTRODUCTION

## 1.1 Problem Definition

The ECG records the electrical activity of the heart. Each beat produces a P wave (atrial contraction), a QRS complex
(ventricular contraction) and a T wave (ventricular recovery); the time between two consecutive R peaks is the RR
interval, about 0.8 s at 75 beats per minute. An arrhythmia is a disturbance of the normal rhythm, and many
arrhythmias appear as single abnormal beats. The AAMI EC57 standard [3] groups beat annotations into classes, of
which four are used here:

- **N (normal):** normal beats and bundle-branch-block beats.
- **S (supraventricular ectopic):** an early beat starting in the atria. Its shape is often almost normal; what
  identifies it is that it arrives **too early**.
- **V (ventricular ectopic):** an early beat starting in the ventricles, with a wide abnormal QRS.
- **F (fusion):** a mix of a normal and a ventricular activation, so its shape lies between N and V.

![Figure 1.1: Twenty random beats of each class (blue) and the class median (black)](figures/fig_example_beats.png)

*Figure 1.1: ECG beats of the four AAMI classes. N and S look alike, which is why S is hard to recognise from shape alone.*

Reading long recordings by eye is slow, so automatic beat classification is widely studied; CNNs are used in 58.7%
of 368 studies reviewed by Xiao et al. [5] and in 62% of 119 studies reviewed by Kulkarni et al. [6].
Three problems remain:

1. **Optimistic evaluation.** Most studies split beats at random, so every patient appears in both training and test
   (*intra-patient* evaluation). In studies that report both protocols, F1 fell from 95.52% to 83.89% when the test
   patients were new (*inter-patient*) [5], and only 30.3% of 122 reviewed articles used the inter-patient
   protocol [7].
2. **Few reproductions.** Published numbers are rarely re-checked by others.
3. **Black-box decisions.** Fewer than 10% of studies validated their explanation maps against meaningful ECG
   structures [6].

**Problem statement.** *Reproduce a published deep-learning beat classifier, measure how much of its performance
survives on patients it has never seen, improve its patient-independence one documented change at a time, and then
explain and stress-test the final model.*

## 1.2 Project Overview / Specifications

On the supervisor's advice, the project is built in four layers, each resting on the previous one:

1. **Reproduce** a published model exactly as described and match its results.
2. **Stress-test** it by changing only the evaluation protocol to unseen patients.
3. **Improve** it one change at a time, always on unseen patients.
4. **Explain and harden** it: Grad-CAM and SHAP explanations, noise robustness, uncertainty and a demonstration.

Ahmed et al. (2023) [1] was chosen as the base paper after all surveyed papers were assessed for
reproducibility (Section 2.1.6).

### 1.2.1 Objectives

The mid-semester report promised three objectives; they are carried out through five work packages:

*Table 1.1: Objectives and status (December 2026)*

| # | Work package | Mid-sem objective | Status |
|---|---|---|---|
| 1 | Reproduce a published classifier [1] on raw MIT-BIH and match its results | 1 | **Done** |
| 2 | Inter-patient evaluation and an improved patient-independent model | 1 | **Done** (proposed model frozen) |
| 3 | Explanations: Grad-CAM, SHAP, region share (P/QRS/T), deletion test | 2 | Next phase |
| 4 | Robustness under NSTDB noise; uncertainty (MC dropout); external test (INCART) | 1, 3 | Uncertainty code built; rest next phase |
| 5 | Interactive demonstration (Streamlit) | – | Next phase |

### 1.2.2 Specifications of the system

| Item | Specification |
|---|---|
| Input | One ECG lead (MLII), 360 Hz; a 180-sample (0.5 s) window centred on each detected R peak, plus five RR-interval features |
| Output | One of four AAMI classes N, S, V, F per beat, with class probabilities |
| Data | MIT-BIH Arrhythmia Database: 48 half-hour records, 47 patients [2], via PhysioNet [8] |
| Main protocol | Inter-patient: train on the 22 DS1 records, test on the 22 DS2 records [4] |
| Headline metric | Macro F1 (unweighted mean of the four class F1-scores), always with per-class precision/recall/F1 |
| Model size | 1.23 million parameters (proposed model) |
| Training cost | About 45 minutes per model on one free cloud GPU |

## 1.3 Hardware Specification

*Table 1.2: Hardware specification*

| Purpose | Hardware |
|---|---|
| Model training | Kaggle cloud notebook with an NVIDIA Tesla T4 GPU (5.2–7.8 s per epoch) |
| Development, data preparation, unit tests, short smoke runs | Laptop CPU (Windows 11) |

## 1.4 Software Specification

*Table 1.3: Software specification*

| Purpose | Software |
|---|---|
| Language and deep learning | Python 3; TensorFlow 2 with Keras 3 |
| ECG access and R-peak detection | WFDB package (XQRS detector) |
| Numerical work, metrics, plots | NumPy, scikit-learn, Matplotlib |

---

# CHAPTER 2: LITERATURE SURVEY

A survey of 37 papers (5 reviews and 32 original studies) on deep learning and explainable AI for ECG arrhythmia
classification was carried out for the mid-semester report and extended for this report.

## 2.1 Existing System

### 2.1.1 Datasets and evaluation

The MIT-BIH Arrhythmia Database [2] dominates the field and is used in 61% [5] and 78.7% [7] of
reviewed studies; PTB-XL is the main 12-lead benchmark [9], [10]. Only 4.1% of 122 reviewed articles met
all of the AAMI, inter-patient, MIT-BIH and embedded-feasibility criteria [7], and external validation was
performed in only 18.5% of studies [6].

### 2.1.2 Deep learning architectures

CNNs remain the dominant architecture [11], [12], [5], [6]. Hybrid designs add a recurrent or
attention module: CNN-LSTM [13], [14], [15], CNN-BiLSTM [16], [17], multi-scale
CNN-BiLSTM [18], dual-branch fusion [19], and transformers [20], [21], [22], [23], [24].
Meta-regression attributes a gain of only 0.845% to attention or transformer models over 1D-CNNs [6], and a
0.16 MB CNN-LSTM ran in about 5 ms per rhythm on a Raspberry Pi [13]. This supports starting from a plain 1D-CNN.

### 2.1.3 Intra-patient vs inter-patient evaluation

The protocol changes reported results more than the architecture does. F1 fell from 95.52% (intra-patient) to 83.89%
(inter-patient) in studies that report both [5]. Ibrahim [16] is the only paper in our survey that tests the
same model both ways: macro F1 0.92 on a beat-wise split but **0.547** on a patient-wise split, with S recall 0.209
and F recall 0.021; the author concludes that beat-wise evaluation "substantially overestimates clinical
performance". Papers that claim 97–99% on new patients use small or non-standard test splits [17], [14],
[19], or report class F1 values that contradict the accuracy [25]. The DS1/DS2 split of de Chazal et al.
[4] is the standard inter-patient benchmark.

### 2.1.4 RR-interval features and patient-invariance

De Chazal et al. [4] combined beat morphology with heartbeat-interval (RR) features in a linear classifier
under the inter-patient protocol, showing that timing is central to separating premature beats; later deep models
re-introduce RR intervals next to learned features [13]. Jeong et al. [26] removed patient identity from
the features with adversarial learning (F1 75.0% → 85.7% on new patients, binary task), and Zhang et al. [27]
rejected high-uncertainty predictions, raising macro F1 from 0.6635 to 0.8688 on the accepted cases.

### 2.1.5 Explainable AI and robustness

SHAP [28] is the most used explanation method in the surveyed papers [13], [29], [30],
[31], [25], [32], [24], followed by Grad-CAM [33], [34] and class activation maps
[23]. Beck and John found explanations for premature beats inconsistent within a class [29]. Noise testing is
uneven: additive white Gaussian noise only, with F1 falling to 32.46% at 5 dB [19], against NSTDB
baseline-wander, muscle and electrode-motion noise in [35].

### 2.1.6 Selection of the base paper

Ahmed et al. (2023) [1] was selected because it (i) uses raw MIT-BIH, lead II and the same four AAMI classes;
(ii) gives its network as pseudocode with every layer size and optimiser setting; (iii) reports class counts and
per-class precision, recall, F1 and AUC that can be checked number by number; and (iv) uses Keras and trains in about
an hour on a free GPU. Its limitation, which is the starting point of our extension, is that it evaluates on a random
75/25 split of beats, so its 0.93 macro F1 is an intra-patient result.

*Table 2.1: Comparison of key surveyed studies*

| Ref. | Dataset(s) | Model | XAI | Split | Key result |
|---|---|---|---|---|---|
| [13] | MIT-BIH + LTAF | Lightweight CNN-LSTM | SHAP | Not stated (85/15) | Acc 98.24% |
| [29] | MIT-BIH + 12-lead | 1D CNN | 4 SHAP variants | Not stated (80/20) | 98.30% |
| [19] | MIT-BIH; INCART, SVDB, PTB | CNN-BiLSTM + CapsNet | Branch weights | Patient-wise 80/20 | Acc 99.55%; F1 32.46% at 5 dB |
| [16] | MIT-BIH | CNN-BiLSTM + cGAN | – | Both | Macro F1 0.92 beat-wise vs 0.547 patient-wise |
| [26] | MIT-BIH | Adversarial CNN | – | DS1/DS2 | F1 75.0 → 85.7% (AFib, binary) |
| [27] | Rhythm data | CNN + MC dropout | – | Patient-wise | Macro F1 0.66 → 0.87 on accepted cases |
| [1] | MIT-BIH, lead II, 4 classes | 1D-CNN, 3 blocks | None | Random 75/25 (intra) | Acc 0.99, macro F1 0.93 |

### 2.1.7 Research gaps

1. **Published results are rarely re-tested on unseen patients.** Strong intra-patient models such as [1] are not
   re-evaluated by others under the inter-patient protocol.
2. **Explanations are seldom combined with patient-independent evaluation**, and are rarely validated [6],
   [29]. Almost every XAI paper in our survey uses a random split.
3. **Robustness of explanations under realistic noise is not tested** [19], [35].
4. **Minority classes (S, F) remain weak on new patients** [7], [16].

## 2.2 Proposed System

The proposed system keeps the base paper's network and adds only inputs that describe a beat **relative to its own
patient**, so that what the network learns transfers to new people:

1. **RR features** (timing relative to the patient's own mean heart rate), targeting S beats.
2. **Template-difference channel:** the beat minus the median beat of the same record ("how does this beat differ from
   this patient's usual beat?").
3. **Neighbour beats:** the previous and next beat as extra channels, as a cardiologist compares a beat with those
   around it.
4. **Training-only augmentation** of amplitude, baseline and noise, imitating differences between patients.

Each is added on top of the previous run as a single change, and every result is reported, including those that got
worse. Table 2.2 sets our results beside the literature; Table 2.3 and Figure 2.1 compare with the only paper that
tested one model both ways.

*Table 2.2: Literature on unseen patients vs our work*

| Point | Literature | Our work | Verdict |
|---|---|---|---|
| Does performance drop on new patients? | Yes: F1 95.5 → 83.9 [5]; macro F1 0.92 → 0.547 [16] | Yes: **0.929 → 0.407** for the reproduced paper model | Agrees |
| Size of the drop | −0.37 macro F1 [16] | −0.52 for a plain CNN with no timing input | Larger, because the model sees no timing |
| Do RR features help? | Common in inter-patient work [4], [5] | +0.234 macro F1; S F1 0.17 → 0.64 | Agrees |
| Do LSTMs help on new patients? | CNN-BiLSTM still 0.547 [16] | Our earlier CNN-LSTM+RR 0.448 < CNN+RR 0.527 (Table 4.5) | No evidence that they help |
| Best macro F1 on new patients | 0.547 [16] (non-standard split) | **0.690** (standard DS1/DS2) | Higher, with a split caveat |

*Table 2.3: Ibrahim [16] (patient-wise) vs our proposed model (P3)*

| | Ibrahim [16] | Ours (P3) |
|---|---|---|
| Model | 1D-CNN + BiLSTM, conditional GAN, focal loss | Base-paper 1D-CNN + RR + template + neighbours + augmentation, 1.23 M parameters, no LSTM |
| Classes | 5 (N, S, V, F, Q) | 4 AAMI (N, S, V, F) |
| New-patient split | 34 train / 14 test records, non-standard | Standard DS1 (22) → DS2 (22) [4] |
| Mixed-patient macro F1 | 0.92 | 0.929 (our reproduction) |
| **New-patient macro F1** | **0.547** | **0.690** |
| New-patient S / F / V recall | 0.209 / 0.021 / 0.809 | 0.504 / 0.316 / 0.951 |

![Figure 2.1](figures/fig_ibrahim15_vs_ours.png)

*Figure 2.1: Ibrahim [16] (patient-wise split) vs our proposed model on unseen patients. Class sets and record splits differ, so this is indicative, not a like-for-like ranking.*

## 2.3 Feasibility Study

| Aspect | Assessment |
|---|---|
| **Technical** | All data are public (PhysioNet). The base paper specifies every layer. One model trains in about 45 minutes on a free Kaggle T4 GPU; seven full models have been trained so far. |
| **Economic** | Zero cost: open data, open-source libraries, free cloud GPU time. |
| **Schedule** | Reproduction and model development finished in December 2026, leaving January–May 2027 for explanations, robustness, external testing, the demonstration and the final report (Gantt chart). |
| **Risks** | F beats come almost entirely from one training record (208) and one test record (213), so F cannot be fully solved with MIT-BIH alone. Results use one seed (42), so small differences between runs (< 0.01–0.02) are not significant. |

---

# CHAPTER 3: SYSTEM ANALYSIS & DESIGN

## 3.1 Requirement Specification

*Table 3.1: Functional and non-functional requirements*

| # | Requirement | Type | How it is met |
|---|---|---|---|
| R1 | Build the base paper's dataset from raw MIT-BIH and match its class counts | Functional | Five label-matching rules compared with the paper (Appendix 2) |
| R2 | Reproduce the paper's network and training exactly | Functional | Same layers, optimiser, batch, epochs; parameter count checked by a unit test |
| R3 | Support intra- and inter-patient splits, with no patient in both train and test for inter | Functional | Unit test asserts no shared record |
| R4 | Add each extension as a switch, leaving the paper model unchanged when switched off | Functional | One flag per extension |
| R5 | Never use the test set for any choice | Non-functional | Fixed 500 epochs, final weights; validation only from DS1 |
| R6 | Every run reproducible | Non-functional | Seed 42; configuration, split indices, history, predictions and metrics saved per run |
| R7 | Report per-class results and label every result intra or inter | Non-functional | Every table carries the protocol |

## 3.2 Flowcharts

![Figure 3.1](figures/fig_workflow.png)

*Figure 3.1: Workflow. Blue stages reproduce the base paper; orange stages are our extensions.*

![Figure 3.2](figures/fig_flowchart.png)

*Figure 3.2: Flowchart of the processing pipeline, from raw records to the test result.*

![Figure 3.3](figures/fig_split.png)

*Figure 3.3: (a) Intra-patient: every record gives beats to both sets. (b) Inter-patient: each record is in exactly one set.*

## 3.3 Design and Test Steps / Criteria

### 3.3.1 Dataset preparation

- **Scaling:** each record is z-scored (mean 0, standard deviation 1), our reading of "the same mean and standard
  deviation" in [1].
- **R-peak detection:** XQRS from the WFDB package, as in the paper.
- **Segmentation:** 180 samples (0.5 s), 90 before and 90 after each R peak; windows crossing a record edge are dropped.
- **Labelling:** a window is kept only if it contains exactly one annotation, whose symbol is mapped to its AAMI class
  (Table 3.2). This rule matched the paper's class counts best of five rules tried (Appendix 2).

*Table 3.2: Mapping of MIT-BIH symbols to AAMI classes [3]*

| AAMI class | MIT-BIH symbols | Meaning |
|---|---|---|
| N | N, L, R, e, j | normal, bundle-branch block, atrial and nodal escape |
| S | A, a, J, S | atrial, aberrated atrial, nodal and supraventricular premature |
| V | V, E | premature ventricular contraction, ventricular escape |
| F | F | fusion of ventricular and normal beat |

Our dataset has 99,931 beats (N 90,005, S 2,658, V 6,489, F 779) against the paper's 99,774 (89,694 / 2,814 /
6,487 / 779): V and F agree within 2 beats, N within 0.35%, and S is 156 beats (5.5%) short.

![Figure 3.4](figures/fig_class_counts.png)

*Figure 3.4: Beats per class, paper (Table 1 of [1]) vs our dataset.*

### 3.3.2 Splitting protocols

*Table 3.3: Beats in each partition (seed 42)*

| Protocol | Train | Validation | Test | Test N / S / V / F |
|---|---|---|---|---|
| Intra-patient (paper's protocol) | 59,958 | 14,990 | 24,983 | 22,501 / 665 / 1,622 / 195 |
| Inter-patient (DS1 → DS2) | 40,156 | 10,039 | 49,013 | 43,825 / 1,808 / 2,997 / 383 |
| Inter-patient, P4 only (4 whole DS1 patients as validation) | 18 DS1 records | records 116, 118, 205, 223 | 49,013 | as above |

The four paced records (102, 104, 107, 217) belong to neither DS1 nor DS2. Class imbalance (about 90% N) is handled
with balanced class weights w_c = n / (4 · n_c) from the training labels only; for the inter-patient split this gives
N 0.27, S 14.76, V 3.83, F 31.69, so one F beat counts about 115 times as much as one N beat.

### 3.3.3 Base model and training

The network follows Algorithm 1 of [1] (Figure 3.5): three blocks, each with two 1D convolutions (128 filters,
kernel 10, ReLU), max-pooling 2, dropout 0.2 and batch normalisation; then a 512-unit dense layer, dropout and a 4-way
softmax. Without padding the signal shrinks 180 → 171 → 162 → 81 → 72 → 63 → 31 → 22 → 13 → 6, giving 6 × 128 = 768
features and **1,218,564 parameters**.

![Figure 3.5](figures/fig_architecture.png)

*Figure 3.5: Architecture of the reproduced 1D-CNN [1] with our RR branch (orange).*

*Table 3.4: Training settings (identical for every run)*

| Setting | Value | Source |
|---|---|---|
| Loss | Sparse categorical cross-entropy, class-weighted | [1] |
| Optimiser | Adam, learning rate 0.001, decay 1e-6 | [1] |
| Batch size / epochs | 512 / 500 | [1] |
| Weights evaluated | after the final epoch (no early stopping); P4 only: best validation epoch | [1] mentions none |
| Random seed | 42 | our choice |

### 3.3.4 Extensions and proposed model

**A – inter-patient evaluation.** Identical model and training; only the split changes to DS1 → DS2.

**B – RR features.** Four intervals per beat (pre, post, local = mean of the last 10 pre-RR values, and the record
mean) give five ratios (Table 3.5). Dividing by the patient's own mean RR removes personal heart rate: a ratio of 0.7
means "30% early" for every patient. Example: mean RR 0.80 s and a beat 0.56 s after its predecessor gives
pre/mean = 0.70. The features pass through a 16-unit dense layer and join the 768 CNN features.

*Table 3.5: The five RR features*

| # | Feature | Meaning |
|---|---|---|
| 1 | pre / mean | did the beat come early for this patient? |
| 2 | post / mean | was there a pause after it? |
| 3 | local / mean | is the heart currently faster or slower than usual? |
| 4 | pre / local | early compared with the last few seconds? |
| 5 | post / pre | compensatory pause (short, then long) |

![Figure 3.6](figures/fig_rr_by_class.png)

*Figure 3.6: The pre/mean RR feature alone separates S and V from N in our data (median S beat at 0.72×, N at 1.01×).*

**P1 – template-difference channel.** For each record the template is the median of all its beats, which
approximates that patient's normal beat. A second channel carries beat − template: close to zero for a beat that is
normal for this patient, large where an abnormal beat differs (Figure 3.7). No labels are used. Known risk: if most
beats of a record are abnormal, its template is abnormal.

![Figure 3.7](figures/fig_template_idea.png)

*Figure 3.7: Template-difference channel for record 119: a normal beat leaves almost nothing, a V beat a large difference.*

**P2 – neighbour beats.** The previous and next beat of the same record become channels 3 and 4. At a record's first
or last beat the beat itself is used, so a beat never borrows a neighbour from another patient.

**P3 – augmentation (proposed model).** During training only, each beat is scaled by a random factor in [0.8, 1.2],
shifted by a baseline offset in [−0.1, 0.1], and Gaussian noise (SD 0.05) is added. Test beats are unchanged.

**P4 – epoch selection on held-out patients.** P3 trained on 18 DS1 records; the epoch with the best macro F1 on the
other four DS1 records (116, 118, 205, 223) is kept instead of the final epoch.

*Table 3.6: Parameter count of each model*

| Model | Input | Parameters |
|---|---|---|
| Paper model, A | 180 × 1 | 1,218,564 |
| B (+ RR) | 180 × 1 + 5 RR | 1,226,852 |
| P1 (+ template) | 180 × 2 + 5 RR | 1,228,132 |
| P2, P3, P4 | 180 × 4 + 5 RR | 1,230,692 |

### 3.3.5 Evaluation criteria

For each class, with TP, FP, FN the true positives, false positives and false negatives: **precision** =
TP/(TP+FP), **recall (sensitivity)** = TP/(TP+FN), **F1** = 2·P·R/(P+R). **Macro F1**, the unweighted mean of the
four class F1-scores, is the headline metric because accuracy is dominated by N (about 90% of beats). AUC is the
one-vs-rest area under the ROC curve. The test set is evaluated once, at the end.

## 3.4 Algorithms and Pseudo Code

### 3.4.1 Dataset construction

```
for each of the 48 MIT-BIH records:
    x      <- lead II signal, z-scored over the whole record
    peaks  <- XQRS(x)
    for each peak r (not within 90 samples of a record edge):
        window <- x[r-90 : r+90]
        if the window contains exactly one annotation:
            label <- AAMI class of that annotation (drop Q / unknown)
            store (window, label, record, r)
RR features <- [pre/mean, post/mean, local/mean, pre/local, post/pre] per beat
```

### 3.4.2 Input construction for the proposed model

```
for each record:
    template <- median of all the record's beats (sample by sample, no labels)
for each beat i of record k:
    ch0 <- beat i
    ch1 <- beat i - template(k)
    ch2 <- beat i-1 if it belongs to record k, else beat i
    ch3 <- beat i+1 if it belongs to record k, else beat i
input <- [ch0, ch1, ch2, ch3]  (180 x 4)  and  the 5 RR features
```

### 3.4.3 Training and evaluation

```
split    <- DS1 (train + validation) / DS2 (test)
weights  <- balanced class weights from the training labels
model    <- 1D-CNN of the base paper with RR branch and 4 input channels
for epoch = 1 .. 500:
    for each batch of 512 beats:
        augment (training only): x <- a*x + b + noise, a in [0.8,1.2], b in [-0.1,0.1], noise SD 0.05
        update weights with Adam on the class-weighted loss
evaluate the final weights once on DS2: per-class P / R / F1 / AUC, macro F1, confusion matrix
```

## 3.5 Testing Process

Testing has three levels:

1. **Unit tests** (Table 3.7), run before every training run.
2. **Smoke runs:** two epochs on 4,000 beats on the laptop CPU, to check that the whole pipeline runs and writes all
   outputs before a 45-minute GPU run is started. Their scores are not used.
3. **Full runs** on the cloud GPU; each saves its configuration, split indices, training history, test predictions,
   confusion matrices and a metrics file. Every number in Chapter 4 is read from these files.

*Table 3.7: Unit tests*

| Test | Checks |
|---|---|
| Dataset | beats sorted by record and R peak; four classes; window length 180 |
| Split | no record in both DS1 and DS2; paced records excluded |
| Paper model | parameter count is exactly 1,218,564 |
| Input channels | template and neighbour channels correct; neighbours never cross a record boundary |
| Augmentation | active in training only; identical outputs at test time |
| Adversarial head, MC dropout (next phase) | gradient reversal flips the gradient; MC model shares the trained weights |

---

# CHAPTER 4: RESULTS / OUTPUTS

All results: seed 42, 500 epochs, Kaggle T4 GPU. **Every table states the protocol.**

## 4.1 Reproduction of the base paper (intra-patient)

*Table 4.1: Test results of the reproduction vs Table 3 of [1] (intra-patient, random beat split)*

| Metric | Paper | Ours | Difference |
|---|---|---|---|
| Accuracy | 0.99 | **0.990** | 0.000 |
| Macro precision / recall / F1 | 0.93 / 0.94 / 0.93 | 0.925 / 0.935 / **0.929** | −0.005 / −0.005 / −0.001 |
| F1 N / S / V / F | 1.00 / 0.92 / 0.98 / 0.85 | 0.995 / 0.895 / 0.977 / 0.850 | −0.005 / −0.025 / −0.003 / 0.000 |
| Recall N / S / V / F | 1.00 / 0.93 / 0.97 / 0.85 | 0.996 / 0.884 / 0.972 / 0.887 | |
| AUC N / S / V / F | 1.00 / 1.00 / 1.00 / 0.99 | 0.995 / 0.990 / 0.999 / 0.989 | within 0.01 |

Accuracy and macro F1 match the paper to two decimal places, and every per-class value is within 0.05. The largest gap
is S recall (0.884 vs 0.93), consistent with our 156 fewer S beats. **The reproduction is successful.**
Training took 3,905 s (7.8 s per epoch).

![Figure 4.1](figures/fig_paper_vs_ours.png)

*Figure 4.1: Per-class precision, recall and F1 of the paper and of our reproduction.*

| (a) | (b) |
|---|---|
| ![](figures/cm_intra.png) | ![](figures/curves_intra.png) |

*Figure 4.2: Reproduction (intra-patient): (a) test confusion matrix, (b) training curves.*

## 4.2 Same model on unseen patients (A) and with RR features (B)

Changing **only** the split dropped macro F1 from 0.929 to **0.407**. Two failure modes appear (Figure 4.3a):
8,107 of 43,825 normal test beats (18.5%) were labelled as another class, and only 565 of 1,808 S beats were found
(recall 0.31). The network had learnt what the training patients' beats look like rather than what makes a beat
abnormal: on a new patient a normal beat of unfamiliar shape looks abnormal, and an S beat, nearly normal in shape,
looks normal. F was almost never recognised (F1 0.009), because F beats come almost only from record 208 (training)
and 213 (test).

Adding the five RR features raised macro F1 to **0.641** (+0.234). S F1 rose from 0.166 to 0.636 and S recall from
0.31 to 0.76 (1,380 of 1,808); normal beats wrongly flagged fell to 2,413 (5.5%). Timing is exactly what a
single-beat CNN cannot see, and normalising it by each patient's own rhythm makes it transfer.

| (a) A: inter-patient | (b) B: inter-patient + RR |
|---|---|
| ![](figures/cm_inter.png) | ![](figures/cm_inter_rr.png) |

*Figure 4.3: Test confusion matrices on the 22 unseen DS2 patients.*

## 4.3 Proposed model ladder (P1–P4)

![Figure 4.4](figures/fig_ladder_macro_f1.png)

*Figure 4.4: Test macro F1 of every run. Only the first bar is intra-patient; all others are tested on the 22 unseen DS2 patients.*

*Table 4.2: All runs, test results (seed 42)*

| Run | Protocol | Adds | Params | Accuracy | **Macro F1** | Macro AUC | N beats wrongly flagged |
|---|---|---|---|---|---|---|---|
| Paper reproduction | intra | – | 1,218,564 | 0.990 | **0.929** | 0.993 | 95 of 22,501 |
| A | inter | new patients | 1,218,564 | 0.792 | 0.407 | 0.811 | 8,107 of 43,825 |
| B | inter | + RR | 1,226,852 | 0.929 | 0.641 | 0.905 | 2,413 |
| P1 | inter | + template | 1,228,132 | 0.939 | 0.556 | 0.942 | 1,233 |
| P2 | inter | + neighbour beats | 1,230,692 | 0.945 | 0.633 | 0.925 | **794** |
| **P3 (proposed)** | **inter** | **+ augmentation** | **1,230,692** | **0.953** | **0.690** | **0.948** | 988 |
| P4 | inter | + best epoch on 4 val. patients | 1,230,692 | 0.942 | 0.604 | 0.920 | 1,316 |

*Table 4.3: Per-class results of every inter-patient run (test = DS2, 49,013 beats)*

| Run | F1 N / S / V / F | Recall N / S / V / F | Precision N / S / V / F |
|---|---|---|---|
| A | 0.878 / 0.166 / 0.574 / 0.009 | 0.815 / 0.312 / 0.846 / 0.013 | 0.952 / 0.113 / 0.434 / 0.007 |
| B | 0.963 / **0.636** / 0.824 / 0.140 | 0.945 / **0.763** / 0.893 / 0.222 | 0.982 / 0.546 / 0.766 / 0.102 |
| P1 | 0.969 / 0.322 / 0.896 / 0.038 | 0.972 / 0.283 / **0.980** / 0.021 | 0.967 / 0.375 / 0.825 / 0.235 |
| P2 | 0.974 / 0.433 / 0.895 / 0.230 | **0.982** / 0.317 / 0.853 / **0.405** | 0.967 / **0.683** / **0.941** / 0.161 |
| **P3** | **0.976** / 0.550 / 0.923 / **0.310** | 0.977 / 0.504 / 0.951 / 0.316 | 0.975 / 0.605 / 0.897 / **0.304** |
| P4 | 0.971 / 0.481 / **0.925** / 0.039 | 0.970 / 0.485 / 0.927 / 0.042 | 0.972 / 0.478 / 0.924 / 0.037 |

**Reading the ladder.**

- **P1 (0.556) and P2 (0.633) are below B.** The shape channels clearly helped V (F1 0.82 → 0.90) and cut false alarms
  on normal beats (2,413 → 794 in P2), but S fell sharply.
- **Cause of the S drop: one patient.** Record 232 holds 1,375 of the 1,808 DS2 S beats (76%) and only 394 N beats,
  so its median "template" is itself an S beat and its S beats look "normal for this patient" (Table 4.4). Record 222
  behaves the same way. This was the risk noted in Section 3.3.4. Removing 232 from the test set would be choosing
  test data after seeing results, so it is **not** done; the "without 232" column below is analysis only. A template
  built only from regular-rhythm beats was considered and rejected before training, because 99% of record 232's
  regular-rhythm beats are also S.
- **P3 (0.690) is the best inter-patient result**, +0.049 over B and +0.283 over A. Augmentation recovered part of the
  S loss (record 232 S recall 0.30 → 0.53) and improved F (0.230 → 0.310), while keeping V high (0.923) and false
  alarms low (988, 2.3% of N beats). S recall (0.50) is still below B (0.76).
- **P4 (0.604) is worse than P3.** Its chosen epoch (80, validation macro F1 0.763) was a one-epoch spike: the four
  validation patients hold only 171 S and 23 F beats, so validation macro F1 jumps between about 0.57 and 0.76 from
  epoch to epoch. F collapsed (308 of 383 F beats called N), and training also lost about 20% of DS1. **The proposed
  model is therefore frozen at P3**, with the paper's fixed 500-epoch budget, so no choice was made on test data.

*Table 4.4: Record-level analysis of S recall (post-hoc, from saved test predictions; not used for any choice)*

| Run | S recall, record 232 (1,375 S) | S recall, record 222 (200 S) | Macro F1, all DS2 | Macro F1 without 232 |
|---|---|---|---|---|
| A | 0.29 | 0.57 | 0.407 | 0.387 |
| B | **0.84** | **0.78** | 0.641 | 0.548 |
| P1 | 0.26 | 0.21 | 0.556 | 0.533 |
| P2 | 0.30 | 0.41 | 0.633 | 0.624 |
| P3 | 0.53 | 0.47 | **0.690** | **0.632** |
| P4 | 0.47 | 0.60 | 0.604 | 0.557 |

| (a) P1 | (b) P2 |
|---|---|
| ![](figures/cm_p1.png) | ![](figures/cm_p2.png) |
| **(c) P3, proposed** | **(d) P4** |
| ![](figures/cm_p3.png) | ![](figures/cm_p4.png) |

*Figure 4.5: Test confusion matrices of P1–P4 on unseen patients.*

| (a) P3 | (b) P4 |
|---|---|
| ![](figures/curves_p3.png) | ![](figures/curves_p4.png) |

*Figure 4.6: Training curves. Validation for P3 is random DS1 beats (not used for any choice); for P4 it is four whole DS1 patients.*

## 4.4 Earlier experiments with our own pipeline

Before the reproduction, our own pipeline (252-sample band-pass-filtered beats, different class weights and epoch rule)
gave the results below. They are **not directly comparable** with Tables 4.1–4.3, but they show the same pattern and
motivated the reproduction.

*Table 4.5: Earlier experiments (seed 42, macro F1 in %)*

| Model | Params | Intra-patient (random 80/20) | Inter-patient (DS1 → DS2) |
|---|---|---|---|
| RR-only logistic regression | 24 | 46.50 | 47.35 |
| CNN | 44,676 | 88.47 | 37.49 |
| CNN-LSTM | 89,988 | – | 42.20 |
| CNN-LSTM + RR | 91,108 | 93.02 | 44.80 |
| Residual CNN | 185,412 | 92.69 | 43.75 |
| CNN + RR | 45,796 | – | **52.67** |

At the mid-semester stage (pre-segmented Kaggle MIT-BIH data [36], 5 classes, intra-patient), our baseline CNN
reached 94.41% accuracy and 76.29% macro F1, and the residual CNN 98.41% and 91.10%.

## 4.5 Summary of outputs

| Output | Status |
|---|---|
| Reproduced dataset (99,931 beats) and model (1,218,564 parameters) | Done; matches the paper at 2 decimal places |
| Inter-patient evaluation of the paper model | Done: 0.929 → 0.407 |
| Proposed model (P3) | Done and frozen: 0.690 inter-patient macro F1 |
| Negative results with causes (P1, P4) | Done and reported |
| MC-dropout uncertainty and rejection | Implemented and unit-tested; full run pending |
| Adversarial patient head (P5) | Implemented; training run pending |

---

# CHAPTER 5: CONCLUSIONS / RECOMMENDATIONS

## 5.1 Conclusions

1. **The base paper was reproduced.** From its written description only, the 1D-CNN of Ahmed et al. [1] reached
   accuracy 0.990 and macro F1 0.929 against the reported 0.99 and 0.93 (intra-patient).
2. **Its result does not transfer to new patients.** With only the split changed to DS1 → DS2, macro F1 fell to 0.407,
   confirming on a reproduced published model what reviews report [5], [7].
3. **Patient-relative inputs recover much of the gap.** RR timing (0.641) and the proposed template, neighbour-beat and
   augmentation inputs (0.690) improve the paper model by +0.283 macro F1 on unseen patients, with V F1 0.923 and
   normal-beat false alarms cut from 8,107 to 988. This is higher than the only comparable patient-wise result in our
   survey (0.547 [16]), with a caveat on the different class set and split.
4. **Negative results have causes.** The template alone failed because the main S test patient (record 232) is
   dominated by S beats; epoch selection on four validation patients failed because that validation set is too small.
5. **Limits.** 0.690 is not state of the art and is not claimed as such. S recall (0.50) and F (F1 0.31) remain weak;
   F is concentrated in two records. One seed; records 201 and 202 come from the same patient (a small DS1/DS2 overlap).

## 5.2 Work plan for the next phase

*Table 5.1: Work plan (December 2026 – May 2027)*

| When | Task | Objective |
|---|---|---|
| Dec 2026 | Full MC-dropout uncertainty run on P3: F1 at fixed coverage 100–50%, reported separately from 0.690; train P5 (adversarial patient head, after Jeong et al. [26]) | 2, 4 |
| Jan 2027 | Grad-CAM [33] and Gradient SHAP [28] on the reproduced and proposed models; share of importance on P wave, QRS and T wave per class; deletion test of faithfulness | 3 |
| Feb 2027 | NSTDB muscle-artefact noise at 18, 6 and 0 dB: F1 and explanation stability | 4 |
| Mar 2027 | External test on the INCART database (resampled to 360 Hz), no retraining | 4 |
| Apr 2027 | Streamlit dashboard: choose a record, view predictions, explanations and uncertainty | 5 |
| May 2027 | Final report and presentation | – |

**Anticipated challenges:** F beats are too few to learn from MIT-BIH alone; explanations of a model that is right
only 50% of the time on S beats must be interpreted with care; INCART uses a different sampling rate and lead set.

## 5.3 Expected outcomes

- A patient-independent beat classifier built on a reproduced published model, with every step and every negative
  result documented.
- Explanations evaluated on unseen patients, testing whether the proposed model attends to the QRS complex and the RR
  timing rather than to patient-specific shape; this addresses the gap that almost all XAI papers use random splits.
- Robustness curves (F1 and explanation stability against noise level) and an uncertainty-based "refer to
  cardiologist" option.
- A working demonstration dashboard and the final report.

## 5.4 Recommendations

- Always report inter-patient (DS1 → DS2) results next to any intra-patient number.
- Give the model timing information; a single 0.5 s beat window cannot recognise S beats on new patients.
- Do not select epochs on a validation set of only a few patients; use a fixed budget or a larger patient-wise
  validation.

---

# CHAPTER 6: REFERENCES

[1] A. A. Ahmed, W. Ali, T. A. A. Abdullah, and S. J. Malebary, "Classifying cardiac arrhythmia from ECG signal using 1D CNN deep learning model," Mathematics, vol. 11, Art. no. 562, 2023.

[2] G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45-50, 2001.

[3] Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms, ANSI/AAMI EC57:2012, Association for the Advancement of Medical Instrumentation, Arlington, VA, USA, 2012.

[4] P. de Chazal, M. O'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196-1206, Jul. 2004.

[5] Q. Xiao, K. Lee, S. A. Mokhtar, I. Ismail, A. L. bin Md Pauzi, Q. Zhang, and P. Y. Lim, "Deep learning-based ECG arrhythmia classification: A systematic review," Appl. Sci., vol. 13, Art. no. 4964, 2023.

[6] N. N. Kulkarni, Nagaraja G. S., B. G. Sudarshan, and Yeriswamy M. C., "Recent advances in deep learning based arrhythmia classification using ECG and PPG signals: A systematic review," Discover Comput., vol. 29, Art. no. 666, 2026.

[7] G. A. L. Silva, P. H. L. Silva, G. J. P. Moreira, V. L. S. Freitas, J. C. Gertrudes, and E. J. S. Luz, "A systematic review of ECG arrhythmia classification: Adherence to standards, fair evaluation, and embedded feasibility," arXiv:2503.07276, 2025.

[8] A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, vol. 101, no. 23, pp. e215-e220, 2000.

[9] S. Smigiel, K. Palczynski, and D. Ledzinski, "ECG signal classification using deep learning techniques based on the PTB-XL dataset," Entropy, vol. 23, Art. no. 1121, 2021.

[10] N. A. Mehdi and A. A. Drigh, "ECG classification on PTB-XL: A data-centric approach with simplified CNN-VAE," arXiv:2603.07558, 2026.

[11] Z. Ebrahimi, M. Loni, M. Daneshtalab, and A. Gharehbaghi, "A review on deep learning methods for ECG arrhythmia classification," Expert Syst. Appl.: X, vol. 7, Art. no. 100033, 2020.

[12] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, "Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017-2023," Front. Physiol., vol. 14, Art. no. 1246746, 2023.

[13] N. Alamatsaz, L. Tabatabaei, M. Yazdchi, H. Payan, N. Alamatsaz, and F. Nasimi, "A lightweight hybrid CNN-LSTM explainable model for ECG-based arrhythmia detection," Biomed. Signal Process. Control, vol. 90, Art. no. 105884, 2024.

[14] P. Pramkeaw, W. Leangruttananon, P. Suksomboon, T. Tapianthong, and S. Kitdanarakorn, "Deep learning-based ECG arrhythmia detection system: A comparative study of CNN, RNN, and LSTM architectures," in Proc. IEEE Int. Conf. Cybernetics and Innovations (ICCI), 2026, doi: 10.1109/ICCI68752.2026.11506504.

[15] Y. Wang and S. Rani, "Hybrid CNN-LSTM model for ECG-based arrhythmia detection in internet of medical things," Discover Internet Things, vol. 6, Art. no. 7, 2026.

[16] Sa. I. Ibrahim, "A hybrid deep learning algorithm for ECG-based heart disease classification," Sci. Rep., vol. 16, Art. no. 29911, 2026.

[17] S. Qin, L. Han, X. Zhang, Y. Zhang, and N. Li, "ECG beat classification based on dilated multi-scale ResNet and BiLSTM," Meas. Sci. Technol., vol. 37, Art. no. 285701, 2026.

[18] K. K. Reddy C., A. Daduvy, V. S. Kaza, M. Shuaib, M. Mohzary, S. Alam, and A. Sheneamer, "A multi-scale convolutional LSTM-dense network for robust cardiac arrhythmia classification from ECG signals," Comput. Biol. Med., vol. 191, Art. no. 110121, 2025.

[19] B. A. Hassoon, S. Xiong, M. A. Hasson, R. Salahudeen, A. O. Abdulsalami, and T. Khan, "Dual-branch bidirectional attention fusion of temporal and hierarchical representations for robust ECG arrhythmia classification," Expert Syst. Appl., vol. 331, Art. no. 133409, 2026.

[20] H. El-Ghaish and E. Eldele, "ECGTransForm: Empowering adaptive ECG arrhythmia classification framework with bidirectional transformer," Biomed. Signal Process. Control, vol. 89, Art. no. 105714, 2024.

[21] S. Huang, S. Chen, Z. Guo, K. Ji, and M. Zhang, "MSCA-TNet based deep learning method for ECG arrhythmia classification," Sci. Rep., vol. 16, Art. no. 28152, 2026, doi: 10.1038/s41598-026-58850-y.

[22] H. Liu, "A hybrid model combining 1D-CNN and BERT for intelligent ECG arrhythmia classification," Sci. Rep., vol. 15, Art. no. 44456, 2025.

[23] D. Kim, K. R. Lee, D. S. Lim, K. H. Lee, J. S. Lee, D.-Y. Kim, and C.-B. Sohn, "A novel hybrid CNN-transformer model for arrhythmia detection without R-peak identification using stockwell transform," Sci. Rep., vol. 15, Art. no. 7817, 2025.

[24] Q. Chen, C. Lian, B. Xu, Q. Zhou, Y. Su, and Z. Zeng, "Large language model-assisted multi-scale hierarchical classification of ECG signals," Knowl.-Based Syst., vol. 324, Art. no. 113807, 2025.

[25] P. Kavitha and L. Shakkeera, "An explainable deep learning framework for accurate and automated cardiac arrhythmia classification using electrocardiogram signals," Biomed. Signal Process. Control, vol. 117, Art. no. 109590, 2026.

[26] Y. Jeong, J. Lee, and M. Shin, "Enhancing inter-patient performance for arrhythmia classification with adversarial learning using beat-score maps," Appl. Sci., vol. 14, Art. no. 7227, 2024.

[27] W. Zhang, X. Di, G. Wei, S. Geng, Z. Fu, and S. Hong, "Cardiac arrhythmia classification with rejection of ECG recordings based on uncertainty estimation from deep neural networks," Neural Comput. Appl., vol. 36, pp. 4047-4058, 2024.

[28] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 4765-4774.

[29] J. Beck and A. John, "Explainable AI (XAI) for arrhythmia detection from electrocardiograms," arXiv:2508.17294, 2025.

[30] M. A. Talukder, A. S. Talaat, N. J. Muna, A. Alazab, M. Kazi, and U. K. Das, "An explainable deep learning framework for trustworthy arrhythmia detection from ECG signals," Sci. Rep., vol. 15, Art. no. 39496, 2025.

[31] V. Asha, P. Kavitha, R. Sri Gokulam, S. Ciyamala Kushbu, M. Jayashree, and N. Gayathri, "ECG arrhythmia classification a lightweight, explainable, and web-deployable deep learning framework using knowledge-distilled GAN features and Flask," Nat. Resour. Hum. Health, vol. 6, no. 14s, pp. 289-296, 2026.

[32] D. Tenepalli and T. M. Navamani, "Design of an explainable deep learning framework for ECG-based arrhythmia prediction," IEEE Access, vol. 13, pp. 200754-, 2025, doi: 10.1109/ACCESS.2025.3636481.

[33] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618-626.

[34] J.-H. Jang, Y.-Y. Jo, S. Kang, J. M. Son, H. S. Lee, J. Kwon, and M. S. Lee, "A novel XAI framework for explainable AI-ECG using generative counterfactual XAI (GCX)," Sci. Rep., vol. 15, Art. no. 23608, 2025.

[35] M. Ashhad, S. Rahmani, M. Fayiz, A. Etemad, and J. Hashemi, "Uncertainty-aware multi-view arrhythmia classification from ECG," arXiv:2506.06342, 2025.

[36] M. Kachuee, S. Fazeli, and M. Sarrafzadeh, "ECG heartbeat classification: A deep transferable representation," in Proc. IEEE Int. Conf. Healthcare Informatics (ICHI), 2018, pp. 443-444.

---

# CHAPTER 7: APPENDICES

## Appendix 1: Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification – Points where the base paper is silent and the choice made

| Topic | Paper | Our choice |
|---|---|---|
| Peak-to-label matching | not described | exactly one annotation in the window (rule E) |
| Records 102, 104 | "lead II of 48 records" | first channel (no MLII available) |
| Scaling | "same mean and standard deviation" | z-score of the whole record |
| Filtering | "noise-attenuated", no filter given | no filter |
| Split seed | not given | 42 |
| Validation split | Keras validation_split = 0.2 | the same rows, taken explicitly |
| Class-weight formula | "class-weight technique" | scikit-learn "balanced" |
| Learning-rate decay | Keras 2 argument decay = 1e-6 | identical formula lr/(1 + 1e-6·step) in Keras 3 |
| Padding, pool stride | not given | Keras defaults (valid, stride 2) |
| Weights evaluated | 500 epochs, no checkpoint mentioned | final weights |
| Software / hardware | Keras 2, GTX 1070 | Keras 3, Tesla T4 (GPU results are not bit-exact) |

## Appendix 2: Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification – Class counts of five label-matching rules

| Rule | N | S | V | F | Total |
|---|---|---|---|---|---|
| **Paper, Table 1 [1]** | 89,694 | 2,814 | 6,487 | 779 | 99,774 |
| A: annotation R peaks, no XQRS | 90,608 | 2,781 | 7,235 | 802 | 101,426 |
| B: XQRS, nearest annotation ≤ 0.05 s | 90,369 | 2,695 | 5,562 | 794 | 99,420 |
| C: XQRS, nearest annotation ≤ 0.10 s | 90,419 | 2,695 | 6,656 | 795 | 100,565 |
| D: XQRS, exactly one beat annotation | 90,714 | 2,696 | 6,655 | 795 | 100,860 |
| **E: XQRS, exactly one annotation (chosen)** | **90,005** | **2,658** | **6,489** | **779** | **99,931** |

The database contains only 2,781 S annotations, fewer than the paper's 2,814, so the paper probably counted some
annotations twice; the remaining S gap is recorded as a deviation.

## Appendix 3: Explainable Deep Learning Framework for Automated ECG Arrhythmia Detection and Classification – Test confusion matrices (rows = true N, S, V, F; columns = predicted)

| Run | Confusion matrix |
|---|---|
| Reproduction (intra) | [22406, 57, 16, 22] / [75, 588, 2, 0] / [25, 4, 1576, 17] / [11, 0, 11, 173] |
| A (inter) | [35718, 4393, 3206, 508] / [1175, 565, 63, 5] / [271, 18, 2535, 173] / [340, 6, 32, 5] |
| B (inter) | [41412, 1136, 697, 580] / [324, 1380, 95, 9] / [153, 13, 2675, 156] / [272, 0, 26, 85] |
| P1 (inter) | [42592, 841, 379, 13] / [1148, 511, 149, 0] / [39, 9, 2936, 13] / [281, 1, 93, 8] |
| P2 (inter) | [43031, 251, 93, 450] / [1173, 573, 21, 41] / [110, 14, 2556, 317] / [180, 1, 47, 155] |
| P3 (inter, proposed) | [42837, 585, 181, 222] / [785, 912, 87, 24] / [106, 10, 2850, 31] / [201, 0, 61, 121] |
| P4 (inter) | [42509, 894, 144, 278] / [867, 876, 29, 36] / [62, 57, 2777, 101] / [308, 4, 55, 16] |
