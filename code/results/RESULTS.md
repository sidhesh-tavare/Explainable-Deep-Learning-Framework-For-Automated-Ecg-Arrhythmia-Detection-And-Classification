# Results (auto-generated 2026-12-06, from results/experiments.csv)

All values in %, on the TEST set. Macro F1 is the headline metric. Never compare an intra-patient number with an inter-patient one, or numbers from different pipeline versions (see src/ecgxai/experiment.py PIPELINE_VERSION).

## [v1, current] Inter-patient: train DS1, test DS2 (main result)

| Model (config) | Seeds | Params | Acc | Macro F1 | F1 N | F1 S | F1 V | F1 F | Rec S | Rec F |
|---|---|---|---|---|---|---|---|---|---|---|
| rr_logreg_ds | 1 | 24 | 77.29 | 47.35 | 87.35 | 38.11 | 63.69 | 0.26 | 57.41 | 2.06 |
| cnn_ds | 1 | 44,676 | 83.57 | 37.49 | 91.91 | 3.81 | 53.89 | 0.33 | 3.76 | 0.52 |
| cnnlstm_rr_ds | 1 | 91,108 | 78.08 | 44.80 | 87.22 | 15.58 | 76.34 | 0.06 | 12.31 | 0.52 |
| resnet_ds | 1 | 185,412 | 88.66 | 43.75 | 94.16 | 7.10 | 70.98 | 2.76 | 6.32 | 3.09 |
| cnnlstm_ds | 1 | 89,988 | 83.58 | 42.20 | 90.60 | 6.50 | 71.44 | 0.27 | 8.61 | 0.52 |
| cnn_rr_ds | 1 | 45,796 | 93.27 | 52.67 | 97.38 | 32.29 | 79.64 | 1.36 | 27.45 | 1.29 |

## [v1, current] Intra-patient: random 80/20 beat split (optimistic)

| Model (config) | Seeds | Params | Acc | Macro F1 | F1 N | F1 S | F1 V | F1 F | Rec S | Rec F |
|---|---|---|---|---|---|---|---|---|---|---|
| rr_logreg_random | 1 | 24 | 71.40 | 46.50 | 83.50 | 36.53 | 62.41 | 3.58 | 64.75 | 46.88 |
| cnnlstm_rr_random | 1 | 91,108 | 99.18 | 93.02 | 99.63 | 93.62 | 97.57 | 81.27 | 94.96 | 80.00 |

## [v0, superseded] Inter-patient: train DS1, test DS2 (main result)

| Model (config) | Seeds | Params | Acc | Macro F1 | F1 N | F1 S | F1 V | F1 F | Rec S | Rec F |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_ds | 1 | 44,676 | 89.93 | 41.02 | 95.07 | 3.99 | 64.57 | 0.44 | 2.67 | 0.26 |
| cnnlstm_rr_ds | 1 | 90,180 | 76.71 | 44.17 | 86.38 | 5.87 | 84.20 | 0.25 | 9.26 | 1.80 |
| resnet_ds | 1 | 185,412 | 84.69 | 39.07 | 92.48 | 3.77 | 59.57 | 0.45 | 2.61 | 1.55 |

## [v0, superseded] Intra-patient: random 80/20 beat split (optimistic)

| Model (config) | Seeds | Params | Acc | Macro F1 | F1 N | F1 S | F1 V | F1 F | Rec S | Rec F |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_random | 1 | 44,676 | 98.10 | 88.47 | 99.02 | 78.77 | 95.45 | 80.63 | 73.74 | 80.63 |
| cnnlstm_rr_random | 1 | 90,180 | 98.95 | 92.72 | 99.49 | 89.67 | 97.36 | 84.38 | 89.75 | 84.38 |
| resnet_random | 1 | 185,412 | 98.88 | 92.69 | 99.44 | 87.28 | 97.45 | 86.60 | 83.27 | 86.88 |

## All runs

| run_id | protocol | test macro F1 | best epoch | notes |
|---|---|---|---|---|
| 20261111-091432_cnn_ds_s42 | inter-patient | 41.02 | 8 | baseline CNN, inter-patient |
| 20261111-091753_cnnlstm_rr_ds_s42 | inter-patient | 44.17 | 3 | proposed CNN-LSTM+RR, inter-patient |
| 20261111-092100_resnet_ds_s42 | inter-patient | 39.07 | 4 | residual CNN (V2 E5), inter-patient |
| 20261111-092900_cnn_random_s42 | intra-patient | 88.47 | 30 | baseline CNN, intra-patient |
| 20261111-093858_cnnlstm_rr_random_s42 | intra-patient | 92.72 | 27 | proposed CNN-LSTM+RR, intra-patient |
| 20261111-095430_resnet_random_s42 | intra-patient | 92.69 | 27 | residual CNN (V2 E5), intra-patient |
| 20261111-102130_rr_logreg_ds_s42 | inter-patient | 47.35 | 0 | RR-only logistic regression baseline, inter-patient |
| 20261111-102132_rr_logreg_random_s42 | intra-patient | 46.50 | 0 | RR-only logistic regression baseline, intra-patient |
| 20261111-102136_cnn_ds_s42 | inter-patient | 37.49 | 30 | baseline CNN, inter-patient |
| 20261111-102756_cnnlstm_rr_ds_s42 | inter-patient | 44.80 | 28 | proposed CNN-LSTM+RR, inter-patient |
| 20261111-103723_resnet_ds_s42 | inter-patient | 43.75 | 27 | residual CNN (V2 E5), inter-patient |
| 20261111-105659_cnnlstm_ds_s42 | inter-patient | 42.20 | 29 | ablation: CNN-LSTM, no RR, inter-patient |
| 20261111-110901_cnn_rr_ds_s42 | inter-patient | 52.67 | 27 | ablation: CNN + RR, inter-patient |
| 20261111-111459_cnnlstm_rr_random_s42 | intra-patient | 93.02 | 30 | proposed CNN-LSTM+RR, intra-patient |
