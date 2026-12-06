# Pipeline: stages and contracts

```
PhysioNet mitdb ──download.py──▶ code/data/raw/mitdb/*.{hea,dat,atr}
        │
        ▼ preprocess.py (Objective 1)
  lead MLII → Butterworth 0.5–40 Hz (order 2, filtfilt) → annotated R peaks
  → 252-sample window (90 before, 162 after) → per-beat z-score
  → RR features [pre, post, local(10)] / record mean RR → AAMI label N/S/V/F
        │
        ▼
  code/data/processed/mitdb_beats.npz  +  class_counts.csv
        │
        ▼ splits.py
  random: stratified 80/20 train/test, then 20% of train → val      (intra-patient)
  ds    : DS1 → train (+4 DS1 records → val), DS2 → test            (inter-patient)
        │
        ▼ models/ + train.py (Objective 2)
  cnn | cnn_lstm(+RR) | resnet  →  Adam 5e-4, clipnorm 1, BN 0.9, batch 128, ≤30 epochs,
  sqrt class weights, best epoch on val macro F1, LR ×0.5 per 3 stale epochs, stop after 8
        │
        ▼ evaluate.py + experiment.py
  code/results/runs/<run_id>/{config.yaml, metrics.json, history.csv, predictions.npz, model.keras, figures/}
  code/results/experiments.csv  ──summarise_results.py──▶ code/results/RESULTS.md
```

## Stage 1: preprocessing (`code/src/ecgxai/data/preprocess.py`)

| Step | Choice | Why (viva) |
|---|---|---|
| Records | 44 non-paced (DS1 ∪ DS2), excluding 102, 104, 107 and 217 | AAMI recommends excluding paced records. 102 and 104 also lack MLII |
| Lead | MLII | The lead present in almost all records, where the QRS is clearest |
| Filter | Butterworth band-pass 0.5–40 Hz, order 2, `filtfilt` | Removes baseline wander (<0.5 Hz) and EMG/mains (>40 Hz). Zero-phase, so the R peak doesn't shift |
| R peaks | Expert annotations (`.atr`) | Isolates classification from detection error. Pan-Tompkins is future work |
| Window | 90 + 162 = 252 samples (−250 to +450 ms) | Covers the P [−250, −80], QRS [−50, +50] and T [+100, +400] ms regions used in Obj 3 |
| Normalisation | z-score per beat | Removes amplitude differences between patients and electrodes |
| RR features | pre-RR, post-RR, local mean of last 10 RRs, each ÷ record mean RR | S beats are premature: the timing, not the shape, gives them away. Normalising by the patient's mean RR makes the feature patient-independent |
| Labels | AAMI: N = {N, L, R, e, j}, S = {A, a, J, S}, V = {V, E}, F = {F}; Q dropped | Standard EC57 grouping. Q is tiny without paced records |
| Dropped beats | First and last beat of each record (no RR neighbour), windows crossing the record edge | |

### npz contract (`code/data/processed/mitdb_beats.npz`)

| key | dtype | shape | meaning |
|---|---|---|---|
| `X` | float32 | (n, 252) | z-scored beat, R peak at index 90 |
| `rr` | float32 | (n, 3) | [pre, post, local] RR ÷ record mean RR |
| `rr_sec` | float32 | (n, 3) | the same in seconds |
| `y` | int8 | (n,) | 0 = N, 1 = S, 2 = V, 3 = F |
| `record` | int16 | (n,) | MIT-BIH record number |
| `sample` | int32 | (n,) | R-peak sample index in the record |
| `classes`, `fs`, `win_before`, `win_after` | | scalars | metadata |

## Stage 2: splits (`code/src/ecgxai/data/splits.py`)

- **random (intra-patient):** `train_test_split(stratify=y, seed)` 80/20, then 20% of train → val. The same patients are in train and test, so this is optimistic and is reported only as a comparison with the literature and V2.
- **ds (inter-patient):** de Chazal DS1/DS2 (lists in `config.py`, Study Guide §1.9). Validation = the 4 DS1 records whose class shares are closest to 20%, chosen by exhaustive search over C(22, 4) = 7,315 combinations. This is deterministic, every class is present, and the result is logged in `metrics.json → val_records`. DS2 is touched only for the final prediction.

## Stage 3: models (`code/src/ecgxai/models/`)

| arch | Description | Params (4 classes, 252 samples) |
|---|---|---|
| `cnn` | V1 baseline: 3 × [Conv1D (32/64/128, k 7/5/3) → BN → ReLU → MaxPool 2] → GAP → Dense 64 → Dropout 0.3 → softmax | 44,676 |
| `cnn_lstm` (+`use_rr`) | Same conv front end → LSTM 64 (last state) → concat RR (3) → Dense 64 → Dropout → softmax | printed in run metrics |
| `resnet` | V2 E5: stem Conv 32 k7 → 3 residual blocks (32/64/128, 2 × Conv k5 + BN, 1×1 shortcut) → GAP → head | printed in run metrics |

Any arch can take `use_rr: true` (ablation configs in `code/configs/ablation/`).

## Stage 4: training and evaluation

See `code/src/ecgxai/train.py` and `experiment.DEFAULTS` for every hyper-parameter. Outputs are described in the docstring of `code/src/ecgxai/experiment.py`.

`code/results/experiments.csv` columns: `run_id, name, arch, use_rr, split, protocol, seed, params, best_epoch, epochs_run, seconds, val_macro_f1, test_acc, test_macro_f1, P_*/R_*/F1_* per class, test_macro_f1_tuned, notes`.
