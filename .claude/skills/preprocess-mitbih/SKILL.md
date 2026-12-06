---
name: preprocess-mitbih
description: Build, change or verify the Objective-1 MIT-BIH preprocessing stage of the ECG XAI FYP (download, band-pass filter, 252-sample beat windows, RR features, AAMI N/S/V/F labels, code/data/processed/mitdb_beats.npz, class-count table). Use when the npz is missing, when any preprocessing choice changes, or when class counts look wrong.
---

# Preprocess MIT-BIH (Objective 1)

Code: `code/src/ecgxai/data/{download,preprocess}.py`. Constants: `code/src/ecgxai/config.py`. Contract: `docs_and_agents/planning/PIPELINE.md`.

## Run
```bash
cd C:/Users/sidhe/Desktop/FYP
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python code/scripts/prepare_data.py     # downloads ~100 MB on first run
./.venv/Scripts/python -m pytest code/tests -q                                   # must show 0 skipped
```
The raw records go to `code/data/raw/mitdb/` (git-ignored). If PhysioNet is unreachable, ask the user to download
`https://physionet.org/content/mitdb/1.0.0/` and put the `.hea/.dat/.atr` files in `code/data/raw/mitdb/`.

## Check after every rebuild
1. The class-count table (`code/data/processed/class_counts.csv`) is close to the reference build of 2026-11-11:
   DS1 N/S/V/F = 45,824 / 943 / 3,788 / 414; DS2 = 44,218 / 1,836 / 3,219 / 388 (100,630 beats).
   These are within ~0.1% of the de Chazal (2004) counts. Any large change means a bug or a deliberate design change.
2. `code/tests/test_preprocess.py` passes. It covers the shape contract, no paced records, rr > 0 and a plausible count range.
3. Spot-check one beat per class by plotting `X[i]`. The R peak should sit at index 90 (`config.WIN_BEFORE`).

## Changing a design choice
- Edit only `config.py` (window, band, classes, AAMI map, record lists). Then rebuild, re-run the tests and **re-run every experiment**, because old results are no longer comparable.
- Each such choice is stated in the report's Methodology chapter. Flag to the user that the report wording must change too.
- Add a test for the new behaviour in `code/tests/test_preprocess.py`.
- Log the change in `docs_and_agents/planning/experiment_log.md`.

## Do not
- Use paced records (102, 104, 107, 217) or the Q class without an explicit user decision.
- Normalise using statistics from the test patients (z-score is per beat, RR is ÷ the record's own mean, so nothing leaks).
- Commit `code/data/`.
