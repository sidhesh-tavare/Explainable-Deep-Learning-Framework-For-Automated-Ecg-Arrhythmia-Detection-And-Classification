---
name: kaggle-run
description: Move ECG XAI FYP training to a Kaggle GPU (T4) and bring results back - bundle code/{src,configs,scripts} (+ processed npz) as a Kaggle dataset, run code/kaggle/train_on_kaggle.ipynb, download results.zip and merge it into code/results/. Use when local CPU training is too slow (e.g. many seeds, bigger models, SHAP on many beats).
---

# Run on Kaggle

## 1. Bundle
```bash
./.venv/Scripts/python code/scripts/make_kaggle_bundle.py --user <kaggle-username> --with-data
```
This creates `code/dist/kaggle_code/` with src, configs, scripts, requirements and `mitdb_beats.npz` (~95 MB), plus `dataset-metadata.json`.
Without `--with-data` the notebook downloads MIT-BIH and preprocesses it itself (needs Internet on).

## 2. Upload
- With the Kaggle CLI (`pip install kaggle`, token in `~/.kaggle/kaggle.json`; ask the user, never create credentials):
  `kaggle datasets create -p code/dist/kaggle_code --dir-mode zip` (first time), or
  `kaggle datasets version -p code/dist/kaggle_code --dir-mode zip -m "<what changed>"` (later).
- Without the CLI: ask the user to zip `code/dist/kaggle_code` and upload it on kaggle.com → Datasets → New Dataset (name `ecgxai-code`).
Uploading publishes to an external service. Confirm with the user first, and keep the dataset **private**.

## 3. Run
The user opens a new Kaggle notebook and imports `code/kaggle/train_on_kaggle.ipynb`.
- Settings: Accelerator **GPU T4 x1**, Internet **On**.
- Add Input → `ecgxai-code`.
- Edit `CONFIGS` and `SEEDS` in cell 5 if needed, then Run All.

The notebook copies the code to `/kaggle/working/fyp`, sets the `ECGXAI_*` env vars, runs the configs and zips the bundle's `results/` → `/kaggle/working/results.zip`.

## 4. Bring results back
1. The user downloads `results.zip` to the project root.
2. Unzip it **without overwriting** the local `code/results/experiments.csv`. Kaggle produces its own CSV, so merge the rows:
   ```python
   import pandas as pd; a = pd.read_csv('code/results/experiments.csv'); b = pd.read_csv('kaggle_results/results/experiments.csv')
   pd.concat([a, b]).drop_duplicates('run_id').to_csv('code/results/experiments.csv', index=False)
   ```
   Then copy `kaggle_results/results/runs/*` into `code/results/runs/`.
3. Add `notes` such as "Kaggle T4" if the hardware matters, then use the `log-experiment` skill.

## Gotchas
- Kaggle's preinstalled TF version may differ from local 2.20. Record `tf.__version__` (printed in cell 3) in the log.
- `/kaggle/input` is read-only. All outputs must go under `/kaggle/working`. The notebook handles this through the env vars.
- Sessions time out (~12 h GPU). Run the configs in batches if many seeds are needed.
