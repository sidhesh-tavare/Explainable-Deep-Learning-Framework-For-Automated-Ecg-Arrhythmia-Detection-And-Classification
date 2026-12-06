"""Bundle the code for Kaggle: dist/kaggle_code/ = src/ + configs/ + scripts/ + requirements.txt
(+ the processed npz if --with-data), plus a dataset-metadata.json for the Kaggle CLI.

Usage:
    python scripts/make_kaggle_bundle.py --user <kaggle-username> [--with-data]
    kaggle datasets create  -p dist/kaggle_code --dir-mode zip      # first time
    kaggle datasets version -p dist/kaggle_code --dir-mode zip -m "update code"   # later
Without the Kaggle CLI: zip dist/kaggle_code and upload it at kaggle.com/datasets -> New Dataset.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecgxai import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--slug", default="ecgxai-code")
    ap.add_argument("--with-data", action="store_true", help="include data/processed/mitdb_beats.npz")
    args = ap.parse_args()

    out = ROOT / "dist" / "kaggle_code"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for d in ("src", "configs", "scripts"):
        shutil.copytree(ROOT / d, out / d, ignore=ignore)
    shutil.copy(ROOT / "requirements.txt", out)
    if args.with_data:
        if not config.BEATS_NPZ.exists():
            sys.exit("No npz yet: run scripts/prepare_data.py first")
        shutil.copy(config.BEATS_NPZ, out / "mitdb_beats.npz")
    meta = {"title": "ECG XAI FYP code", "id": f"{args.user}/{args.slug}",
            "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Bundle ready in {out}")
    print("Next: kaggle datasets create -p dist/kaggle_code --dir-mode zip   (or version -m '...')")


if __name__ == "__main__":
    main()
