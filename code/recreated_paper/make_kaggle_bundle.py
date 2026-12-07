"""Bundle the reproduction for Kaggle: dist/ahmed2023_kaggle/ (code + npz + dataset-metadata.json) and
dist/ahmed2023_kaggle.zip, which the user uploads at kaggle.com -> Datasets -> New Dataset (keep it private).

Usage:
    python make_kaggle_bundle.py [--user <kaggle-username>] [--slug ahmed2023-repro]
Run build_dataset.py first. Nothing is uploaded by this script.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["config.yaml", "build_dataset.py", "add_rr_features.py", "model.py", "train.py", "kaggle_train.ipynb",
         "kaggle_train_ext.ipynb", "kaggle_train_proposed.ipynb", "kaggle_train_p4.ipynb", "kaggle_train_p5.ipynb", "mc_dropout.py", "test_recreated.py", "README.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--slug", default="ahmed2023-repro")
    ap.add_argument("--name", default="ahmed2023_kaggle", help="bundle name, e.g. ahmed2023_ext_kaggle")
    args = ap.parse_args()

    npz = HERE / "data" / "ahmed2023_beats.npz"
    if not npz.exists():
        sys.exit("No data/ahmed2023_beats.npz yet: run build_dataset.py first")
    out = HERE / "dist" / args.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in FILES:
        if (HERE / f).exists():
            shutil.copy(HERE / f, out / f)
    (out / "data").mkdir()
    for f in ("ahmed2023_beats.npz", "ahmed2023_rr.npz", "class_counts.csv", "variant_counts.csv"):
        if (HERE / "data" / f).exists():
            shutil.copy(HERE / "data" / f, out / "data" / f)
    meta = {"title": "Ahmed 2023 1D-CNN reproduction" + (" extensions" if "ext" in args.name else " proposed" if "proposed" in args.name else " P4" if "p4" in args.name else " P5" if "p5" in args.name else ""), "id": f"{args.user}/{args.slug}",
            "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    zip_path = shutil.make_archive(str(HERE / "dist" / args.name), "zip", root_dir=out)
    size = Path(zip_path).stat().st_size / 1e6
    print(f"bundle folder: {out}\nzip ({size:.1f} MB): {zip_path}")
    print("Upload the zip at kaggle.com -> Datasets -> New Dataset (private), then run kaggle_train.ipynb.")


if __name__ == "__main__":
    main()
