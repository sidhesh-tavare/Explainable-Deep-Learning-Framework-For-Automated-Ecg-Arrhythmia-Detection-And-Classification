"""Objective 1: download MIT-BIH and build data/processed/mitdb_beats.npz.

Usage:
    python scripts/prepare_data.py            # download if needed, preprocess, print class counts
    python scripts/prepare_data.py --force    # re-download
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgxai import config  # noqa: E402
from ecgxai.data.download import download_mitdb  # noqa: E402
from ecgxai.data.preprocess import build_dataset, class_count_table, save_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download the raw records")
    ap.add_argument("--out", default=str(config.BEATS_NPZ))
    args = ap.parse_args()

    download_mitdb(force=args.force)
    print(f"Preprocessing {len(config.ALL_RECORDS)} records (paced {config.PACED_RECORDS} excluded) ...")
    data = build_dataset()
    path = save_dataset(data, args.out)
    table = class_count_table(data)
    table_path = Path(args.out).with_name("class_counts.csv")
    table.to_csv(table_path)
    print(f"\nSaved {len(data['y']):,} beats to {path}")
    print(f"X {data['X'].shape}  rr {data['rr'].shape}\n")
    print(table.to_string())
    print(f"\nClass-count table saved to {table_path}")


if __name__ == "__main__":
    main()
