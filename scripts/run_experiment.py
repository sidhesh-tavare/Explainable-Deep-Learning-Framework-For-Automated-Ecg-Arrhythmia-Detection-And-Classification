"""Objective 2: train + evaluate one or more configs.

Usage:
    python scripts/run_experiment.py --config configs/cnn_ds.yaml
    python scripts/run_experiment.py --config configs/*.yaml          # several, in order
    python scripts/run_experiment.py --config configs/cnn_ds.yaml --smoke   # 1 epoch on ~3k beats (CPU check)
    python scripts/run_experiment.py --config configs/cnnlstm_rr_ds.yaml --seed 43
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgxai.data.preprocess import load_dataset  # noqa: E402
from ecgxai.experiment import load_config, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--results-dir")
    args = ap.parse_args()

    paths = [p for pat in args.config for p in (sorted(glob.glob(pat)) or [pat])]
    data = load_dataset()
    for p in paths:
        cfg = load_config(p, {"seed": args.seed, "epochs": args.epochs})
        run(cfg, data=data, smoke=args.smoke, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
