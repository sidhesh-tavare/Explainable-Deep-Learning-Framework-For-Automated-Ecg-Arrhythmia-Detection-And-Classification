"""Write a multi-page PDF that shows every preprocessing step (Objective 1).

Usage:
    python scripts/make_preprocessing_pdf.py                       # -> data/preprocessing_demo.pdf
    python scripts/make_preprocessing_pdf.py --out report_and_ppt_filled/figures/preproc.pdf --png
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from ecgxai import config  # noqa: E402
from ecgxai.data.preprocess import load_dataset  # noqa: E402
from ecgxai.viz.preprocessing_figs import ALL_FIGURES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.DATA_DIR / "preprocessing_demo.pdf"))
    ap.add_argument("--png", action="store_true", help="also save each page as a PNG next to the PDF")
    args = ap.parse_args()

    data = load_dataset()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for i, (title, fn) in enumerate(ALL_FIGURES, start=1):
            needs_data = fn.__code__.co_varnames[:1] == ("data",)
            fig = fn(data) if needs_data else fn()
            pdf.savefig(fig)
            if args.png:
                fig.savefig(out.with_name(f"{out.stem}_{i:02d}_{title.lower().replace(' ', '_').replace('/', '')}.png"),
                            dpi=150)
            plt.close(fig)
            print(f"  page {i}: {title}")
        meta = pdf.infodict()
        meta["Title"] = "ECG XAI FYP - preprocessing demo (Objective 1)"
        meta["Author"] = "Sidhesh Mahesh Tavare, Nikhil Kumar Singh"
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
