"""results/experiments.csv -> results/RESULTS.md (report-ready tables).

Intra-patient and inter-patient results are always in separate tables.
If a config was run with several seeds, mean +- sd is shown.

Usage:
    python scripts/summarise_results.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgxai import config  # noqa: E402

CLASSES = config.CLASSES


def fmt(series):
    s = series.astype(float) * 100
    return f"{s.mean():.2f}" if len(s) == 1 else f"{s.mean():.2f} ± {s.std(ddof=1):.2f}"


def table(df):
    cols = ["test_acc", "test_macro_f1"] + [f"F1_{c}" for c in CLASSES] + [f"R_{c}" for c in ("S", "F")]
    head = ["Model (config)", "Seeds", "Params", "Acc", "Macro F1"] + [f"F1 {c}" for c in CLASSES] + ["Rec S", "Rec F"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, g in df.groupby("name", sort=False):
        lines.append("| " + " | ".join([name, str(len(g)), f"{int(g['params'].iloc[0]):,}"] +
                                       [fmt(g[c]) for c in cols]) + " |")
    return "\n".join(lines)


def main():
    path = config.RESULTS_DIR / "experiments.csv"
    if not path.exists():
        sys.exit(f"{path} not found; run scripts/run_experiment.py first")
    df = pd.read_csv(path)
    if "version" not in df:
        df["version"] = "v0"
    df["version"] = df["version"].fillna("v0")
    out = [f"# Results (auto-generated {date.today()}, from results/experiments.csv)", "",
           "All values in %, on the TEST set. Macro F1 is the headline metric. "
           "Never compare an intra-patient number with an inter-patient one, "
           "or numbers from different pipeline versions (see src/ecgxai/experiment.py PIPELINE_VERSION).", ""]
    versions = sorted(df["version"].unique(), reverse=True)
    for v in versions:
        dv = df[df["version"] == v]
        tag = "current" if v == versions[0] else "superseded"
        for protocol, title in (("inter-patient", "Inter-patient: train DS1, test DS2 (main result)"),
                                ("intra-patient", "Intra-patient: random 80/20 beat split (optimistic)")):
            sub = dv[dv["protocol"] == protocol]
            if len(sub):
                out += [f"## [{v}, {tag}] {title}", "", table(sub), ""]
    out += ["## All runs", "", "| run_id | protocol | test macro F1 | best epoch | notes |", "|---|---|---|---|---|"]
    out += [f"| {r.run_id} | {r.protocol} | {100 * r.test_macro_f1:.2f} | {r.best_epoch} | "
            f"{'' if pd.isna(r.notes) else r.notes} |" for r in df.itertuples()]
    (config.RESULTS_DIR / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
