"""Macro-F1 ladder figure for the NITS-format report. Every number is read from metrics.json (no hand-typed values)."""
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
R = ROOT / "code/recreated_paper/results"
OUT = Path(__file__).resolve().parents[1] / "figures"
RUNS = [("Paper reproduction\n(intra-patient)", "results-ahmed/20261206-061930*", "intra"),
        ("A: same model,\nnew patients", "results-ext/20261206-055749*", "inter"),
        ("B: + RR features", "results-ext/20261206-064144*", "inter"),
        ("P1: + template", "results-proposed/*080419*", "inter"),
        ("P2: + neighbour beats", "results-proposed/*084812*", "inter"),
        ("P3: + augmentation\n(proposed model)", "results-proposed/*093304*", "best"),
        ("P4: + epoch chosen on\n4 val. patients", "results-p4/results/*105910*", "inter")]
COL = {"intra": "#257de0", "inter": "#f47230", "best": "#00b894"}
vals = []
for name, g, kind in RUNS:
    m = json.load(open(glob.glob(str(R / g / "metrics.json"))[0]))
    vals.append((name, m["metrics"]["test"]["f1"]["macro"], kind))

fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=200)
y = range(len(vals))[::-1]
ax.barh(list(y), [v for _, v, _ in vals], color=[COL[k] for *_, k in vals], height=0.6, edgecolor="white", linewidth=2)
for yi, (_, v, _) in zip(y, vals):
    ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=9, color="#222")
ax.set_yticks(list(y)); ax.set_yticklabels([n for n, *_ in vals], fontsize=8.5)
ax.set_xlim(0, 1.05); ax.set_xlabel("Test macro F1 (seed 42)")
ax.axvline(0.5, color="#ddd", lw=0.8, zorder=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COL["intra"], label="intra-patient (random beat split)"),
                   Patch(color=COL["inter"], label="inter-patient (DS1 → DS2)"),
                   Patch(color=COL["best"], label="inter-patient, proposed model")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_ladder_macro_f1.png"); print("saved", [(n.replace(chr(10), ' '), round(v, 3)) for n, v, _ in vals])
