"""Vertical flowchart of the processing pipeline (replaces the mermaid block for Word)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_flowchart.png"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#555555"
steps = [("48 MIT-BIH records, lead II, 360 Hz", BLUE), ("z-score each record", BLUE), ("XQRS R-peak detection", BLUE),
         ("180-sample window around each R peak", BLUE), ("Exactly one annotation in window?\n(no: drop beat)", GREY),
         ("AAMI label N / S / V / F", BLUE), ("5 RR features per beat", ORANGE),
         ("Split: intra (random 75/25)  or  inter (DS1 train / DS2 test)", ORANGE),
         ("Channels: beat, beat - template, previous, next", ORANGE),
         ("1D-CNN of the base paper (+ RR branch)", BLUE),
         ("Train 500 epochs, class weights,\naugmentation in training only", ORANGE),
         ("Evaluate final weights once on the test set", BLUE)]
fig, ax = plt.subplots(figsize=(5.6, 8.4), dpi=200)
ax.set_xlim(0, 10); ax.set_ylim(-0.5, len(steps) * 1.0 + 0.1); ax.axis("off")
H, W = 0.62, 8.6
for i, (txt, col) in enumerate(steps):
    y = len(steps) - i - 0.5
    ax.add_patch(FancyBboxPatch((5 - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=col, lw=1.6))
    ax.text(5, y, txt, ha="center", va="center", fontsize=8.5, family="serif")
    if i < len(steps) - 1:
        ax.annotate("", xy=(5, y - 1 + H / 2), xytext=(5, y - H / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=1))
ax.text(0.5, 0.005, "blue: base paper   orange: our extensions   grey: decision", fontsize=7.5, color="#333", ha="center",
        transform=ax.transAxes)
fig.tight_layout(); fig.savefig(OUT); print("saved", OUT)
