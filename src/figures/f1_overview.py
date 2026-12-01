"""F1. Problem and method overview (labels only, no sentences).
Left. Number of techniques per frequency bin (reports per technique) over the whole TIE matrix, copied from
results/tables/T1_data.csv (src/data/t1_stats.py). Bins below 20 are the rare range.
Right. KR-EASE data flow as in src/models/linear.py fit_krease and registry scoring.

usage. bin/py src/figures/f1_overview.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.figures import style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
t1 = {r["statistic"]: r["value"] for r in csv.DictReader(open(ROOT / "results" / "tables" / "T1_data.csv"))}
BINS = [("[0, 5)", "<5"), ("[5, 20)", "5-19"), ("[20, 100)", "20-99"), ("[100, 500)", "100-499"), ("[500, inf)", ">=500")]
counts = [int(t1[f"techniques with frequency in {k}"]) for k, _ in BINS]
assert sum(counts) == int(t1["techniques (columns)"])

S.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

RARE, KNOW, MODEL = S.SLOTS[1], S.SLOTS[2], S.SLOTS[0]
fig = plt.figure(figsize=(S.LNCS_W, 1.75))
ax0 = fig.add_axes([0.07, 0.30, 0.17, 0.58])
ax = fig.add_axes([0.285, 0.02, 0.715, 0.96])
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")

# left panel. long tail of technique frequency
cols = [RARE, RARE, S.NEUTRAL, S.NEUTRAL, S.NEUTRAL]
ax0.bar(range(len(counts)), counts, width=0.72, color=cols, edgecolor="white", linewidth=0.5)
for i, c in enumerate(counts):
    ax0.text(i, c + 4, str(c), ha="center", va="bottom", fontsize=5.5, color=S.INK2)
ax0.set_xticks(range(len(counts)), [b for _, b in BINS], fontsize=5.5, rotation=35, ha="right",
               rotation_mode="anchor")
ax0.set_ylim(0, max(counts) * 1.3)
ax0.set_ylabel("Techniques", fontsize=6.5)
ax0.set_xlabel("Reports per technique", fontsize=6.5)   # whole matrix, T1
ax0.tick_params(axis="y", labelsize=5.5)
ax0.text(0.5, max(counts) * 1.2, "rare", ha="center", va="center", fontsize=6, color=RARE, fontweight="bold")


def box(x, y, w, h, text, edge, fill="white", size=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0.8, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=S.INK, linespacing=1.3)


def arrow(x0, y0, x1, y1, color=S.INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, mutation_scale=7, shrinkA=0, shrinkB=0))


# inputs
box(0.5, 27, 24, 10, "Training reports\n$X$", S.INK2)
box(0.5, 4, 24, 10, "ATT&CK text,\nhierarchy", KNOW)
box(30, 27, 20, 10, "Co-occurrence\n$G = X^\\top X$", S.INK2)
box(30, 4, 20, 10, "Prior\n$P$", KNOW)
arrow(24.5, 32, 30, 32)
arrow(24.5, 9, 30, 9, KNOW)
# model
box(55, 13, 21, 15, "KR-EASE\nEASE loss\n$+\\,\\mu\\|B-P\\|^2$", MODEL, fill="#eaf2fc")
arrow(50, 30, 55, 25.5)
arrow(50, 11, 55, 15.5, KNOW)
# scoring
box(81, 28.5, 18.5, 9.5, "Observed\ntechniques $x$", S.INK2)
box(81, 15.5, 18.5, 9.5, "$xB$\n$-\\,\\gamma\\,\\log(f+1)$", MODEL)
box(81, 2.5, 18.5, 9.5, "Ranked hidden\ntechniques", RARE)
arrow(90.25, 28.5, 90.25, 25)
arrow(76, 20.25, 81, 20.25, MODEL)
arrow(90.25, 15.5, 90.25, 12)

S.save(fig, "F1_overview")
