"""F2. Recall@20 by training-frequency bin (results/tables/E3_<P>_bins.csv from src/eval/e3_bins.py),
one panel per protocol, 95% bootstrap intervals as whiskers.

usage. bin/py src/figures/f2_tail.py [P1 P2]
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.figures import style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# (model, criterion, label) in fixed slot order
SERIES = [("krease_th", "overall", "KR-EASE"), ("lightgcn", "overall", "LightGCN"),
          ("multvae", "overall", "Mult-VAE"), ("ease", "overall", "EASE")]
NAMES = {"P1": "Report split (P1)", "P2": "URL-group split (P2)", "P3": "Tactic order (P3)"}

protos = sys.argv[1:] or ["P1", "P2"]
S.setup()
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, len(protos), figsize=(S.LNCS_W, 2.1), sharey=True)
axes = np.atleast_1d(axes)
for ax, P in zip(axes, protos):
    rows = list(csv.DictReader(open(ROOT / "results" / "tables" / f"E3_{P}_bins.csv")))
    bins = list(dict.fromkeys(r["bin"] for r in rows))
    x = np.arange(len(bins))
    off = np.linspace(-0.24, 0.24, len(SERIES))
    for k, (m, c, lab) in enumerate(SERIES):
        sub = {r["bin"]: r for r in rows if r["model"] == m and r["criterion"] == c}
        y = np.array([float(sub[b]["recall"]) for b in bins])
        lo = np.array([float(sub[b]["lo"]) for b in bins])
        hi = np.array([float(sub[b]["hi"]) for b in bins])
        ax.errorbar(x + off[k], y, yerr=[y - lo, hi - y], fmt=S.MARKERS[k], ms=3.6, color=S.SLOTS[k],
                    mec="white", mew=0.5, elinewidth=0.8, capsize=0, label=lab, zorder=3)
    n = {r["bin"]: float(r["targets_per_seed"]) for r in rows if r["model"] == SERIES[0][0]}
    ax.set_xticks(x, [f"{b}\n({n[b]:.0f})" for b in bins])
    ax.set_title(NAMES.get(P, P), fontsize=8, color=S.INK)
    ax.yaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Recall@20 within bin")
from matplotlib.lines import Line2D  # noqa: E402
# legend shows the marker only (whiskers are the 95% CI, stated in the caption)
h = [Line2D([], [], ls="none", marker=S.MARKERS[k], ms=3.6, color=S.SLOTS[k], mec="white", mew=0.5)
     for k in range(len(SERIES))]
l = [lab for _, _, lab in SERIES]
fig.legend(h, l, ncol=len(SERIES), loc="lower center", bbox_to_anchor=(0.5, 0.97), frameon=False,
           handletextpad=0.3, columnspacing=1.2)
fig.supxlabel("Training frequency of target technique (targets per seed)", fontsize=8, y=0.02)
fig.tight_layout()
S.save(fig, "F2_tail")
