"""F3. Overall versus rare Recall@20 on P1 test folds. KR-EASE (prior th) mu sweep at gamma 0,
gamma sweep at mu 50, EASE with only the popularity penalty (mu 0, gamma sweep), and the tested
baselines (overall criterion) as reference points. Inputs results/tables/E8_P1_sweep.csv
(src/eval/e8_sweep.py) and results/tables/E2_P1.csv (src/eval/aggregate.py).

usage. bin/py src/figures/f3_tradeoff.py [E2 table path]
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.figures import style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
e2 = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "tables" / "E2_P1.csv"
sw = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(ROOT / "results" / "tables" / "E8_P1_sweep.csv"))]
# Pop and TIE WALS have rare recall 0 and R@20 far left. left out of the plot, they stay in table T2
BASE = {"iknn": "ItemKNN", "wmf": "WMF", "bpr": "BPR",
        "multvae": "Mult-VAE", "lightgcn": "LightGCN", "ease": "EASE"}
OFF = {"lightgcn": (-3, 3, "right"), "bpr": (-4, -3, "right")}   # label offsets to avoid overlap
base = [r for r in csv.DictReader(open(e2)) if r["model"] in BASE and r["criterion"] == "overall"]

S.setup()
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(S.LNCS_W * 0.62, 2.9))
curves = [
    ("KR-EASE, $\\mu$ sweep ($\\gamma$=0)", [r for r in sw if r["gamma"] == 0.0], "mu", "$\\mu$"),
    ("EASE + popularity penalty ($\\mu$=0)", [r for r in sw if r["mu"] == 0.0], "gamma", "$\\gamma$"),
    ("KR-EASE, $\\gamma$ sweep ($\\mu$=50)", [r for r in sw if r["mu"] == 50.0], "gamma", "$\\gamma$"),
]
for k, (lab, rows, key, sym) in enumerate(curves):
    rows = sorted(rows, key=lambda r: r[key])
    xs, ys = [r["R@20"] for r in rows], [r["tailR@20<20"] for r in rows]
    ax.plot(xs, ys, color=S.SLOTS[k], lw=1.0, zorder=2)
    ax.plot(xs, ys, S.MARKERS[k], color=S.SLOTS[k], ms=3.6, mec="white", mew=0.5, label=lab, zorder=3)
    if k == 0:   # label a few mu values on the main curve
        for r in rows:
            if r[key] in (0, 50, 200, 1000):
                dx, ha = ((5, "left") if r[key] == 50 else (-4, "right"))
                ax.annotate(f"$\\mu$={r[key]:g}", (r["R@20"], r["tailR@20<20"]), textcoords="offset points",
                            xytext=(dx, -9), ha=ha, fontsize=6, color=S.INK2)
for r in base:
    x, y = float(r["R@20"]), float(r["tailR@20<20"])
    ax.plot(x, y, "x", color=S.NEUTRAL, ms=3.6, mew=0.9, zorder=3)
    dx, dy, ha = OFF.get(r["model"], (3, 2, "left"))
    ax.annotate(BASE[r["model"]], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6, color=S.INK2)
ax.set_xlabel("Recall@20 (all targets)")
ax.set_ylabel("Recall@20 (rare targets, freq. < 20)")
ax.grid(True, color=S.GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, frameon=False, handletextpad=0.3)
fig.tight_layout()
S.save(fig, "F3_tradeoff")
