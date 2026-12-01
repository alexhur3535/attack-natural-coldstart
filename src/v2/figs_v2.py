"""v2 figures from the test seeds 20-24 (after the freeze). Style of src/figures/style.py (TeX Gyre Termes, LNCS
text width, validated categorical slots with a marker per series because slots 3-5 are below 3:1 on white).

  F1_v2_cold     (a) cold-only Recall@10 by protocol for six models (AlphaRec-style is the post hoc freeze_v2b addition) with 95% bootstrap intervals and the random
                 level, (b) pre-registered F2 differences (+prop minus base) with 95% intervals
  F2_v2_shapley  KD5 relation Shapley values for cold-only Recall@10, P6 against P5 (mean over two models and five
                 seeds, dots are the single model-seed values)

usage. bin/py src/v2/figs_v2.py  -> results/v2/figures/{F1_v2_cold,F2_v2_shapley}.{pdf,png}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.figures import style as S  # noqa: E402

T = ROOT / "results" / "v2" / "tables"
OUT = ROOT / "results" / "v2" / "figures"
ATTR = ROOT / "results" / "v2" / "test_attrib"
PROTOS = ["P4", "P6", "P5"]
XLAB = {"P4": "P4\nrandom", "P6": "P6\nmatched", "P5": "P5\nnew"}
RANDOM = {"P4": 0.1688, "P6": 0.1266, "P5": 0.1266}
MODELS = [("content_nnls", "Content only"), ("rp3b_kall", "RP3$\\beta$-K"), ("kplae_uni", "KP-LAE"),
          ("krease_th", "KR-EASE"), ("route", "Route"), ("alpharec", "AlphaRec-style$^\\dagger$")]
# slot 6 (green) of the reference palette for the post hoc AlphaRec-style line. The six slots pass the validator in
# adjacent order (worst CVD dE 9.1, normal 19.6, same as the five), each series also has its own marker
SLOTS = list(S.SLOTS) + ["#008300"]
MARKERS = list(S.MARKERS) + ["h"]
PAIRS = [("kplae_uni", "KP-LAE"), ("krease_th", "KR-EASE"), ("rp3b_kall", "RP3$\\beta$-K")]
RELS = [("txt", "Description (TF-IDF)"), ("emb", "Description (bge-m3)"), ("mit", "Mitigation"),
        ("dc", "Data component"), ("tac", "Tactic"), ("hier", "Hierarchy")]


def row(proto, model, crit):
    for r in csv.DictReader(open(T / f"main_{proto}.csv")):
        if r["model"] == model and r["criterion"] == crit:
            return r
    raise KeyError((proto, model, crit))


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / f"{stem}.pdf")


def fig_cold(plt):
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.LNCS_W, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]})
    k = "coldonly_R@10"
    off = np.linspace(-0.16, 0.16, len(MODELS))
    for i, (m, lab) in enumerate(MODELS):
        ys, lo, hi = [], [], []
        for p in PROTOS:
            r = row(p, m, "cold")
            ys.append(float(r[k]))
            lo.append(float(r[k]) - float(r[k + "_lo"]))
            hi.append(float(r[k + "_hi"]) - float(r[k]))
        xs = np.arange(len(PROTOS)) + off[i]
        a.plot(xs, ys, color=SLOTS[i], lw=0.9, zorder=2)
        a.errorbar(xs, ys, yerr=[lo, hi], fmt=MARKERS[i], color=SLOTS[i], ms=3.4, mec="white", mew=0.4,
                   elinewidth=0.7, capsize=0, label=lab, zorder=3)
    for j, p in enumerate(PROTOS):
        a.hlines(RANDOM[p], j - 0.3, j + 0.3, colors=S.NEUTRAL, linestyles=(0, (2, 1.5)), lw=0.8, zorder=1)
    a.annotate("random", (2.3, RANDOM["P5"]), xytext=(2, -1), textcoords="offset points", fontsize=6,
               color=S.INK2, va="center", ha="left")
    a.set_xticks(range(len(PROTOS)), [XLAB[p] for p in PROTOS])
    a.set_xlim(-0.45, 2.75)
    a.set_ylim(0.08, 0.6)
    a.set_ylabel("Cold-only Recall@10")
    a.grid(True, axis="y", color=S.GRID, lw=0.5)
    a.set_axisbelow(True)
    a.set_title("(a) transfer to cold techniques", fontsize=8, loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False, handletextpad=0.2,
             columnspacing=0.8)

    fam = [r for r in csv.DictReader(open(T / "families.csv")) if r["family"] == "F2_transfer"]
    slot = {m: i for i, (m, _) in enumerate(MODELS)}     # same colour and marker per model as panel (a)
    y, ticks, labs = 0, [], []
    for j, p in enumerate(PROTOS):
        for m, lab in PAIRS:
            r = next(x for x in fam if x["protocol"] == p and x["b"] == m)
            d, lo, hi, q = (float(r[c]) for c in ("diff", "lo", "hi", "p_holm"))
            sig = q < 0.05
            c = SLOTS[slot[m]]
            b.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt=MARKERS[slot[m]], color=c, ms=3.6,
                       mfc=c if sig else "white", mec=c, mew=0.8, elinewidth=0.8, capsize=0, zorder=3)
            ticks.append(y)
            labs.append(f"{p}  {lab}")
            y -= 1
        y -= 0.6
    b.axvline(0, color=S.INK2, lw=0.6, zorder=1)
    b.set_yticks(ticks, labs)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("$\\Delta$ cold-only Recall@10, +prop minus base")
    b.grid(True, axis="x", color=S.GRID, lw=0.5)
    b.set_axisbelow(True)
    b.set_title("(b) two-hop propagation (F2)", fontsize=8, loc="left")
    b.annotate("filled = Holm $p$ < 0.05", (0.98, 0.02), xycoords="axes fraction", ha="right", va="bottom",
               fontsize=6, color=S.INK2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "F1_v2_cold")


def fig_shapley(plt):
    vals = {p: {r: [] for r, _ in RELS} for p in ("P6", "P5")}
    for f in sorted(ATTR.glob("*_cold.json")):
        o = json.loads(f.read_text())
        if o["protocol"] in vals:
            for r, _ in RELS:
                vals[o["protocol"]][r].append(o["shapley"]["coldonly_R@10"][r])
    fig, ax = plt.subplots(figsize=(S.LNCS_W * 0.62, 2.3))
    h = 0.36
    for i, (p, lab) in enumerate((("P6", "P6 frequency-matched cold"), ("P5", "P5 techniques new since 2022"))):
        for j, (r, _) in enumerate(RELS):
            v = np.array(vals[p][r])
            yy = j + (i - 0.5) * h
            ax.barh(yy, v.mean(), height=h * 0.9, color=SLOTS[i], label=lab if j == 0 else None, zorder=2)
            ax.plot(v, np.full(len(v), yy), "|", color=S.INK2, ms=3.5, mew=0.5, zorder=3)
    ax.axvline(0, color=S.INK2, lw=0.6, zorder=1)
    ax.set_yticks(range(len(RELS)), [lab for _, lab in RELS])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Shapley value for cold-only Recall@10")
    ax.grid(True, axis="x", color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, handlelength=1.0,
              columnspacing=1.0)
    fig.tight_layout()
    save(fig, "F2_v2_shapley")


if __name__ == "__main__":
    S.setup()
    import matplotlib.pyplot as plt  # noqa: E402
    fig_cold(plt)
    fig_shapley(plt)
