"""Shared figure style. TeX Gyre Termes, LNCS text width (12.2 cm), categorical slots 1-5 of the
validated palette used by the log paper (adjacent CVD dE >= 9.1, normal-vision dE >= 19.6).
Slots 2 to 5 are below 3:1 contrast on white, so every series also gets its own marker shape."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT_DIR = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
LNCS_W = 12.2 / 2.54            # inches
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "^", "D", "v"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL = "#8a8984"


def setup():
    for f in ("regular", "bold", "italic", "bolditalic"):
        p = FONT_DIR / f"texgyretermes-{f}.otf"
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "TeX Gyre Termes", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
        "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Termes",
        "mathtext.it": "TeX Gyre Termes:italic", "mathtext.bf": "TeX Gyre Termes:bold",
    })


def save(fig, stem):
    out = Path(__file__).resolve().parents[2] / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", out / f"{stem}.pdf")
