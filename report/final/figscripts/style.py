"""Shared figure style for the final paper.

Every figure script imports from here, so colors, fonts and export settings are identical across
figures. Figures are saved as vector PDF (used by LaTeX) and a 200-dpi PNG preview, cropped to an
exact width in inches so that text prints at its set size when included at \\linewidth (6.5 in) or
at a fixed fraction of it.
"""
import json
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE.parent / "figures"

WIDE, NARROW = 6.5, 3.2  # inches: full text width; about half of it

# One color per concept, used consistently in every figure.
C = {
    # models / modes
    "gemma": "#199e70", "qwen_nt": "#3b3b98", "qwen_t": "#b8429a", "llama": "#c98a00",
    # conditions
    "debate": "#2a78d6", "peer": "#2a78d6", "alone": "#eb6834", "reconsideration": "#eb6834",
    "independent": "#199e70", "structured": "#b8429a",
    # neutrals
    "neutral": "#898781", "light": "#c9c7bd", "ink": "#0b0b0b", "ink2": "#52514e",
    "grid": "#e1e0d9", "axis": "#c3c2b7",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": C["axis"], "axes.linewidth": 0.8, "axes.labelcolor": C["ink"],
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "xtick.major.size": 3, "ytick.major.size": 3,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 5,
    "hatch.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(name):
    return json.loads((DATA / name).read_text())


def load_csv(name):
    return list(csv.DictReader((DATA / name).open()))


def tint(hex_color, amount):
    """Mix a color with white (amount = share of white)."""
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def save(fig, name, width=WIDE):
    """Save PDF + PNG, cropped to exactly `width` inches so fonts print at their set size."""
    OUT.mkdir(exist_ok=True)
    pad = 0.03
    for _ in range(8):
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        miss = width - (bb.width + 2 * pad)
        if abs(miss) < 0.005:
            break
        fig.set_size_inches(fig.get_figwidth() + miss, fig.get_figheight())
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    crop = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches=crop, metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches=crop, dpi=200)
    plt.close(fig)
    print("wrote", name)


def ygrid(ax):
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def err(d, scale=1.0):
    """(mean, yerr) for a {'mean','lo','hi'} dict, optionally scaled (e.g. 100 for percent)."""
    m = d["mean"] * scale
    return m, [[m - d["lo"] * scale], [d["hi"] * scale - m]]


def panel_label(ax, text, x=-0.02, y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")
