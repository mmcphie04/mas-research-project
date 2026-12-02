"""Shared figure style for the final report."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE.parent / "figures"

C = {"gemma": "#199e70", "qwen_nt": "#3b3b98", "qwen_t": "#b8429a", "peer": "#2a78d6", "alone": "#eb6834",
     "neutral": "#898781", "light": "#c9c7bd", "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e1e0d9",
     "axis": "#c3c2b7"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.2,
    "axes.edgecolor": C["axis"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
    "axes.labelcolor": C["ink"], "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "legend.frameon": False, "font.family": "DejaVu Sans",
})


def load(name):
    return json.load(open(DATA / name))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def ygrid(ax):
    ax.grid(axis="y", color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)


def err(d, scale=1.0):
    m = d["mean"] * scale
    return m, [[m - d["lo"] * scale], [d["hi"] * scale - m]]
