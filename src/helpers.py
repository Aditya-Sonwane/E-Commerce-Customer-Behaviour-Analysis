"""Small helper functions shared by the notebook (paths, chart style, a few statistics)."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy import stats

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_CUSTOMERS = ROOT / "data" / "raw" / "customers_simulated.csv"
RAW_ORDERS = ROOT / "data" / "raw" / "orders_simulated.csv"
TRUE_EFFECTS_FILE = ROOT / "data" / "raw" / "true_effects.json"
CLEAN_CUSTOMERS = ROOT / "data" / "processed" / "customers_clean.csv"
CLEAN_ORDERS = ROOT / "data" / "processed" / "orders_clean.csv.gz"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

# ---------------------------------------------------------------- colours
BLUE = "#257de0"     # main colour
ORANGE = "#f47230"   # highlight / attention
GREY = "#b8b8b8"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_orange", [BLUE, "#f2f2f2", ORANGE])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": INK_SOFT,
        "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "text.color": INK, "font.size": 10, "legend.frameon": False,
    })


def save_fig(name):
    """Save the current figure into outputs/figures and show it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()


def save_table(df, name):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / f"{name}.csv")


# ---------------------------------------------------------------- rupee formatting
def inr(v, decimals=2):
    """Format rupees the Indian way: Cr (crore = 1e7), L (lakh = 1e5) or plain."""
    v = float(v)
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.{decimals}f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.{decimals}f} L"
    return f"{sign}₹{a:,.0f}"


def inr_tick(unit="L"):
    """Axis formatter showing rupee values in lakh (L) or crore (Cr)."""
    div = {"L": 1e5, "Cr": 1e7}[unit]
    return FuncFormatter(lambda v, _: f"₹{v / div:,.0f} {unit}" if v else "0")


def hbar(ax, labels, values, label_fmt=None, colors=None, height=0.62):
    """Horizontal bars, first item on top, value label at the end of each bar."""
    labels, values = list(labels), list(values)
    colors = colors if colors is not None else [BLUE] * len(values)
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, color=colors, height=height)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    label_fmt = label_fmt or (lambda v: f"{v:,.0f}")
    top = max(values) if values else 1
    for yi, v in zip(y, values):
        ax.text(v + top * 0.01, yi, label_fmt(v), va="center", fontsize=9, color=INK_SOFT, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0, top * 1.25)
    ax.grid(axis="y", visible=False)
    return ax


# ---------------------------------------------------------------- statistics
def cramers_v(table):
    """Strength of association between two categorical variables (0 = none, 1 = perfect)."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = np.asarray(table).sum()
    k = min(np.asarray(table).shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def cohens_d(a, b):
    """Difference in means in units of the pooled standard deviation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def gini(values):
    """Gini coefficient (0 = everyone equal, 1 = one customer has everything)."""
    x = np.sort(np.asarray(values, float))
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def mape(actual, forecast):
    """Mean absolute percentage error (in %)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(np.abs((actual - forecast) / actual)) * 100)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (controls the chance of any false positive)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
