"""Shared helpers for Figs 5-6 (STYLE.md)."""
import os
import docx
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'outputs')
TAB = os.path.join(ROOT, "Tables")
PRED = os.path.join(ROOT, "Predictions")
OUT = os.path.dirname(os.path.abspath(__file__))

FONTS = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts', 'cambria_regular.ttf'),
         r"C:\Windows\Fonts\cambriab.ttf", r"C:\Windows\Fonts\cambriai.ttf", r"C:\Windows\Fonts\cambriaz.ttf"]


def setup():
    for f in FONTS:
        fm.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": "Cambria", "font.size": 7,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "legend.frameon": False, "mathtext.fontset": "custom",
        "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
    })


MODEL_COL = {
    "Observed": "#222222", "Seasonal naive": "#CC79A7", "Seasonal mean": "#E69F00",
    "Persistence ranking": "#F0E442", "NB regression": "#8C8C8C", "Ridge": "#A6761D",
    "Random forest": "#66A61E", "XGBoost": "#0072B2", "LightGBM": "#56B4E9",
    "LSTM": "#D55E00", "Transformer": "#882255", "M0": "#444444",
    "XGBoost + climatological env + satellite": "#0072B2",
    "LightGBM + climatological env + satellite": "#56B4E9",
    "XGBoost + climatological env": "#0072B2",
}


def read_docx_table(name, idx=0):
    d = docx.Document(os.path.join(TAB, name + ".docx"))
    rows = [[c.text.strip() for c in r.cells] for r in d.tables[idx].rows]
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for c in df.columns:
        conv = pd.to_numeric(df[c].str.replace(",", "", regex=False), errors="coerce")
        if conv.notna().all():
            df[c] = conv
    return df


def panel_letter(ax, s, x=-0.02, y=1.0, fig=None, **kw):
    """Bold lowercase (a) at top-left, outside the axes (figure-coords offset)."""
    ax.annotate(f"({s})", xy=(0, 1), xycoords="axes fraction", xytext=(x, y),
                textcoords="offset points", fontsize=9, fontweight="bold",
                ha="right", va="bottom", **kw)


def save(fig, stem):
    png = os.path.join(OUT, stem + ".png")
    fig.savefig(png, dpi=600)
    fig.savefig(os.path.join(OUT, stem + ".pdf"))
    # review copy <=1600 px
    from PIL import Image
    im = Image.open(png)
    im.thumbnail((1600, 1600))
    im.convert("RGB").save(os.path.join(OUT, "_review", stem + "_v.jpg"), quality=92)
    print("saved", png, Image.open(png).size)
