"""Fig. 3 - Distributed-lag associations of Model 5 (rainfall, LST, NDVI, NDWI).

Every plotted number is read from
  Tables/T06_dlnm_lag_response_estimates.docx
(lag-specific and cumulative 0-4 RR, P90 and P10 vs median, cluster-robust 95% CI).
Nothing is interpolated or smoothed: markers sit at the five integer lags and the
connecting segments/bands only join the tabulated values.
Run:  python -I make_fig3.py
"""
import os
import docx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'outputs', 'Tables')

# ---------------------------------------------------------------- style
for f in [os.path.join(HERE, "..", "fonts", "cambria_regular.ttf"),
          r"C:\Windows\Fonts\cambriab.ttf", r"C:\Windows\Fonts\cambriai.ttf",
          r"C:\Windows\Fonts\cambriaz.ttf"]:
    fm.fontManager.addfont(os.path.normpath(f))
plt.rcParams.update({
    "font.family": "Cambria", "font.size": 7, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
})
COL = {"Rainfall": "#0072B2", "LST": "#D55E00", "NDVI": "#009E73", "NDWI": "#56B4E9"}


def read_docx_table(name):
    d = docx.Document(os.path.join(TAB, name + ".docx"))
    rows = [[c.text.strip() for c in r.cells] for r in d.tables[0].rows]
    return pd.DataFrame(rows[1:], columns=rows[0])


def lighten(hex_, f):
    c = np.array(matplotlib.colors.to_rgb(hex_))
    return tuple(c + (1 - c) * f)


t = read_docx_table("T06_dlnm_lag_response_estimates")
for c in ["x", "RR", "CI_low", "CI_high"]:
    t[c] = t[c].str.replace(",", "").astype(float)

UNITS = {"Rainfall": ("mm", "{:.0f}"), "LST": ("\u00b0C", "{:.1f}"),
         "NDVI": ("", "{:.2f}"), "NDWI": ("", "{:.2f}")}
TITLE = {"Rainfall": "Rainfall", "LST": "Land surface temperature (LST)",
         "NDVI": "NDVI", "NDWI": "NDWI"}


def fmt_val(v, ex):
    u, f = UNITS[ex]
    s = f.format(v).replace("-", "\u2212")
    return s + (" " + u if u else "")


def fmt_rr(r):
    return f"{r.RR:.2f} ({r.CI_low:.2f}\u2013{r.CI_high:.2f})"


fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.35), sharex=True, sharey=True)
fig.subplots_adjust(left=0.085, right=0.985, top=0.862, bottom=0.085, wspace=0.12, hspace=0.42)

YT = [0.25, 0.5, 1, 2, 4]
for ax, ex, letter in zip(axes.flat, ["Rainfall", "LST", "NDVI", "NDWI"], "abcd"):
    c90 = COL[ex]
    c10 = lighten(COL[ex], 0.45)
    sub = t[t.exposure == ex]
    xvals = {}
    for con, col, ls, mk, mfc, alpha, dx in [
            ("P10 vs median", c10, (0, (4, 2)), "o", "white", 0.13, 0.0),
            ("P90 vs median", c90, "-", "o", c90, 0.22, 0.0)]:
        s = sub[(sub.contrast == con) & (sub.lag != "cumulative 0-4")].copy()
        s["lag"] = s["lag"].astype(int)
        s = s.sort_values("lag")
        xvals[con] = s.x.iloc[0]
        lg = s.lag.values + dx
        ax.fill_between(lg, s.CI_low, s.CI_high, color=col, alpha=alpha, lw=0, zorder=1)
        if con == "P10 vs median":
            ax.plot(lg, s.CI_low, color=col, lw=0.5, ls=(0, (2, 1.5)), zorder=1.5)
            ax.plot(lg, s.CI_high, color=col, lw=0.5, ls=(0, (2, 1.5)), zorder=1.5)
        ax.plot(lg, s.RR, color=col, lw=1.4, ls=ls, marker=mk, ms=3.6, mfc=mfc,
                mec=col, mew=1.0, zorder=3)
    ax.axhline(1, color="#222222", lw=0.6, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 5.2)
    ax.yaxis.set_major_locator(FixedLocator(YT))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in YT]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(range(5))
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelbottom=True, labelleft=True)
    # title line with the percentile values
    ax.set_title(f"{TITLE[ex]}", loc="left", fontsize=8, fontweight="bold", pad=13)
    ax.text(0, 1.035, f"90th pct. {fmt_val(xvals['P90 vs median'], ex)};  "
                      f"10th pct. {fmt_val(xvals['P10 vs median'], ex)}",
            transform=ax.transAxes, fontsize=7, color="#555555", va="bottom", ha="left")
    ax.text(-0.13, 1.17, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")
    # cumulative annotation
    cum = sub[sub.lag == "cumulative 0-4"].set_index("contrast")
    ann_loc = {"Rainfall": (0.98, 0.97, "right", "top"), "LST": (0.98, 0.04, "right", "bottom"),
               "NDVI": (0.98, 0.04, "right", "bottom"), "NDWI": (0.98, 0.97, "right", "top")}[ex]
    xx, yy, ha, va = ann_loc
    txt = ("Cumulative RR, lags 0\u20134\n"
           f"90th: {fmt_rr(cum.loc['P90 vs median'])}\n"
           f"10th: {fmt_rr(cum.loc['P10 vs median'])}")
    ax.text(xx, yy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=7,
            linespacing=1.25, zorder=5,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#BBBBBB", lw=0.5, alpha=0.92))
    if letter in "cd":
        ax.set_xlabel("Lag (months)")
    if letter in "ac":
        ax.set_ylabel("Rate ratio vs median (log scale)")

handles = [Line2D([], [], color="#444444", lw=1.4, marker="o", ms=3.6, label="90th vs 50th percentile"),
           Line2D([], [], color="#A0A0A0", lw=1.4, ls=(0, (4, 2)), marker="o", ms=3.6, mfc="white",
                  mec="#A0A0A0", label="10th vs 50th percentile"),
           Patch(fc="#444444", alpha=0.22, lw=0, label="95% CI (cluster-robust)"),
           Line2D([], [], color="#222222", lw=0.6, label="RR = 1")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.53, 1.0), handlelength=2.6, columnspacing=1.6)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"Fig3_lag_associations.{ext}"), dpi=600)
print("saved")
