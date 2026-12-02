"""New Fig. 5 - Short-horizon (1-3 month) forecasts in the 2025 test year and the
January-August 2026 external period, and the spectral-index ablation.

Sources (Dengue_Research_Outputs):
  Diagnostics/dengue_harmonised_long.txt (Reporting_Status == 'complete')
        -> observed admissions; national = sum over 64 districts            (a-d)
  Predictions/all_forecasts_val_test_external.txt (blocks test, external)
        -> point forecasts p and 90% split-conformal bounds lo/hi, h = 1      (a-d)
        -> WAPE = sum|y - p| / sum y by model x block x h                     (e)
           (checked against Tables/T11a_*.docx and T11b_*.docx to 0.0005)
  Tables/T11f_satellite_ablation_paired_wape.docx
        -> 24 paired differences 'model minus model (climate only)' with
           bootstrap 95% CI                                                   (f)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from fig56_style import setup, read_docx_table, MODEL_COL, save, OUT, ROOT, PRED
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

setup()
os.makedirs(os.path.join(OUT, "_review"), exist_ok=True)

RIDGE_D = "Ridge (dengue only)"
COL = dict(MODEL_COL)
COL[RIDGE_D] = MODEL_COL["Ridge"]
LAB = {"Seasonal naive": "Seasonal naive", "XGBoost": "XGBoost",
       "Transformer": "Transformer", RIDGE_D: "Ridge, past admissions only"}
BAND_COL = {"Transformer": "#882255", RIDGE_D: "#A6761D"}

# ---------------------------------------------------------------- data
obs = pd.read_csv(os.path.join(ROOT, "Diagnostics", "dengue_harmonised_long.txt"), sep="\t",
                  parse_dates=["Date"])
obs = obs[obs.Reporting_Status == "complete"]
pr = pd.read_csv(os.path.join(PRED, "all_forecasts_val_test_external.txt"), sep="\t",
                 parse_dates=["target_date"])
pr = pr[pr.block.isin(["test", "external"])]

# WAPE from the prediction file, checked against T11a/T11b
wape = (pr.assign(ae=(pr.y - pr.p).abs()).groupby(["model", "block", "h"])
        .apply(lambda g: g.ae.sum() / g.y.sum()))
for tab, blk in [("T11a_forecast_performance_test_2025", "test"),
                 ("T11b_forecast_performance_external_2026", "external")]:
    t = read_docx_table(tab)
    for _, r in t.iterrows():
        assert abs(wape[(r.model, blk, int(r.horizon))] - r.WAPE) < 0.0006, (r.model, blk)

# national observed (complete months, all 64 districts reported)
nat = obs.groupby("Date").Dengue_Cases.agg(["sum", "count"])
nat = nat.loc["2024-01-01":"2026-08-01"]
assert (nat["count"] == 64).all()
# predictions' y equals observed
chk = pr[(pr.model == "Seasonal naive") & (pr.h == 1)].groupby("target_date").y.sum()
assert np.allclose(chk.values, nat.loc[chk.index, "sum"].values)

h1 = pr[pr.h == 1]
natf = h1.groupby(["model", "block", "target_date"]).p.sum()

# ablation
ab = read_docx_table("T11f_satellite_ablation_paired_wape")
ab = ab[~ab.comparison.str.startswith("XGBoost (climate only)")].copy()
ab["model"] = ab.comparison.str.split(" minus ").str[0]
assert len(ab) == 24
ab["cls"] = np.where(ab.CI_high < 0, "reduced", np.where(ab.CI_low > 0, "increased", "none"))
counts = ab.cls.value_counts()
# check differences against the WAPE table
for _, r in ab.iterrows():
    d = wape[(r.model, r.block, r.horizon)] - wape[(r.model + " (climate only)", r.block, r.horizon)]
    assert abs(d - r.WAPE_difference) < 0.0011, (r.model, r.block, r.horizon, d)

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(6.85, 8.3))
gsT = fig.add_gridspec(2, 1, left=0.105, right=0.985, top=0.93, bottom=0.505,
                       height_ratios=[1.2, 1.0], hspace=0.42)
axa = fig.add_subplot(gsT[0])
gs1 = gsT[1].subgridspec(1, 3, wspace=0.30)
axd3 = [fig.add_subplot(gs1[i]) for i in range(3)]
axe = fig.add_axes([0.215, 0.075, 0.345, 0.335])
axf = fig.add_axes([0.665, 0.075, 0.32, 0.335])

T0, T1 = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")
E0, E1 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-08-31")
SH = {"test": "#F2F2F2", "external": "#E3EEF6"}


def shade(ax, label=False, ytxt=None):
    ax.axvspan(T0 - pd.Timedelta(days=15), T1 - pd.Timedelta(days=15), color=SH["test"], lw=0, zorder=0)
    ax.axvspan(E0 - pd.Timedelta(days=15), E1 - pd.Timedelta(days=15), color=SH["external"], lw=0, zorder=0)
    if label:
        tr = ax.get_xaxis_transform()
        ax.text(pd.Timestamp("2025-06-16"), ytxt, "Test year 2025", ha="center", va="top",
                transform=tr, fontsize=7, style="italic", color="#444444")
        ax.text(pd.Timestamp("2026-04-16"), ytxt, "External, Jan–Aug 2026", ha="center", va="top",
                transform=tr, fontsize=7, style="italic", color="#2F5F86")


def date_axis(ax, short=False):
    if short:
        t = pd.to_datetime(["2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01"])
        ax.set_xticks(t, ["Jan\n2025", "Jul", "Jan\n2026", "Jul"])
        ax.set_xlim(pd.Timestamp("2024-12-01"), pd.Timestamp("2026-09-15"))
    else:
        t = pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01",
                            "2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01",
                            "2026-01-01", "2026-04-01", "2026-07-01"])
        ax.set_xticks(t, ["Jan\n2024", "Apr", "Jul", "Oct", "Jan\n2025", "Apr", "Jul", "Oct",
                          "Jan\n2026", "Apr", "Jul"])
        ax.set_xlim(pd.Timestamp("2023-12-10"), pd.Timestamp("2026-09-10"))


logfmt = FuncFormatter(lambda v, _: f"{v:,.0f}")

# (a) national
shade(axa, label=True, ytxt=0.99)
axa.plot(nat.index, nat["sum"], color="#222222", lw=1.3, marker="o", ms=2.6, zorder=6)
A_MODELS = [("Seasonal naive", (0, (4, 1.5))), ("XGBoost", "-"), ("Transformer", "-")]
for m, ls in A_MODELS:
    for blk in ["test", "external"]:
        s = natf[(m, blk)]
        axa.plot(s.index, s.values, color=COL[m], lw=1.3, ls=ls, zorder=4)
axa.set_yscale("log")
axa.set_ylim(80, 6e4)
axa.yaxis.set_major_locator(FixedLocator([100, 1000, 10000]))
axa.yaxis.set_major_formatter(logfmt)
axa.yaxis.set_minor_formatter(NullFormatter())
axa.set_ylabel("National admissions\nper month (log scale)")
date_axis(axa)
axa.grid(axis="y", color="#E6E6E6", lw=0.5, which="major")

# (b-d) districts: best 1-month model in each period, with its 90% conformal interval
DIST = ["Dhaka", "Chittagong", "Barguna"]
BEST = {"test": "Transformer", "external": RIDGE_D}
# confirm these are the lowest 1-month WAPE in each period
for blk, m in BEST.items():
    w = wape.xs((blk, 1), level=("block", "h"))
    assert w.idxmin() == m, (blk, w.idxmin())
floor = {}
for ax, d in zip(axd3, DIST):
    shade(ax)
    o = obs[(obs.District == d)].set_index("Date").Dengue_Cases.loc["2025-01-01":"2026-08-01"]
    lows = []
    for blk, m in BEST.items():
        q = h1[(h1.District == d) & (h1.block == blk) & (h1.model == m)].sort_values("target_date")
        ax.fill_between(q.target_date, q.lo, q.hi, color=BAND_COL[m], alpha=0.2, lw=0, zorder=1)
        ax.plot(q.target_date, q.p, color=COL[m], lw=1.3, zorder=4)
        lows.append(q.lo.min())
    ax.plot(o.index, o.values, color="#222222", lw=0, marker="o", ms=2.8, zorder=6)
    ax.set_yscale("log")
    lo_all = min(min(lows), o[o > 0].min())
    ymin = 10 ** np.floor(np.log10(max(lo_all, 1.0)))
    floor[d] = (min(lows), ymin)
    ax.set_ylim(ymin, None)
    ax.yaxis.set_major_formatter(logfmt)
    ax.yaxis.set_minor_formatter(NullFormatter())
    date_axis(ax, short=True)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, which="major")
    ax.text(0.03, 0.98, d, transform=ax.transAxes, ha="left", va="top", fontsize=8,
            fontweight="bold")
axd3[0].set_ylabel("Admissions per month\n(log scale)")

# shared legend for a-d (inside a, upper left where values are low)
BP = lambda m: Patch(facecolor=BAND_COL[m], alpha=0.2, lw=0)
hand = [Line2D([], [], color="#222222", lw=1.3, marker="o", ms=2.8),
        Line2D([], [], color=COL["Seasonal naive"], lw=1.3, ls=(0, (4, 1.5))),
        Line2D([], [], color=COL["XGBoost"], lw=1.3),
        (BP("Transformer"), Line2D([], [], color=COL["Transformer"], lw=1.3)),
        (BP(RIDGE_D), Line2D([], [], color=COL[RIDGE_D], lw=1.3)),
        (Patch(facecolor=SH["test"], edgecolor="#BBBBBB", lw=0.4),
         Patch(facecolor=SH["external"], edgecolor="#BBBBBB", lw=0.4))]
labs = ["Observed (complete months)", "Seasonal naive", "XGBoost",
        "Transformer; shading in (b–d): 90% conformal interval",
        "Ridge, past admissions only (b–d, 2026); shading as above",
        "Background: 2025 test year | Jan–Aug 2026 external period"]
from matplotlib.legend_handler import HandlerTuple
fig.legend(hand, labs, handler_map={hand[-1]: HandlerTuple(ndivide=None, pad=0.0)}, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=2,
           handlelength=2.4, columnspacing=1.6, labelspacing=0.35, fontsize=7)

# (e) WAPE heatmap
ROWS = [("Seasonal naive", "Seasonal naive"), ("Seasonal mean", "Seasonal mean"),
        ("NB regression", "NB regression"), ("NB regression (climate only)", "– CHIRPS + LST only"),
        ("Ridge", "Ridge"), ("Ridge (climate only)", "– CHIRPS + LST only"),
        (RIDGE_D, "– past admissions only"), ("Random forest", "Random forest"),
        ("XGBoost", "XGBoost"), ("XGBoost (climate only)", "– CHIRPS + LST only"),
        ("XGBoost (dengue only)", "– past admissions only"), ("LSTM", "LSTM"),
        ("LSTM (climate only)", "– CHIRPS + LST only"), ("Transformer", "Transformer")]
COLS = [("test", 1), ("test", 2), ("test", 3), ("external", 1), ("external", 2), ("external", 3)]
M = np.array([[wape[(m, b, h)] for b, h in COLS] for m, _ in ROWS])
xs = np.array([0, 1, 2, 3.25, 4.25, 5.25])
norm = LogNorm(vmin=0.35, vmax=3.6)
cmap = plt.get_cmap("YlGnBu")
for i in range(len(ROWS)):
    for j in range(6):
        v = M[i, j]
        c = cmap(norm(v))
        axe.add_patch(Rectangle((xs[j] - 0.5, i - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=0.6))
        dark = norm(v) > 0.62
        axe.text(xs[j], i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                 color="white" if dark else "#222222")
for j in range(6):
    i = int(np.argmin(M[:, j]))
    axe.add_patch(Rectangle((xs[j] - 0.47, i - 0.47), 0.94, 0.94, facecolor="none",
                            edgecolor="#000000", lw=1.3, zorder=5))
axe.set_xlim(-0.5, 5.75); axe.set_ylim(len(ROWS) - 0.5, -0.5)
axe.set_yticks(range(len(ROWS)), [l for _, l in ROWS])
for tl, (m, l) in zip(axe.get_yticklabels(), ROWS):
    if l.startswith("–"):
        tl.set_style("italic"); tl.set_color("#444444")
axe.set_xticks(xs, ["1", "2", "3", "1", "2", "3"])
axe.tick_params(axis="both", length=0)
axe.xaxis.tick_top()
for s in axe.spines.values():
    s.set_visible(False)
axe.text(1, -1.75, "2025 (test)", ha="center", va="bottom", fontsize=7.5)
axe.text(4.25, -1.75, "Jan–Aug 2026", ha="center", va="bottom", fontsize=7.5)
axe.text(2.625, len(ROWS) - 0.1, "Horizon (months ahead); boxed = lowest WAPE in column",
         ha="center", va="top", fontsize=7)
axe.text(2.625, len(ROWS) + 0.75, "Colour: WAPE, log scale", ha="center", va="top",
         fontsize=7, color="#555555")

# (f) paired ablation
FM = ["XGBoost", "Ridge", "NB regression", "LSTM"]
MK = {1: "o", 2: "s", 3: "^"}
XMAX = 1.0
ypos, ylabels = [], []
k = 0.55
heads = []
for m in FM:
    heads.append((m, k - 0.62))
    for blk, bl in [("test", "2025"), ("external", "2026")]:
        yc = k
        ypos.append(yc); ylabels.append(bl)
        for h, off in zip([1, 2, 3], [-0.25, 0, 0.25]):
            r = ab[(ab.model == m) & (ab.block == blk) & (ab.horizon == h)].iloc[0]
            y = yc + off
            filled = r.cls != "none"
            fc = COL[m] if filled else "white"
            if r.CI_low > XMAX:          # entirely off-scale: arrow + value
                axf.annotate("", xy=(XMAX, y), xytext=(XMAX - 0.16, y),
                             arrowprops=dict(arrowstyle="-|>", color=COL[m], lw=1.0,
                                             mutation_scale=7))
                axf.text(XMAX - 0.18, y, f"{h} mo: {r.WAPE_difference:+.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}]",
                         ha="right", va="center", fontsize=6.5, color="#333333")
                continue
            hi = min(r.CI_high, XMAX)
            axf.plot([r.CI_low, hi], [y, y], color=COL[m], lw=1.1, zorder=3,
                     solid_capstyle="butt")
            if r.CI_high > XMAX:
                axf.annotate("", xy=(XMAX, y), xytext=(XMAX - 0.05, y),
                             arrowprops=dict(arrowstyle="-|>", color=COL[m], lw=1.0,
                                             mutation_scale=6))
            axf.plot(r.WAPE_difference, y, marker=MK[h], ms=3.8, mfc=fc, mec=COL[m],
                     mew=0.9, zorder=4, ls="none")
        k += 1
    k += 0.75
axf.axvline(0, color="#555555", lw=0.7, zorder=1)
axf.set_yticks(ypos, ylabels)
axf.set_ylim(max(ypos) + 0.55, -0.35)
for m, yh in heads:
    axf.text(-0.74, yh, m, ha="left", va="center", fontsize=7, fontweight="bold", color=COL[m] if m != "NB regression" else "#666666")
axf.set_xlim(-0.75, XMAX)
axf.set_xticks([-0.6, -0.3, 0, 0.3, 0.6, 0.9])
axf.set_xlabel("ΔWAPE, full minus CHIRPS + LST only\n(95% bootstrap CI)")
axf.grid(axis="x", color="#E6E6E6", lw=0.5); axf.set_axisbelow(True)
axf.tick_params(axis="y", length=0)
axf.text(-0.72, -0.45, "← spectral indices helped", ha="left", va="bottom", fontsize=6.5,
         color="#555555")
axf.text(0.97, -0.45, "hurt →", ha="right", va="bottom", fontsize=6.5, color="#555555")
cn = (f"Reduced WAPE: {counts.get('reduced', 0)}\nIncreased: {counts.get('increased', 0)}\n"
      f"No detectable difference: {counts.get('none', 0)}")
axf.text(0.98, 0.985, cn, transform=axf.transAxes, ha="right", va="top", fontsize=7,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", lw=0.5))
fh = [Line2D([], [], color="#444444", marker=MK[h], ls="none", ms=3.8, mfc="#444444")
      for h in [1, 2, 3]]
fh += [Line2D([], [], color="#444444", marker="o", ls="none", ms=3.8, mfc="white")]
axf.legend(fh, ["1 month", "2 months", "3 months", "open: CI includes 0"],
           loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=6.5, handletextpad=0.2, labelspacing=0.3,
           borderaxespad=0.2, ncol=1)

# panel letters
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
for ax, s in zip([axa] + axd3 + [axe, axf], "abcdef"):
    bb = inv.transform(ax.get_tightbbox(r))
    top = inv.transform((0, ax.get_window_extent(r).y1))[1]
    yy = top + 0.006 if ax not in (axe,) else bb[1][1] - 0.012
    fig.text(max(bb[0][0] - 0.005, 0.004), yy, f"({s})", fontsize=9, fontweight="bold",
             ha="left", va="bottom")

save(fig, "Fig5_short_horizon")

# ---------------------------------------------------------------- record of plotted values
pd.set_option("display.width", 200)
print("national observed + summed h=1 forecasts"); print(
    pd.concat([nat["sum"].rename("observed")] +
              [natf[(m, b)].rename(f"{m}|{b}") for m, _ in A_MODELS for b in ["test", "external"]],
              axis=1).round(0))
print("WAPE matrix"); print(pd.DataFrame(M, index=[m for m, _ in ROWS],
                                         columns=[f"{b}{h}" for b, h in COLS]).round(4))
print("ablation"); print(ab[["model", "block", "horizon", "WAPE_difference", "CI_low", "CI_high", "cls"]])
print(counts)
print("district band floor (min lo, axis floor):", floor)
