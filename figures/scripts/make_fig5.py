"""Fig. 5 - Rolling-origin validation of district forecasts (18 origins, Mar 2024 - Aug 2025).

Sources (Dengue_Research_Outputs/Tables):
  (a) T09_rolling_origin_accuracy_by_horizon_band.docx  -> WAPE by model x horizon band
  (b) T09d_hotspot_accuracy_by_origin.docx (definition 'A rank top-quartile') -> F1 per origin
      T09c_hotspot_identification_accuracy.docx -> mean F1 (checked equal to mean of T09d)
  (c) T09d_hotspot_accuracy_by_origin.docx -> F1 by origin (baselines + range of learned models)
  (d) T09b_prediction_interval_coverage_width.docx -> empirical coverage of 90% intervals
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from fig56_style import setup, read_docx_table, MODEL_COL, panel_letter, save, OUT
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
PE = [pe.Stroke(linewidth=1.9, foreground="#555555"), pe.Normal()]
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

setup()
os.makedirs(os.path.join(OUT, "_review"), exist_ok=True)

XGB_ENV = "XGBoost + climatological env + satellite"
LGB_ENV = "LightGBM + climatological env + satellite"
# the eight forecasting models reported in Table 2, Panel B
MODELS = ["Seasonal naive", "Seasonal mean", "NB regression", "Random forest",
          "XGBoost", "LightGBM", XGB_ENV, LGB_ENV]
LABEL = {XGB_ENV: "XGBoost + clim. env.", LGB_ENV: "LightGBM + clim. env.",
         "Persistence ranking": "Persistence ranking"}
lab = lambda m: LABEL.get(m, m)
LS = {XGB_ENV: (0, (3, 1.6)), LGB_ENV: (0, (3, 1.6))}
MK = {"Seasonal naive": "o", "Seasonal mean": "s", "NB regression": "v", "Random forest": "^",
      "XGBoost": "D", "LightGBM": "D", XGB_ENV: "D", LGB_ENV: "D", "Persistence ranking": "o"}
EDGE = lambda m: "#555555" if m == "Persistence ranking" else MODEL_COL[m]
BANDS = ["h1-4", "h5-8", "h9-12", "h13-16"]
BANDLAB = ["1–4", "5–8", "9–12", "13–16"]

# ---------------------------------------------------------------- data
wape = read_docx_table("T09_rolling_origin_accuracy_by_horizon_band")
cov = read_docx_table("T09b_prediction_interval_coverage_width")
hs = read_docx_table("T09c_hotspot_identification_accuracy")
hso = read_docx_table("T09d_hotspot_accuracy_by_origin")
hs = hs[hs.definition == "A rank top-quartile"].set_index("model")
hso = hso[hso.definition == "A rank top-quartile"].copy()

origins = sorted(hso.origin.unique())
assert len(origins) == 18 and origins == list(range(origins[0], origins[0] + 18))
# 18 consecutive monthly origins = March 2024 ... August 2025 (Methods / Table S15)
odate = dict(zip(origins, pd.date_range("2024-03-01", periods=18, freq="MS")))
hso["date"] = hso.origin.map(odate)
# consistency: T09c F1 is the mean over origins of T09d
chk = hso.groupby("model").F1.mean()
assert np.allclose(chk.reindex(hs.index), hs.F1, atol=0.002), (chk, hs.F1)

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(6.85, 5.75))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.945, top=0.955, bottom=0.175,
                      wspace=0.42, hspace=0.42, width_ratios=[1, 1.08])
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 0]); axd = fig.add_subplot(gs[1, 1])
xb = np.arange(4)

# (a) WAPE by horizon band (log axis, no capping)
for m in MODELS:
    v = wape[wape.model == m].set_index("band").WAPE.reindex(BANDS).values
    axa.plot(xb, v, color=MODEL_COL[m], ls=LS.get(m, "-"), lw=1.3, marker=MK[m], ms=3.6,
             mfc="white" if m in LS else MODEL_COL[m], mec=MODEL_COL[m], mew=0.9,
             zorder=4 if m.startswith("Seasonal") else 3)
axa.set_yscale("log")
axa.set_ylim(0.4, 40)
yt = [0.5, 1, 2, 5, 10, 20]
axa.yaxis.set_major_locator(FixedLocator(yt))
axa.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
axa.yaxis.set_minor_formatter(NullFormatter())
axa.axhline(1, color="#777777", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
axa.text(-0.2, 1.06, "WAPE = 1", fontsize=6.5, color="#555555", ha="left", va="bottom")
axa.set_xticks(xb, BANDLAB); axa.set_xlim(-0.25, 3.25)
axa.set_xlabel("Forecast horizon (months ahead)")
axa.set_ylabel("WAPE (log scale)")
axa.grid(axis="y", color="#E6E6E6", lw=0.5, which="major"); axa.set_axisbelow(True)

# (b) Hotspot F1 across 18 origins (dots) and mean (bar tick + value)
bmods = MODELS + ["Persistence ranking"]
order = hs.loc[bmods].F1.sort_values(ascending=True).index.tolist()  # best at top
rng = np.random.default_rng(1)
for i, m in enumerate(order):
    f = hso[hso.model == m].F1.values
    # spread tied values symmetrically (F1 takes multiples of 1/16)
    yj = np.zeros_like(f)
    for val in np.unique(f):
        idx = np.where(f == val)[0]
        k = len(idx)
        yj[idx] = (np.arange(k) - (k - 1) / 2) * 0.085
    yj = np.clip(yj, -0.36, 0.36)
    axb.scatter(f, i + yj, s=6, color=MODEL_COL[m], edgecolor=EDGE(m), lw=0.35,
                alpha=1, zorder=3)
    mu = hs.loc[m, "F1"]
    axb.plot([mu, mu], [i - 0.4, i + 0.4], color="#222222", lw=1.4, zorder=4,
             solid_capstyle="butt")
    axb.text(1.005, i, f"{mu:.3f}", va="center", ha="left", fontsize=7, color="#222222",
             transform=axb.get_yaxis_transform())
axb.set_yticks(range(len(order)), [lab(m) for m in order])
axb.set_xlim(0.40, 1.0); axb.set_ylim(-0.6, len(order) - 0.4)
axb.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axb.set_xlabel("Top-quartile hotspot F1 (per origin)")
axb.grid(axis="x", color="#E6E6E6", lw=0.5); axb.set_axisbelow(True)
axb.text(1.005, len(order) - 0.45, "Mean", transform=axb.get_yaxis_transform(),
         fontsize=7, ha="left", va="bottom", style="italic")
axb.tick_params(axis="y", length=0)

# (c) F1 by origin: three baselines + range of learned models
learned = ["NB regression", "Random forest", "XGBoost", "LightGBM", XGB_ENV, LGB_ENV]
pv = hso.pivot_table(index="date", columns="model", values="F1")
axc.fill_between(pv.index, pv[learned].min(axis=1), pv[learned].max(axis=1),
                 color="#BDBDBD", alpha=0.45, lw=0, zorder=1, step=None)
for m, dz in [("Seasonal mean", 2), ("Persistence ranking", 3), ("Seasonal naive", 4)]:
    axc.plot(pv.index, pv[m], color=MODEL_COL[m], lw=1.3, marker=MK[m],
             ms=2.6 if m == "Persistence ranking" else 3.4, mec=EDGE(m), mew=0.5, zorder=dz,
             path_effects=PE if m == "Persistence ranking" else None)
axc.set_ylim(0.45, 0.95)
axc.set_ylabel("Top-quartile hotspot F1")
axc.set_xlabel("Forecast origin")
ticks = pd.to_datetime(["2024-03-01", "2024-06-01", "2024-09-01", "2024-12-01",
                        "2025-03-01", "2025-06-01"])
axc.set_xticks(ticks, ["Mar\n2024", "Jun", "Sep", "Dec", "Mar\n2025", "Jun"])
axc.set_xlim(pd.Timestamp("2024-02-10"), pd.Timestamp("2025-09-20"))
axc.grid(axis="y", color="#E6E6E6", lw=0.5); axc.set_axisbelow(True)

# (d) Empirical coverage of 90% prediction intervals
dmods = ["Seasonal naive", "Seasonal mean", "Random forest", "XGBoost"]
for m in dmods:
    v = cov[cov.model == m].set_index("band").coverage.reindex(BANDS).values
    axd.plot(xb, v, color=MODEL_COL[m], lw=1.3, marker=MK[m], ms=3.6, mec=MODEL_COL[m],
             zorder=4 if m.startswith("Seasonal") else 3)
axd.axhline(0.9, color="#777777", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
axd.text(-0.4, 0.905, "nominal 0.90", fontsize=6.5, color="#555555", va="bottom")
nb = cov[cov.model == "Seasonal naive"].set_index("band").n.reindex(BANDS).astype(int).values
for i, n in enumerate(nb):
    axd.text(i, 0.655, f"n = {n:,}", ha="center", va="bottom", fontsize=6.5, color="#555555")
axd.set_ylim(0.64, 1.0)
axd.set_xticks(xb, BANDLAB); axd.set_xlim(-0.45, 3.4)
axd.set_xlabel("Forecast horizon (months ahead)")
axd.set_ylabel("Coverage of 90% interval")
axd.grid(axis="y", color="#E6E6E6", lw=0.5); axd.set_axisbelow(True)

fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
def left_edge(ax):
    return inv.transform((ax.get_tightbbox(r).x0, 0))[0]
colx = [min(left_edge(axa), left_edge(axc)), min(left_edge(axb), left_edge(axd))]
for ax, s, cx in zip([axa, axb, axc, axd], "abcd", [colx[0], colx[1], colx[0], colx[1]]):
    top = inv.transform((0, ax.get_window_extent(r).y1))[1]
    fig.text(max(cx, 0.004), top + 0.012, f"({s})", fontsize=9, fontweight="bold",
             ha="left", va="bottom")

# ---------------------------------------------------------------- shared legend
def h_line(m):
    return Line2D([], [], color=MODEL_COL[m], ls=LS.get(m, "-"), lw=1.3, marker=MK[m], ms=3.6,
                  mfc="white" if m in LS else MODEL_COL[m], mec=EDGE(m), mew=0.8,
                  path_effects=PE if m == "Persistence ranking" else None)
handles = [h_line(m) for m in ["Seasonal naive", "Seasonal mean", "Persistence ranking",
                               "NB regression", "Random forest", "XGBoost", "LightGBM",
                               XGB_ENV, LGB_ENV]]
labels = [lab(m) for m in ["Seasonal naive", "Seasonal mean", "Persistence ranking",
                           "NB regression", "Random forest", "XGBoost", "LightGBM",
                           XGB_ENV, LGB_ENV]]
handles += [Patch(facecolor="#BDBDBD", alpha=0.45, lw=0)]
labels += ["Learned models, range (c)"]
fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.53, 0.0),
           handlelength=2.4, columnspacing=1.3, handletextpad=0.5, labelspacing=0.6)

save(fig, "Fig5_forecast_validation")

# print plotted values for the record
print(wape[wape.model.isin(MODELS)].pivot(index="model", columns="band", values="WAPE")[BANDS])
print(hs.loc[order[::-1], ["F1"]])
print(pv[["Seasonal naive", "Seasonal mean", "Persistence ranking"]].round(3))
print(cov[cov.model.isin(dmods)].pivot(index="model", columns="band", values="coverage")[BANDS])
