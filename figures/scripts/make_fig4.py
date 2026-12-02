"""Fig. 4 - In-sample vs held-out added value of NDVI/NDWI, and between-group heterogeneity.

Sources (all read directly from the .docx output tables):
  (a) T07_nested_model_comparison      dAIC_vs_M1, dBIC_vs_M1
  (b) T07d_out_of_sample_improvement_vs_M1  mean gain vs M1 + 95% district-bootstrap CI
      T07c_out_of_sample_by_fold        per-fold gain = deviance(M1) - deviance(model)
  (c) T07c_out_of_sample_by_fold        calibration_slope(log mu) per fold
  (d) T06c_lag_response_fingerprint     lag-specific RR (P90 vs median) by district group
      T09_class_heterogeneity_tests     Wald equality chi2, df, Holm P
Run:  python -I make_fig4.py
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

for f in [os.path.join(HERE, "..", "fonts", "cambria_regular.ttf"),
          r"C:\Windows\Fonts\cambriab.ttf", r"C:\Windows\Fonts\cambriai.ttf",
          r"C:\Windows\Fonts\cambriaz.ttf"]:
    fm.fontManager.addfont(os.path.normpath(f))
plt.rcParams.update({
    "font.family": "Cambria", "font.size": 7, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Cambria", "mathtext.it": "Cambria:italic",
    "mathtext.bf": "Cambria:bold",
})
COL = {"NDVI": "#009E73", "NDWI": "#56B4E9"}
DARK, MID, LIGHT = "#222222", "#444444", "#A8A8A8"


def read_docx_table(name):
    d = docx.Document(os.path.join(TAB, name + ".docx"))
    rows = [[c.text.strip() for c in r.cells] for r in d.tables[0].rows]
    return pd.DataFrame(rows[1:], columns=rows[0])


def num(s):
    return pd.to_numeric(s.str.replace(",", ""), errors="coerce")


def minus(s):
    return s.replace("-", "\u2212")


# ------------------------------------------------------------------ data
t07 = read_docx_table("T07_nested_model_comparison")
t07["m"] = t07.model.str.split().str[0]
t07["dAIC"] = num(t07.dAIC_vs_M1)
t07["dBIC"] = num(t07.dBIC_vs_M1)
t07 = t07.set_index("m")

t7c = read_docx_table("T07c_out_of_sample_by_fold")
t7c["dev"] = num(t7c["mean_NB_deviance(scaled)"])
t7c["slope"] = num(t7c["calibration_slope(log mu)"])
t7c["fold"] = np.where(t7c.fold.str.startswith("fold A"), "A", "B")
dev = t7c.pivot(index="model", columns="fold", values="dev")
slope = t7c.pivot(index="model", columns="fold", values="slope")
gain_fold = dev.loc["M1"] - dev            # positive = lower deviance than M1

t7d = read_docx_table("T07d_out_of_sample_improvement_vs_M1").set_index("model")
for c in t7d.columns:
    t7d[c] = num(t7d[c])

fp = read_docx_table("T06c_lag_response_fingerprint")
for c in ["RR", "CI_low", "CI_high"]:
    fp[c] = num(fp[c])
fp["lag"] = fp["lag"].astype(int)

het = read_docx_table("T09_class_heterogeneity_tests").set_index("exposure")

MODELS = ["M0", "M1", "M2", "M3", "M4", "M5"]
LAB = {"M0": "M0  Fixed effects only", "M1": "M1  Rainfall + LST",
       "M2": "M2  M1 + NDVI", "M3": "M3  M1 + NDWI",
       "M4": "M4  M1 + NDVI + NDWI", "M5": "M5  M4, exposure df 3"}
y = np.arange(len(MODELS))

# ---------------------------------------------------------------- layout
fig = plt.figure(figsize=(6.85, 5.6))
gs_top = fig.add_gridspec(1, 3, left=0.215, right=0.985, top=0.905, bottom=0.585, wspace=0.16)
gs_bot = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.40, bottom=0.085, wspace=0.10)
axA, axB, axC = [fig.add_subplot(gs_top[0, i]) for i in range(3)]
axD1 = fig.add_subplot(gs_bot[0, 0])
axD2 = fig.add_subplot(gs_bot[0, 1], sharey=axD1)


def rows(ax, labels):
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[m] for m in MODELS] if labels else [])
    ax.set_ylim(len(MODELS) - 0.45, -0.75)
    ax.tick_params(axis="y", length=0 if not labels else 2.5)
    for i in range(len(MODELS)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)


def letter(ax, s, x=-0.04):
    ax.text(x, 1.035, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


# (a) in-sample dAIC / dBIC ------------------------------------------------
rows(axA, True)
h = 0.34
for off, col, key, lab in [(-h / 2, LIGHT, "dAIC", "\u0394AIC"), (h / 2, MID, "dBIC", "\u0394BIC")]:
    vals = np.array([t07.loc[m, key] for m in MODELS])
    bars = axA.barh(y + off, vals, height=h, color=col, lw=0, label=lab, zorder=2)
    for yi, v, m in zip(y, vals, MODELS):
        if m == "M1":
            continue
        ha = "left" if v >= 0 else "right"
        axA.text(v + (6 if v >= 0 else -6), yi + off, minus(f"{v:.1f}"), ha=ha, va="center",
                 fontsize=6.5, color="#333333", zorder=3)
axA.text(8, 1, "reference (0)", va="center", ha="left", fontsize=6.5, color="#666666", style="italic")
axA.axvline(0, color=DARK, lw=0.6, zorder=3)
axA.set_xlim(-400, 480)
axA.set_xticks([-200, 0, 200, 400])
axA.set_xticklabels([minus(str(v)) for v in [-200, 0, 200, 400]])
axA.set_xlabel("Change vs M1\n(negative = better in-sample fit)")
axA.legend(loc="lower right", frameon=False, handlelength=1.2, borderaxespad=0.1)
axA.set_title("In-sample", loc="left", fontsize=8, fontweight="bold", pad=4)
letter(axA, "a", x=-0.02)

# (b) holdout deviance gain ---------------------------------------------
rows(axB, False)
axB.axvline(0, color=DARK, lw=0.6, zorder=1)
for i, m in enumerate(MODELS):
    if m == "M1":
        axB.text(0.6, i, "reference (0)", va="center", ha="left", fontsize=6.5,
                 color="#666666", style="italic")
        continue
    r = t7d.loc[m]
    axB.plot([r.CI_low, r.CI_high], [i, i], color=DARK, lw=1.3, zorder=3, solid_capstyle="butt")
    axB.plot(r.mean_deviance_improvement_vs_M1, i, "o", color=DARK, ms=4.2, zorder=4)
    axB.plot(gain_fold.loc[m, "A"], i - 0.27, "^", mfc="white", mec=MID, mew=0.8, ms=3.8, zorder=4)
    axB.plot(gain_fold.loc[m, "B"], i + 0.27, "s", color="#8C8C8C", ms=3.2, zorder=4)
axB.set_xlim(-7, 16.5)
axB.set_xticks([-5, 0, 5, 10, 15])
axB.set_xticklabels([minus(str(v)) for v in [-5, 0, 5, 10, 15]])
axB.set_xlabel("Holdout deviance gain vs M1\n(positive = better prediction)")
axB.set_title("Held-out (2024, 2025)", loc="left", fontsize=8, fontweight="bold", pad=4)
letter(axB, "b")

# (c) calibration slope per fold ----------------------------------------
rows(axC, False)
axC.axvline(1, color=DARK, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
for i, m in enumerate(MODELS):
    axC.plot(slope.loc[m, "A"], i - 0.17, "^", mfc="white", mec=MID, mew=0.8, ms=3.8, zorder=4)
    axC.plot(slope.loc[m, "B"], i + 0.17, "s", color="#8C8C8C", ms=3.2, zorder=4)
axC.set_xlim(0.45, 1.05)
axC.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axC.set_xticklabels(["0.5", "", "0.7", "", "0.9", "1.0"])
axC.text(0.985, 2.5, "ideal = 1", rotation=90, ha="right", va="center", fontsize=6.5, color="#555555")
axC.set_xlabel("Holdout calibration slope\n(log predicted mean)")
axC.set_title("Calibration", loc="left", fontsize=8, fontweight="bold", pad=4)
letter(axC, "c")

# shared key for (b)/(c)
key = [Line2D([], [], color=DARK, marker="o", ms=4.2, lw=1.3, label="Mean of folds, 95% CI"),
       Line2D([], [], ls="none", marker="^", mfc="white", mec=MID, mew=0.8, ms=3.8,
              label="Fold A (test 2024)"),
       Line2D([], [], ls="none", marker="s", color="#8C8C8C", ms=3.2, label="Fold B (test 2025)")]
fig.legend(handles=key, loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.66, 0.997), handlelength=1.6, columnspacing=1.5)

# (d) group-specific lag-specific RR, NDVI and NDWI -------------------------
GROUPS = [("Endemic", "o", -0.2, 0.0), ("Emerging", "s", 0.0, 0.35), ("Other", "^", 0.2, 0.62)]


def shade(hex_, f):
    c = np.array(matplotlib.colors.to_rgb(hex_))
    if f == 0:  # slightly darker for the first group
        return tuple(c * 0.6)
    return tuple(c + (1 - c) * f * 0.75)


YT = [0.25, 0.5, 1, 2, 4]
for ax, ex in [(axD1, "NDVI"), (axD2, "NDWI")]:
    ax.axhline(1, color=DARK, lw=0.6, zorder=1)
    for g, mk, dx, f in GROUPS:
        s = fp[(fp.exposure == ex) & (fp["class"] == g)].sort_values("lag")
        col = shade(COL[ex], f)
        xs = s.lag.values + dx
        ax.plot(xs, s.RR, color=col, lw=1.2, zorder=2)
        for xi, r in zip(xs, s.itertuples()):
            ax.plot([xi, xi], [r.CI_low, r.CI_high], color=col, lw=1.0, zorder=2)
            sig = (r.CI_low > 1) or (r.CI_high < 1)
            ax.plot(xi, r.RR, mk, ms=4.0 if mk != "s" else 3.5, mec=col, mew=0.9,
                    mfc=col if sig else "white", zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 4.2)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.45, 4.45)
    ax.set_xticks(range(5))
    ax.set_xlabel("Lag (months)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    hr = het.loc[ex]
    chi, dfv, ph = float(hr.Wald_equality_chi2), int(float(hr.df)), float(hr.p_holm)
    ax.set_title(ex, loc="left", fontsize=8, fontweight="bold", pad=4)
    ax.text(0.02, 0.975, f"Equality of group curves: Wald $\\chi^2_{{{dfv}}}$ = {chi:.1f}, Holm $P$ = {ph:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7, color="#333333",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85), zorder=6)
    hs = [Line2D([], [], color=shade(COL[ex], f), marker=mk, ms=4.0 if mk != "s" else 3.5,
                 mfc=shade(COL[ex], f), lw=1.2, label=g) for g, mk, dx, f in GROUPS]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 0.99), frameon=False, ncol=3,
              handlelength=1.8, columnspacing=1.2, borderaxespad=0.0)
axD1.set_ylabel("Lag-specific RR, 90th vs 50th pct.\n(log scale)")
plt.setp(axD2.get_yticklabels(), visible=False)
axD2.text(0.0, -0.215, "Filled marker: unadjusted 95% CI excludes 1; open: includes 1.",
          transform=axD2.transAxes, fontsize=6.5, color="#555555", ha="left", va="top")
letter(axD1, "d", x=-0.1)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"Fig4_added_value.{ext}"), dpi=600)
print("saved")
