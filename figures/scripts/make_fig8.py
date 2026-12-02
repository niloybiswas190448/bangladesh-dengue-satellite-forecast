"""Fig. 8 - 2027 outlook volumes: observed + model-generated outlook (not observed), with 90% intervals.

Sources (Dengue_Research_Outputs):
  Diagnostics/dengue_harmonised_long.txt
      observed monthly admissions, Reporting_Status == 'complete' only (Nov-Dec 2023 = gap)
  Predictions/forecast_2027_monthly_national.txt
      Month, Predicted_Cases, Lower_90, Upper_90 (seasonal naive, national empirical residual interval)
  Predictions/forecast_2027_monthly_district.txt
      District, Month, Predicted_Cases, Lower_90, Upper_90 (seasonal naive, district intervals)
  Predictions/forecast_2027_district_ranking_uncertainty.txt
      Rank_point (selection of the six districts), Predicted_2027_total, Draw_lo5, Draw_hi95
  work/r1/S16c_seasonal_mean_2027.csv
      national seasonal-mean alternative (cross-check of the recomputation below)
  Seasonal mean (district): recomputed exactly as r1/fill_missing.py, S16c:
      expm1(mean of log1p over complete same-calendar-month observations), clipped at 0.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from fig56_style import setup, save, OUT, PRED, ROOT, MODEL_COL
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

setup()
plt.rcParams["hatch.linewidth"] = 0.5
os.makedirs(os.path.join(OUT, "_review"), exist_ok=True)
WORK = os.path.dirname(OUT)

# ---------------------------------------------------------------- data
d = pd.read_csv(os.path.join(ROOT, "Diagnostics", "dengue_harmonised_long.txt"), sep="\t",
                parse_dates=["Date"])
d.loc[d.Reporting_Status != "complete", "Dengue_Cases"] = np.nan
obs = d.pivot(index="Date", columns="District", values="Dengue_Cases")
assert obs.shape == (56, 64)
assert obs.loc["2023-11-01":"2023-12-01"].isna().all().all()
assert obs.drop(pd.to_datetime(["2023-11-01", "2023-12-01"])).notna().all().all()
obs_nat = obs.sum(axis=1, min_count=64)          # NaN for the gap months

nat = pd.read_csv(os.path.join(PRED, "forecast_2027_monthly_national.txt"), sep="\t")
dis = pd.read_csv(os.path.join(PRED, "forecast_2027_monthly_district.txt"), sep="\t")
rk = pd.read_csv(os.path.join(PRED, "forecast_2027_district_ranking_uncertainty.txt"), sep="\t")
assert (nat.Model == "Seasonal naive").all() and (dis.Model == "Seasonal naive").all()
F = pd.to_datetime(dict(year=2027, month=range(1, 13), day=1))
nat = nat.sort_values("Month").reset_index(drop=True)
assert len(dis) == 768

# seasonal mean (fill_missing.py S16c)
d["ly"] = np.log1p(d.Dengue_Cases)
sm = d.groupby(["District", "Month"]).ly.mean().apply(np.expm1).clip(lower=0)
sm_nat = sm.groupby("Month").sum()
s16c = pd.read_csv(os.path.join(WORK, "r1", "S16c_seasonal_mean_2027.csv"))
assert [int(round(v)) for v in sm_nat] == s16c["Seasonal mean outlook"].iloc[:12].tolist()
assert int(round(sm_nat.sum())) == int(s16c["Seasonal mean outlook"].iloc[12]) == 93583
TOT_SN = int(nat.Predicted_Cases.sum()); TOT_SM = int(round(sm_nat.sum()))
assert TOT_SN == int(s16c["Seasonal naive outlook (primary)"].iloc[12]) == 107231
# naive = latest observed same month: Jan-Aug 2026, Sep-Dec 2025
src = [pd.Timestamp(2026 if m <= 8 else 2025, m, 1) for m in range(1, 13)]
assert np.allclose(nat.Predicted_Cases.values, obs_nat.loc[src].values)

top6 = rk.sort_values("Rank_point").head(6).reset_index(drop=True)

# ---------------------------------------------------------------- style
C_OBS, C_SN, C_SM = MODEL_COL["Observed"], MODEL_COL["Seasonal naive"], MODEL_COL["Seasonal mean"]
C_SN_TXT = "#A8508A"   # darker tint of #CC79A7, small text only
C_SM_TXT = "#B07400"   # darker tint of #E69F00, small text only
GAP = (pd.Timestamp("2023-10-16"), pd.Timestamp("2023-12-16"))
DIV = pd.Timestamp("2026-12-16")
X0, X1 = pd.Timestamp("2021-12-01"), pd.Timestamp("2028-01-01")
DASH = (0, (3.2, 1.6))
BB = dict(fc="white", ec="none", alpha=0.85, pad=0.4)


def floor1(v):
    """Log axis: values < 1 (zeros) are drawn at 1 (tick labelled '<=1')."""
    return np.maximum(np.asarray(v, float), 1.0)


def draw(ax, o, f, lo, hi, s, big=False):
    ax.axvspan(DIV, X1, color="#F3F3F3", lw=0, zorder=0)
    ax.axvspan(*GAP, fc="none", ec="#D0D0D0", hatch="/////", lw=0, zorder=0)
    ax.axvline(DIV, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ms = 2.4 if big else 1.5
    ax.fill_between(F, floor1(lo), floor1(hi), color=C_SN, alpha=0.2, lw=0, zorder=2)
    ax.plot(F, floor1(s), color=C_SM, lw=1.3, ls=DASH, zorder=3)
    ax.plot(F, floor1(f), color=C_SN, lw=1.4, marker="o", ms=ms, mew=0, zorder=4)
    ax.plot(o.index, floor1(o.values), color=C_OBS, lw=1.2 if big else 1.0,
            marker="o", ms=ms * 0.85, mew=0, zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(X0, X1)
    # year ticks at January; year labels centred on July
    ax.xaxis.set_major_locator(mdates.YearLocator(month=1))
    ax.xaxis.set_major_formatter(mt.NullFormatter())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=7, bymonthday=1))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="minor", length=0, pad=3)
    ax.tick_params(axis="x", which="major", length=3)
    ax.yaxis.set_major_locator(mt.LogLocator(10, numticks=10))
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: "≤1" if v == 1 else f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.grid(axis="y", which="major", color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure
FW, FH = 6.85, 7.3
fig = plt.figure(figsize=(FW, FH))
L, R = 0.80 / FW, 1 - 0.10 / FW
axa = fig.add_axes([L, 1 - 3.05 / FH, R - L - 1.02 / FW, 2.55 / FH])

# (a) national
draw(axa, obs_nat, nat.Predicted_Cases, nat.Lower_90, nat.Upper_90, sm_nat.values, big=True)
axa.set_ylim(10, 4e5)
axa.set_ylabel("National admissions per month (log scale)")
axa.text(DIV + pd.Timedelta(days=16), 3.2e5, "Model-generated\noutlook\n(not observed)",
         fontsize=6.5, style="italic", color="#444444", ha="left", va="top", linespacing=0.95)
axa.text(DIV - pd.Timedelta(days=16), 3.2e5, "Outlook starts\nJan 2027", fontsize=6.5,
         color="#444444", ha="right", va="top", linespacing=0.95)
axa.text(pd.Timestamp("2023-11-16"), 13, "Nov–Dec 2023\nnot reported", fontsize=6.5,
         color="#666666", ha="center", va="bottom", linespacing=0.95,
         bbox=dict(fc="white", ec="none", pad=0.8))
# which observed year each 2027 month repeats (seasonal naive)
yb = 16
for a_, b_, lab in [(F[0] - pd.Timedelta(days=8), F[7] + pd.Timedelta(days=8), "2026"),
                    (F[8] - pd.Timedelta(days=8), F[11] + pd.Timedelta(days=8), "2025")]:
    axa.plot([a_, a_, b_, b_], [yb * 1.25, yb, yb, yb * 1.25], color="#777777", lw=0.6)
    axa.text(a_ + (b_ - a_) / 2, yb * 0.9, lab, fontsize=6.5, color="#555555",
             ha="center", va="top")
axa.text(F[0], yb * 1.55, "repeats same\nmonth of:", fontsize=6.5,
         color="#555555", ha="left", va="bottom", linespacing=0.95)
# 2027 totals and volume skill, right of the panel
tx = 1.03
kw = dict(transform=axa.transAxes, ha="left", va="top", clip_on=False)
axa.text(tx, 0.985, "2027 totals", fontsize=7, fontweight="bold", **kw)
axa.text(tx, 0.90, f"Seasonal naive\n{TOT_SN:,}", fontsize=7, color=C_SN_TXT,
         linespacing=1.05, **kw)
axa.text(tx, 0.765, f"Seasonal mean\n{TOT_SM:,}", fontsize=7, color=C_SM_TXT,
         linespacing=1.05, **kw)
axa.text(tx, 0.60, "Backtest WAPE\n(5–16 months)\nnaive 1.13\nmean 0.65", fontsize=6.5,
         color="#555555", linespacing=1.05, **kw)

# legend above (a)
H = [Line2D([], [], color=C_OBS, lw=1.2, marker="o", ms=2.4, mew=0),
     Line2D([], [], color=C_SN, lw=1.4, marker="o", ms=2.4, mew=0),
     Patch(fc=C_SN, alpha=0.2, lw=0),
     Line2D([], [], color=C_SM, lw=1.3, ls=DASH)]
Lb = ["Observed (complete months)", "Seasonal naive outlook (selected)", "90% interval",
      "Seasonal mean (alternative)"]
fig.legend(H, Lb, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.06 / FH), ncol=4,
           handlelength=2.3, columnspacing=1.6, borderaxespad=0, handletextpad=0.5)

# (b-g) six highest-ranked districts
gw, gh = 0.60 / FW, 0.46 / FH
top_y = 1 - 3.66 / FH
pw = (R - L - 2 * gw) / 3
ph = (top_y - 0.36 / FH - gh) / 2
axs = []
for i, r in top6.iterrows():
    row, col = divmod(i, 3)
    ax = fig.add_axes([L + col * (pw + gw), top_y - ph - row * (ph + gh), pw, ph])
    axs.append(ax)
    D = r.District
    f = dis[dis.District == D].sort_values("Month")
    assert len(f) == 12 and int(f.Predicted_Cases.sum()) == int(r.Predicted_2027_total)
    s = sm.loc[D].reindex(range(1, 13)).values
    draw(ax, obs[D], f.Predicted_Cases.values, f.Lower_90.values, f.Upper_90.values, s)
    hi = max(obs[D].max(), f.Upper_90.max())
    ax.set_ylim(0.75, hi * 12)
    ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.set_yticks([10.0 ** k for k in range(7) if 10.0 ** k <= hi * 1.5])
    if col == 0:
        ax.set_ylabel("Admissions per month")
    if row == 0:
        ax.tick_params(axis="x", which="both", labelbottom=False)
    ax.text(0.0, 1.035, D, transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="left", va="bottom")
    ax.text(1.0, 1.035, f"rank {int(r.Rank_point)} (90%: {int(r.Rank_lo5)}–{int(r.Rank_hi95)})",
            transform=ax.transAxes, fontsize=6.5, color="#555555", ha="right", va="bottom")
    ax.text(0.025, 0.965, f"Seasonal naive 2027: {int(r.Predicted_2027_total):,}", transform=ax.transAxes,
            fontsize=6.5, color=C_SN_TXT, ha="left", va="top", bbox=BB, zorder=6)
    ax.text(0.025, 0.855, f"Seasonal mean 2027: {int(round(np.nansum(s))):,}", transform=ax.transAxes,
            fontsize=6.5, color=C_SM_TXT, ha="left", va="top", bbox=BB, zorder=6)

# panel letters
fig.text(0.006, axa.get_position().y1 + 0.03 / FH, "(a)", fontsize=9, fontweight="bold",
         ha="left", va="bottom")
for k, (ax, s_) in enumerate(zip(axs, "bcdefg")):
    x0 = 0.006 if k % 3 == 0 else ax.get_position().x0 - 0.46 / FW
    fig.text(x0, ax.get_position().y1 + 0.035 * ax.get_position().height, f"({s_})",
             fontsize=9, fontweight="bold", ha="left", va="bottom")

save(fig, "Fig8_outlook_volumes")

# ---------------------------------------------------------------- report
print("national: seasonal naive", TOT_SN, "| seasonal mean", TOT_SM)
print(nat[["Month", "Predicted_Cases", "Lower_90", "Upper_90"]].assign(SM=sm_nat.values.round(0)).to_string())
for i, r in top6.iterrows():
    print(r.District, int(r.Rank_point), int(r.Rank_lo5), int(r.Rank_hi95),
          int(r.Predicted_2027_total), int(round(sm.loc[r.District].sum())))
