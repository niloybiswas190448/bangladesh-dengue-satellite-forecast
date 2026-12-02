"""Save the three console-only supplementary results as CSV tables (same logic as exdhaka.py, recon.py, smean2027.py)."""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
import os as _os; R = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "outputs") + "/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "Supplementary_tables")

# ---- Table S12(e): WAPE excluding Dhaka (2025 test, 2026 external)
a = pd.read_csv(R + "Predictions/all_forecasts_val_test_external.txt", sep="\t")
a = a[a.block.isin(["test", "external"])]
def wape(g): return np.abs(g.y - g.p).sum() / g.y.sum()
ex = a[a.District != "Dhaka"].groupby(["model", "block", "h"]).apply(wape, include_groups=False).round(3)
t = ex.unstack(["block", "h"])
t = t.reindex(columns=[(b, h) for b in ("test", "external") for h in (1, 2, 3)])
t.columns = [f"{'2025' if b == 'test' else '2026'}, {h} mo" for b, h in t.columns]
t.index.name = "Model"; t.reset_index().to_csv(os.path.join(OUT, "S12e_wape_excluding_dhaka.csv"), index=False)
print(t.head())

# ---- Table S14(c): seasonal baselines by horizon band, origins before / from September 2024
d = pd.read_csv(R + "Diagnostics/dengue_harmonised_long.txt", sep="\t", parse_dates=["Date"])
d.loc[d.Reporting_Status != "complete", "Dengue_Cases"] = np.nan
P = d.pivot(index="District", columns="Date", values="Dengue_Cases")
TL = list(P.columns); LY = np.log1p(P.values); NT = len(TL); dist = list(P.index); off = {t_: i for i, t_ in enumerate(TL)}
O1, O2 = off[pd.Timestamp("2024-03-01")], off[pd.Timestamp("2025-08-01")]
rows = []
for O in range(O1, O2 + 1):
    for h in range(1, 17):
        tg = O + h
        if tg >= NT: continue
        ks = [tg - 12 * k for k in range(1, 7) if 0 <= tg - 12 * k <= O]
        anc = np.full(len(dist), np.nan)
        for j in ks:
            m = np.isnan(anc); anc[m] = LY[m, j]
        sm = np.nanmean(LY[:, ks], axis=1)
        for i in range(len(dist)):
            if np.isnan(LY[i, tg]): continue
            rows.append((dist[i], h, TL[O], np.expm1(LY[i, tg]), max(np.expm1(anc[i]), 0), max(np.expm1(sm[i]), 0)))
Bk = pd.DataFrame(rows, columns=["District", "h", "odate", "y", "naive", "smean"])
Bk["band"] = pd.cut(Bk.h, [0, 4, 8, 12, 16], labels=["1-4", "5-8", "9-12", "13-16"])
def W(g, c): return np.abs(g.y - g[c]).sum() / g.y.sum()
out = []
for c, name in (("naive", "Seasonal naive"), ("smean", "Seasonal mean")):
    for lab, S in (("Before Sep 2024", Bk[Bk.odate < pd.Timestamp("2024-09-01")]), ("From Sep 2024", Bk[Bk.odate >= pd.Timestamp("2024-09-01")])):
        r = {"Model": name, "Origins": lab}
        for b in ["1-4", "5-8", "9-12", "13-16"]:
            g = S[S.band == b]; r[f"WAPE {b} mo"] = round(W(g, c), 3) if len(g) else ""
        r["WAPE 5-16 mo"] = round(W(S[S.h >= 5], c), 3) if len(S[S.h >= 5]) else ""
        out.append(r)
pd.DataFrame(out).to_csv(os.path.join(OUT, "S14c_seasonal_baselines_by_regime.csv"), index=False)
print(pd.DataFrame(out))

# ---- Table S16(c): seasonal-mean alternative 2027 volumes (model-generated)
d["ly"] = np.log1p(d.Dengue_Cases)
sm = d.groupby(["District", "Month"]).ly.mean().apply(np.expm1).clip(lower=0)
nat = sm.groupby("Month").sum()
sn = pd.read_csv(R + "Predictions/forecast_2027_monthly_district.txt", sep="\t")
mcol = [c for c in sn.columns if c.lower() in ("month", "month_num")]
naive_nat = sn.groupby(pd.to_datetime(sn["Date"]).dt.month if "Date" in sn.columns else sn[mcol[0]]).Predicted_Cases.sum() if (mcol or "Date" in sn.columns) else None
M = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
tab = pd.DataFrame({"Month (2027)": M, "Seasonal mean outlook": [int(round(nat.get(k, 0))) for k in range(1, 13)]})
if naive_nat is not None: tab["Seasonal naive outlook (primary)"] = [int(round(naive_nat.get(k, 0))) for k in range(1, 13)]
tot = {"Month (2027)": "Total", "Seasonal mean outlook": int(round(nat.sum()))}
if naive_nat is not None: tot["Seasonal naive outlook (primary)"] = int(round(naive_nat.sum()))
tab = pd.concat([tab, pd.DataFrame([tot])], ignore_index=True)
tab.to_csv(os.path.join(OUT, "S16c_seasonal_mean_2027.csv"), index=False)
print(tab.tail(3))

print('saved')
