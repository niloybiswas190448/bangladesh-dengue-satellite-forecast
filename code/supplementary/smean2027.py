"""Seasonal-mean 2027 volumes (same rule as the backtest: expm1 of the district mean of log1p same-month values, origins <= Aug 2026)."""
import pandas as pd, numpy as np
import os as _os; R = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "outputs") + "/"
d=pd.read_csv(R+"Diagnostics/dengue_harmonised_long.txt",sep="\t",parse_dates=["Date"])
d.loc[d.Reporting_Status!="complete","Dengue_Cases"]=np.nan
d["ly"]=np.log1p(d.Dengue_Cases)
sm=d.groupby(["District","Month"]).ly.mean().apply(np.expm1).clip(lower=0)
nat=sm.groupby("Month").sum(); print(nat.round(0).to_dict()); print("total",round(nat.sum()))
dt=sm.groupby("District").sum().sort_values(ascending=False); print(dt.head(5).round(0).to_dict(), "Dhaka share", round(dt["Dhaka"]/dt.sum(),3))
sn=pd.read_csv(R+"Predictions/forecast_2027_monthly_district.txt",sep="\t"); print("naive total",sn.Predicted_Cases.sum())
