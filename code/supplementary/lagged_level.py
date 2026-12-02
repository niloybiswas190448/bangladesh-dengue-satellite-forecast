"""Round-1 sensitivity: rescale holdout predictions to the PREVIOUS year's observed national level
(same calendar months observed in both years), so no test-year information is used. Uses saved prediction files."""
import pandas as pd, numpy as np
import os as _os; R = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "outputs") + "/"
h=pd.read_csv(R+"Diagnostics/dengue_harmonised_long.txt",sep="\t",parse_dates=["Date"]); h=h[h.Reporting_Status=="complete"]
nat=h.groupby("Date").Dengue_Cases.sum()
def dev(y,mu,a):
    r=1/a; t1=np.where(y>0,y*np.log(np.where(y>0,y,1)/mu),0); return 2*(t1-(y+r)*np.log((y+r)/(mu+r)))
out=[]
for fold,yr in (("A",2024),("B",2025)):
    for m in ["M0","M1","M2","M3","M4","M5"]:
        d=pd.read_csv(R+f"Predictions/DLNM_oos_{fold}_{m}.txt",sep="\t",parse_dates=["Date"])
        mon=[t.month for t in nat.index if t.year==yr-1]
        prev=nat[[t for t in nat.index if t.year==yr-1]].sum()
        predm=d[d.Date.dt.month.isin(mon)].mu_raw.sum()
        s=prev/predm; mu=d.mu_raw*s
        chk=dev(d.y.values,d.mu.values,d.alpha.iloc[0]).mean()
        out.append(dict(fold=fold,model=m,scale_prev=s,dev_lagged=dev(d.y.values,mu.values,d.alpha.iloc[0]).mean(),dev_oracle_check=chk,
                        MAE_lagged=np.abs(d.y-mu).mean()))
o=pd.DataFrame(out); print(o.round(3).to_string())
for f in "AB":
    g=o[o.fold==f].set_index("model"); print(f,"gain vs M1 (lagged level):",(g.loc["M1","dev_lagged"]-g.dev_lagged).round(2).to_dict())
g=o.groupby("model").dev_lagged.mean(); print("mean gain vs M1:",(g["M1"]-g).round(2).to_dict())
o.to_csv("lagged_level_sensitivity.csv",index=False)
