import pandas as pd, numpy as np, sys
import os as _os; R = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "outputs") + "/"
d=pd.read_csv(R+"Diagnostics/dengue_harmonised_long.txt",sep="\t",parse_dates=["Date"])
print(d.Reporting_Status.value_counts()); print(d.Date.min(), d.Date.max(), d.District.nunique())
d.loc[d.Reporting_Status!="complete","Dengue_Cases"]=np.nan
P=d.pivot(index="District",columns="Date",values="Dengue_Cases")
TL=list(P.columns); LY=np.log1p(P.values); NT=len(TL); dist=list(P.index)
off={t:i for i,t in enumerate(TL)}
O1,O2=off[pd.Timestamp("2024-03-01")],off[pd.Timestamp("2025-08-01")]
rows=[]
for O in range(O1,O2+1):
  for h in range(1,17):
    tg=O+h
    if tg>=NT: continue
    ks=[tg-12*k for k in range(1,7) if 0<=tg-12*k<=O]
    anc=np.full(64,np.nan)
    for j in ks:
      m=np.isnan(anc); anc[m]=LY[m,j]
    sm=np.nanmean(LY[:,ks],axis=1)
    y=np.expm1(LY[:,tg])
    for i in range(64):
      if np.isnan(LY[i,tg]): continue
      rows.append((dist[i],O,h,TL[O],y[i],max(np.expm1(anc[i]),0),max(np.expm1(sm[i]),0)))
B=pd.DataFrame(rows,columns=["District","O","h","odate","y","naive","smean"])
B["band"]=pd.cut(B.h,[0,4,8,12,16],labels=["h1-4","h5-8","h9-12","h13-16"])
def W(g,c): return np.abs(g.y-g[c]).sum()/g.y.sum()
for c in ["naive","smean"]:
  print(c,"all", B.groupby("band",observed=True).apply(lambda g:W(g,c)).round(3).to_dict(), "h5-16", round(W(B[B.h>=5],c),3))
  S=B[B.odate>=pd.Timestamp("2024-09-01")]
  print(c,"from Sep24", S.groupby("band",observed=True).apply(lambda g:W(g,c)).round(3).to_dict(),"h5-16",round(W(S[S.h>=5],c),3))
  E=B[B.odate<pd.Timestamp("2024-09-01")]
  print(c,"before Sep24", E.groupby("band",observed=True).apply(lambda g:W(g,c)).round(3).to_dict())
  X=B[B.District!="Dhaka"]
  print(c,"exDhaka", X.groupby("band",observed=True).apply(lambda g:W(g,c)).round(3).to_dict(),"h5-16",round(W(X[X.h>=5],c),3))
print("n",len(B))
# national ratio
for c in ["naive","smean"]: print(c,"natratio", round(B[c].sum()/B.y.sum(),3))
# Dhaka share 2022
yr=d[d.Year==2022].groupby("District").Dengue_Cases.sum(); print("Dhaka2022 share", yr["Dhaka"]/yr.sum())
tot=d.groupby("District").Dengue_Cases.sum(); print("Dhaka share all", tot["Dhaka"]/tot.sum())
