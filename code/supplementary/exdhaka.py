import pandas as pd, numpy as np
import os as _os; R = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "outputs") + "/"
a=pd.read_csv(R+"Predictions/all_forecasts_val_test_external.txt",sep="\t")
a=a[a.block.isin(["test","external"])]
def W(g): return np.abs(g.y-g.p).sum()/g.y.sum()
full=a.groupby(["model","block","h"]).apply(W,include_groups=False).unstack(["block","h"]).round(3)
ex=a[a.District!="Dhaka"].groupby(["model","block","h"]).apply(W,include_groups=False).unstack(["block","h"]).round(3)
pd.set_option("display.width",250)
print(full); print(ex)
print("Dhaka share of observed test", a[(a.block=="test")&(a.h==1)&(a.model=="Seasonal naive")].pipe(lambda g: g[g.District=="Dhaka"].y.sum()/g.y.sum()))
print("Dhaka share ext", a[(a.block=="external")&(a.h==1)&(a.model=="Seasonal naive")].pipe(lambda g: g[g.District=="Dhaka"].y.sum()/g.y.sum()))
