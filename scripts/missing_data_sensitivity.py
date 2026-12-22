import os,sys,math,json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd
import survey_var as sv
df=pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"out","analytic_all.csv"),encoding="utf-8-sig")
df=df[df.phq9.notna()&df.fi.notna()&df.BMXBMI.notna()].reset_index(drop=True)
keep=df[["INDFMPIR","smoke_curr","drink_ever","active_any"]].notna().all(axis=1)
d=df[keep].copy()
y=(d.fi>=0.25).astype(float).values; w=d.WTMEC_split.astype(float).values
race=d.RIDRETH1.astype(float).values
cols=[np.ones(len(d)),d.phq9.astype(float).values/5.0,d.RIDAGEYR.astype(float).values,(d.RIAGENDR==2).astype(float).values,(race==1).astype(float),(race==2).astype(float),(race==4).astype(float),(race==5).astype(float),d.BMXBMI.astype(float).values,(d.DMDEDUC2==5).astype(float).values,d.DMDMARTL.isin([1,6]).astype(float).values,d.INDFMPIR.astype(float).values,d.smoke_curr.astype(float).values,d.drink_ever.astype(float).values,d.active_any.astype(float).values]
X=np.column_stack(cols)
b,V=sv.design_vcov(X,y,w,d.SDMVSTRA.values.astype(float),d.SDMVPSU.values.astype(float))
o,lo,hi=sv.or_ci(b,V,1)
res={"n_complete_cases":int(len(d)),"n_dropped":int(len(df)-len(d)),"OR_per5":o,"lo":lo,"hi":hi}
print(res)
json.dump(res,open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"results","rev_missing_results.json"),"w",encoding="utf8"),ensure_ascii=False,indent=2)