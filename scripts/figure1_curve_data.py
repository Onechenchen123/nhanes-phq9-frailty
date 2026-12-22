"""Dense design-based RCS curve for revised Figure 1 (fully adjusted Model 4, corrected race coding)."""
import os, sys, math, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "figures"); os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(REV,"out","analytic_all.csv"), encoding="utf-8-sig")
df = df[df["phq9"].notna() & df["fi"].notna() & df["BMXBMI"].notna()].reset_index(drop=True)
n=len(df); y=(df.fi>=0.25).astype(float).values; w=df.WTMEC_split.astype(float).values
phq=df.phq9.astype(float).values
strata=df.SDMVSTRA.astype(float).values; psu=df.SDMVPSU.astype(float).values
knots=[0.0,1.0,3.0,12.0]
def cp(x): return np.maximum(x,0.0)**3
def rcs(x):
    x=np.asarray(x,float); t=knots; cols=[x]
    for j in range(0,len(t)-2):
        c=cp(x-t[j])-cp(x-t[-2])*(t[-1]-t[j])/(t[-1]-t[-2])+cp(x-t[-1])*(t[-2]-t[j])/(t[-1]-t[-2])
        cols.append(c/(t[-1]-t[0])**2)
    return np.column_stack(cols)
age=df.RIDAGEYR.astype(float).values; sex=(df.RIAGENDR==2).astype(float).values; race=df.RIDRETH1.astype(float).values
bmi=df.BMXBMI.astype(float).values; edu=(df.DMDEDUC2==5).astype(float).values; marr=df.DMDMARTL.isin([1,6]).astype(float).values
pir=df.INDFMPIR.astype(float).values; pir_miss=np.isnan(pir).astype(float); pir_f=np.where(np.isnan(pir),np.nanmean(pir),pir)
smk=df.smoke_curr.astype(float).values; smk_miss=np.isnan(smk).astype(float); smk_f=np.nan_to_num(smk,nan=0.0)
drk=df.drink_ever.astype(float).values; drk_miss=np.isnan(drk).astype(float); drk_f=np.nan_to_num(drk,nan=0.0)
act=df.active_any.astype(float).values; act_miss=np.isnan(act).astype(float); act_f=np.nan_to_num(act,nan=0.0)
COV=np.column_stack([age,sex,(race==1).astype(float),(race==2).astype(float),(race==4).astype(float),(race==5).astype(float),bmi,edu,marr,pir_f,pir_miss,smk_f,smk_miss,drk_f,drk_miss,act_f,act_miss])
X=np.column_stack([np.ones(n),rcs(phq),COV])
b,V=sv.design_vcov(X,y,w,strata,psu)
# nonlinear Wald df2
idx=[2,3]; bj=b[idx]; Vj=V[np.ix_(idx,idx)]; stat=float(bj@np.linalg.solve(Vj,bj)); p=sv.chi2_sf(stat,2)
ref=rcs(np.array([3.0]))[0]
rows=[]
for xv in np.round(np.arange(0,27.0001,0.1),1):
    d=np.zeros(X.shape[1]); d[1:4]=rcs(np.array([xv]))[0]-ref
    lp=float(d@b); se=math.sqrt(max(float(d@V@d),0.0))
    rows.append((float(xv),math.exp(lp),math.exp(lp-1.96*se),math.exp(lp+1.96*se)))
with open(os.path.join(OUT,"rcs_points_design.csv"),"w",newline="",encoding="utf-8") as f:
    wcsv=csv.writer(f); wcsv.writerow(["phq9","OR","lcl","ucl"]); wcsv.writerows(rows)
meta={"chi2":stat,"df":2,"p_nonlin":p,"n":n,"knots":knots,"ref":3.0,"max_phq_observed":float(phq.max())}
json.dump(meta,open(os.path.join(OUT,"meta.json"),"w",encoding="utf8"),ensure_ascii=False,indent=2)
print(meta)
for xv in [0,1,5,8,10,12,15,20,24,27]:
    r=min(rows,key=lambda t:abs(t[0]-xv)); print(r)
