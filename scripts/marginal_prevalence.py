"""Model-standardised (g-computation) adjusted marginal frailty prevalence and prevalence ratios
from the fully adjusted RCS model (design-based covariance)."""
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE,"out","analytic_all.csv"),encoding="utf-8-sig")
df = df[df["phq9"].notna() & df["fi"].notna() & df["BMXBMI"].notna()].reset_index(drop=True)
n=len(df); y=(df.fi>=0.25).astype(float).values; w=df.WTMEC_split.astype(float).values
strata=df.SDMVSTRA.astype(float).values; psu=df.SDMVPSU.astype(float).values
knots=[0.0,1.0,3.0,12.0]
def cp(x): return np.maximum(x,0.0)**3
def rcs(x):
    x=np.asarray(x,float); t=knots; cols=[x]
    for j in range(0,len(t)-2):
        c=cp(x-t[j])-cp(x-t[-2])*(t[-1]-t[j])/(t[-1]-t[-2])+cp(x-t[-1])*(t[-2]-t[j])/(t[-1]-t[-2])
        cols.append(c/(t[-1]-t[0])**2)
    return np.column_stack(cols)
# covariates corrected race (ref NHW=3)
age=df.RIDAGEYR.astype(float).values; sex=(df.RIAGENDR==2).astype(float).values; race=df.RIDRETH1.astype(float).values
bmi=df.BMXBMI.astype(float).values; edu=(df.DMDEDUC2==5).astype(float).values; marr=df.DMDMARTL.isin([1,6]).astype(float).values
pir=df.INDFMPIR.astype(float).values; pir_miss=np.isnan(pir).astype(float); pir_f=np.where(np.isnan(pir),np.nanmean(pir),pir)
smk=df.smoke_curr.astype(float).values; smk_miss=np.isnan(smk).astype(float); smk_f=np.nan_to_num(smk,nan=0.0)
drk=df.drink_ever.astype(float).values; drk_miss=np.isnan(drk).astype(float); drk_f=np.nan_to_num(drk,nan=0.0)
act=df.active_any.astype(float).values; act_miss=np.isnan(act).astype(float); act_f=np.nan_to_num(act,nan=0.0)
COV=np.column_stack([age,sex,(race==1).astype(float),(race==2).astype(float),(race==4).astype(float),(race==5).astype(float),bmi,edu,marr,pir_f,pir_miss,smk_f,smk_miss,drk_f,drk_miss,act_f,act_miss])
B0=rcs(df.phq9.astype(float).values)
X=np.column_stack([np.ones(n),B0,COV])
b,V=sv.design_vcov(X,y,w,strata,psu)
def expit(eta): return 1/(1+np.exp(-np.clip(eta,-35,35)))
def g_and_grad(xq):
    Z=np.column_stack([np.ones(n),rcs(np.full(n,float(xq))),COV])
    eta=Z@b; p=expit(eta); denom=np.sum(w)
    g=float(np.sum(w*p)/denom)
    grad=(w*p*(1-p))@Z/denom
    return g,grad
ref=3.0
gref,dref=g_and_grad(ref)
rows=[]
for xq in [0,1,3,5,8,10,12,15,20]:
    g,dg=g_and_grad(xq)
    se_g=math.sqrt(max(float(dg@V@dg),0.0))
    # log prevalence ratio vs PHQ=3
    dlog=dg/g-dref/gref
    se_log=math.sqrt(max(float(dlog@V@dlog),0.0)); logpr=math.log(g/gref)
    row={"PHQ9":xq,"std_prev_percent":100*g,"prev_lo":100*max(0,g-1.96*se_g),"prev_hi":100*(g+1.96*se_g),
         "PR_vs_PHQ3":math.exp(logpr),"PR_lo":math.exp(logpr-1.96*se_log),"PR_hi":math.exp(logpr+1.96*se_log)}
    rows.append(row); print(row,flush=True)
obs=float(np.sum(w*y)/np.sum(w))
print("observed weighted prevalence %.4f; model standardized at observed mix? ref only"%obs)
with open(os.path.join(REV,"results","rev_marginal_results.json"),"w",encoding="utf8") as f: json.dump({"observed_weighted_prevalence":obs,"rows":rows},f,ensure_ascii=False,indent=2)
