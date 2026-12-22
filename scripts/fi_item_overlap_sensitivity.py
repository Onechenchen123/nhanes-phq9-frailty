import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE, "out", "analytic_all.csv"), encoding="utf-8-sig")
PFQ = [f"PFQ061{x}" for x in "ABCDEFGHIJKLMNOPQRST"]
MCQ = ["MCQ160A","MCQ160B","MCQ160C","MCQ160D","MCQ160E","MCQ160F","MCQ160G","MCQ160K","MCQ160L","MCQ160M","MCQ053"]
ITEMS = PFQ + MCQ + ["CDQ010","CDQ008","DIQ010","HUQ010","SLQ050","KIQ005","KIQ010","BPQ020","BPQ090D","HOD050","WHQ030"]
assert len(ITEMS)==42
w = df["WTMEC_split"].astype(float).values
y0 = (df["fi"]>=0.25).astype(float).values
phq = df["phq9"].astype(float).values
age = df["RIDAGEYR"].astype(float).values
sex = (df["RIAGENDR"]==2).astype(float).values
race = df["RIDRETH1"].astype(float).values
bmi = df["BMXBMI"].astype(float).values
edu = (df["DMDEDUC2"]==5).astype(float).values
marr = df["DMDMARTL"].isin([1,6]).astype(float).values
pir = df["INDFMPIR"].astype(float).values; pir_miss=np.isnan(pir).astype(float); pir=np.where(np.isnan(pir),np.nanmean(pir),pir)
smk=df["smoke_curr"].astype(float).values; smk_miss=np.isnan(smk).astype(float); smk=np.nan_to_num(smk,nan=0.0)
drk=df["drink_ever"].astype(float).values; drk_miss=np.isnan(drk).astype(float); drk=np.nan_to_num(drk,nan=0.0)
act=df["active_any"].astype(float).values; act_miss=np.isnan(act).astype(float); act=np.nan_to_num(act,nan=0.0)
def fit_y(y, extra=None, extra_name=None):
    cols=[np.ones(len(df)),phq/5.0,age,sex,(race==1).astype(float),(race==2).astype(float),(race==4).astype(float),(race==5).astype(float),bmi,edu,marr,pir,pir_miss,smk,smk_miss,drk,drk_miss,act,act_miss]
    names=["int","PHQ5","age","sex","race1","race2","race4","race5","bmi","edu","marr","pir","pir_miss","smk","smk_miss","drk","drk_miss","act","act_miss"]
    if extra is not None: cols.append(extra.astype(float)); names.append(extra_name)
    X=np.column_stack(cols)
    b,V=sv.design_vcov(X,y,w,df["SDMVSTRA"].values.astype(float),df["SDMVPSU"].values.astype(float))
    return sv.or_ci(b,V,names.index("PHQ5")), b,V
base_ci,_,_=fit_y(y0)
res={"original_fi_42":base_ci}
for drop in [["SLQ050"],["HOD050"],["SLQ050","HOD050"]]:
    keep=[c for c in ITEMS if c not in drop]
    mat=df[keep].apply(pd.to_numeric,errors="coerce")
    nvalid=mat.notna().sum(axis=1)
    fi_new=mat.sum(axis=1,min_count=1)/nvalid
    y=(fi_new>=0.25).astype(float).values
    ci,b,V=fit_y(y)
    key="drop_"+("_".join(drop))
    res[key]={"ci":ci,"n":len(df),"min_valid":int(nvalid.min()),"prevalence":float(np.sum(w*y)/np.sum(w))}
    print(f"{key}: OR={ci[0]:.3f} ({ci[1]:.2f}-{ci[2]:.2f}) prefrail? frailty prev weighted {np.sum(w*y)/np.sum(w)*100:.1f}% min_valid {nvalid.min()}")
print("original:",base_ci)
with open(os.path.join(REV,"results","rev_fi_overlap_results.json"),"w",encoding="utf8") as f: json.dump(res,f,ensure_ascii=False,indent=2)
