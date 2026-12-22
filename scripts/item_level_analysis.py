"""Item-level and symptom-domain explorations (post hoc, design-based Model 4)."""
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE,"out","analytic_all.csv"), encoding="utf-8-sig")
df = df[df["phq9"].notna() & df["fi"].notna() & df["BMXBMI"].notna()].reset_index(drop=True)
# --- bring in the nine raw PHQ items ---
items = [f"DPQ0{i}0" for i in range(1,10)]
frames=[]
for c in "DEFGHIJ":
    path=os.path.join(BASE,"data",f"DPQ_{c}.xpt")
    try: d=pd.read_sas(path,format="xport",encoding="utf-8")
    except UnicodeDecodeError: d=pd.read_sas(path,format="xport",encoding="latin1")
    d.columns=[x.upper() for x in d.columns]
    d["SEQN"]=pd.to_numeric(d["SEQN"],errors="coerce").astype("int64")
    frames.append(d[["SEQN"]+items])
raw=pd.concat(frames,ignore_index=True).drop_duplicates("SEQN")
rec=raw[items].apply(pd.to_numeric, errors="coerce")
# SAS XPORT stores zero as a tiny denormal float; fold it back before recoding
rec=rec.mask(rec.abs() < 1e-30, 0.0)
rec=rec.where(rec.isin([0,1,2,3]))
chk=raw[["SEQN"]].copy(); chk[items]=rec
df["SEQN"]=df["SEQN"].astype("int64")
merged=df.merge(chk,on="SEQN",how="left")
assert merged[items].notna().all().all(), merged[items].isna().sum().to_dict()
diff=(merged[items].sum(axis=1)-merged["phq9"]).abs()
print("N",len(merged),"rows with item sum != total:",int((diff>1e-9).sum()),"max diff",float(diff.max()))
# drop raw cols if rerun
if "DPQ010" in df.columns:
    df=df.drop(columns=[c for c in items if c in df.columns])
df=merged.copy()
df.to_csv(os.path.join(REV,"analytic_all_plus_items.csv"),index=False,encoding="utf-8-sig")

w=df["WTMEC_split"].astype(float).values; y=(df["fi"]>=0.25).astype(float).values
age=df["RIDAGEYR"].astype(float).values; sex=(df["RIAGENDR"]==2).astype(float).values
race=df["RIDRETH1"].astype(float).values; bmi=df["BMXBMI"].astype(float).values
edu=(df["DMDEDUC2"]==5).astype(float).values; marr=df["DMDMARTL"].isin([1,6]).astype(float).values
pir=df["INDFMPIR"].astype(float).values; pir_miss=np.isnan(pir).astype(float); pir_f=np.where(np.isnan(pir),np.nanmean(pir),pir)
smk=df["smoke_curr"].astype(float).values; smk_miss=np.isnan(smk).astype(float); smk_f=np.nan_to_num(smk,nan=0.0)
drk=df["drink_ever"].astype(float).values; drk_miss=np.isnan(drk).astype(float); drk_f=np.nan_to_num(drk,nan=0.0)
act=df["active_any"].astype(float).values; act_miss=np.isnan(act).astype(float); act_f=np.nan_to_num(act,nan=0.0)
COV=np.column_stack([age,sex,(race==1).astype(float),(race==2).astype(float),(race==4).astype(float),(race==5).astype(float),bmi,edu,marr,pir_f,pir_miss,smk_f,smk_miss,drk_f,drk_miss,act_f,act_miss])
strata=df["SDMVSTRA"].astype(float).values; psu=df["SDMVPSU"].astype(float).values

def fit(exposures,names=None):
    cols=[np.ones(len(df))]+[np.asarray(e,float) for e in exposures]+[COV[:,i] for i in range(COV.shape[1])]
    X=np.column_stack(cols)
    b,V=sv.design_vcov(X,y,w,strata,psu)
    out=[]
    for i,nm in enumerate(names or []):
        idx=1+i; ci=sv.or_ci(b,V,idx); out.append({"term":nm,"OR":ci[0],"lo":ci[1],"hi":ci[2],"beta":float(b[idx]),"se":float(math.sqrt(V[idx,idx]))})
    return out,b,V

res={"n":int(len(df)),"items":items,"per_item":{},"domains":{},"item_distribution":{}}
# item distribution
for it in items:
    s=df[it].astype(float)
    res["item_distribution"][it]={str(k):int((s==k).sum()) for k in [0,1,2,3]}
    res["item_distribution"][it]["weighted_mean"]=float(np.sum(w*s)/np.sum(w))

# single-item models (one at a time), exposure per 1 point
for it in items:
    o,b,V=fit([df[it].astype(float).values],["item_per_point"])
    res["per_item"][it]={"single_item":o[0],
                         "prevalence_score_ge1_weighted":float(np.sum(w*(df[it].astype(float).values>=1))/np.sum(w)),
                         "prevalence_score_ge2_weighted":float(np.sum(w*(df[it].astype(float).values>=2))/np.sum(w))}
    print("single",it,o[0],flush=True)

# all nine mutually adjusted (conditional associations)
multi={it:df[it].astype(float).values for it in items}
o,b,V=fit([multi[it] for it in items],items)
for row in o: res["per_item"][row["term"]]["mutually_adjusted_all_items"]=row
print("mutual done",flush=True)

# domains: a priori labels (not factor-analysed)
aff=["DPQ010","DPQ020","DPQ060","DPQ090"] # anhedonia, low mood, worthlessness, suicidal ideation
som=["DPQ030","DPQ040","DPQ050","DPQ070","DPQ080"] # sleep, energy, appetite, concentration, psychomotor
for c in aff+som: df[c]=df[c].astype(float)
df["aff_sum"]=df[aff].sum(axis=1); df["som_sum"]=df[som].sum(axis=1)
sd_aff=float(df["aff_sum"].std()); sd_som=float(df["som_sum"].std())
sd_aff_w=float(np.sqrt(np.average((df["aff_sum"]-np.average(df["aff_sum"],weights=w))**2,weights=w)))
sd_som_w=float(np.sqrt(np.average((df["som_sum"]-np.average(df["som_sum"],weights=w))**2,weights=w)))
res["domains"]["definitions"]={"affective":aff,"somatic":som,"sd_unweighted_aff":sd_aff,"sd_unweighted_som":sd_som,"sd_weighted_aff":sd_aff_w,"sd_weighted_som":sd_som_w}
# each domain alone per raw point and per SD (unweighted sd)
for nm,arr,sd in [("affective",df["aff_sum"].values,sd_aff),("somatic",df["som_sum"].values,sd_som)]:
    o1,_,_=fit([arr],[nm+"_per_point"]); o2,_,_=fit([arr/sd],[nm+"_per_SD"])
    res["domains"][nm+"_alone"]={"per_point":o1[0],"per_SD":o2[0]}
# both domains together, per raw point
o,_,_=fit([df["aff_sum"].values,df["som_sum"].values],["affective_per_point","somatic_per_point"])
res["domains"]["both_together_per_point"]=o
# both per SD together
o,_,_=fit([df["aff_sum"].values/sd_aff, df["som_sum"].values/sd_som],["affective_per_SD","somatic_per_SD"])
res["domains"]["both_together_per_SD"]=o
# also weighted SD standardization
o,_,_=fit([df["aff_sum"].values/sd_aff_w, df["som_sum"].values/sd_som_w],["affective_per_weightedSD","somatic_per_weightedSD"])
res["domains"]["both_together_per_weightedSD"]=o
for k,v in res["domains"].items():
    if isinstance(v,list): print(k,[(r["term"],round(r["OR"],3),round(r["lo"],2),round(r["hi"],2)) for r in v],flush=True)
# weighted means/sds summary
res["domains"]["summary"]={"mean_aff_unweighted":float(df.aff_sum.mean()),"mean_som_unweighted":float(df.som_sum.mean()),"mean_aff_weighted":float(np.average(df.aff_sum,weights=w)),"mean_som_weighted":float(np.average(df.som_sum,weights=w))}
with open(os.path.join(REV,"results","rev_items_results.json"),"w",encoding="utf8") as f: json.dump(res,f,ensure_ascii=False,indent=2)
print("saved")
