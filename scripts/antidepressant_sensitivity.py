import os, sys, re, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE, "out", "analytic_all.csv"), encoding="utf-8-sig")
seq = set(df["SEQN"].astype("int64"))
PAT = re.compile(r"TRIPTYL|FLUOXET|SERTRAL|PAROXET|CITALOPRAM|VENLAFAX|DULOXET|BUPROPION|MIRTAZAP|TRAZODON|VILAZODON|VORTIOXET|MILNACIPRAN|NEFAZODON|AMOXAPINE|MAPROTIL|PHENELZINE|TRANYLCYPROM|ISOCARBOXAZID|MOCLOBEMID|AGOMELATIN|DOSULEPIN|DOSEPIN")
frames = []
for c in "DEFGHIJ":
    path = os.path.join(BASE, "data", f"RXQ_RX_{c}.xpt")
    try:
        d = pd.read_sas(path, format="xport", encoding="utf-8")
    except UnicodeDecodeError:
        d = pd.read_sas(path, format="xport", encoding="latin1")
    d["cycle"] = c
    frames.append(d[["SEQN", "RXDUSE", "RXDDRUG", "cycle"]])
rx = pd.concat(frames, ignore_index=True)
rx["SEQN"] = pd.to_numeric(rx["SEQN"], errors="coerce").astype("Int64")
rx = rx[rx["SEQN"].isin(seq)].copy()
rx["drug"] = rx["RXDDRUG"].fillna("").astype(str).str.upper()
rx["anti_row"] = rx["drug"].str.contains(PAT)
anti_seq = set(rx.loc[rx["anti_row"], "SEQN"].dropna().astype("int64").unique())
df["anti_row"] = df["SEQN"].astype("int64").isin(anti_seq).astype(int)
# Person-level RX status summary
g = rx.groupby("SEQN").agg(nrows=("SEQN","size"), any_anti=("anti_row","max"), any_rxduse1=("RXDUSE", lambda s: (s==1).any()), rxduse_vals=("RXDUSE", lambda s: tuple(sorted(set(int(v) for v in s.dropna())))))
df["any_rx_record"] = df["SEQN"].astype("int64").isin(set(g.index.astype("int64"))).astype(int)
# exposure = any antidepressant recorded; all 11311 have RX record, check RXDUSE unknown
print("N:", len(df), "with any RX row:", int(df.any_rx_record.sum()))
print("RXDUSE values among RX rows:", rx["RXDUSE"].value_counts(dropna=False).to_dict())
print("persons with any antidepressant:", int(df.anti_row.sum()), f"({df.anti_row.mean()*100:.2f}%)")
# weighted prevalence using WTMEC_split
w = df["WTMEC_split"].astype(float).values
anti = df["anti_row"].astype(float).values
print("weighted antidepressant use: %.2f%%" % (100*np.sum(w*anti)/np.sum(w)))
print("antidepressant use by PHQ>=10: %.1f%% vs %.1f%%" % (100*anti[df.phq9>=10].mean(), 100*anti[df.phq9<10].mean()))

def fit(rows_df, cov_mode="original", add_anti=False, restrict=None):
    d = rows_df if restrict is None else rows_df[restrict(rows_df)].copy()
    y = (d["fi"] >= 0.25).astype(float).values
    w = d["WTMEC_split"].astype(float).values
    phq = d["phq9"].astype(float).values
    age = d["RIDAGEYR"].astype(float).values
    sex = (d["RIAGENDR"] == 2).astype(float).values
    race = d["RIDRETH1"].astype(float).values
    bmi = d["BMXBMI"].astype(float).values
    edu = (d["DMDEDUC2"] == 5).astype(float).values
    marr = d["DMDMARTL"].isin([1, 6]).astype(float).values
    pir = d["INDFMPIR"].astype(float).values
    pir_miss = np.isnan(pir).astype(float); pir = np.where(np.isnan(pir), np.nanmean(pir), pir)
    smk = d["smoke_curr"].astype(float).values; smk_miss = np.isnan(smk).astype(float); smk = np.nan_to_num(smk, nan=0.0)
    drk = d["drink_ever"].astype(float).values; drk_miss = np.isnan(drk).astype(float); drk = np.nan_to_num(drk, nan=0.0)
    act = d["active_any"].astype(float).values; act_miss = np.isnan(act).astype(float); act = np.nan_to_num(act, nan=0.0)
    cols = [np.ones(len(d)), phq/5.0, age, sex]
    names = ["intercept","PHQ5","age","sex"]
    if cov_mode == "original":
        rc = [("race2", race==2), ("race4", race==4), ("race5", race==5)]
    else:
        rc = [("race1", race==1), ("race2", race==2), ("race4", race==4), ("race5", race==5)]
    for nm,v in rc: cols.append(v.astype(float)); names.append(nm)
    for nm,v in [("bmi",bmi),("edu_college_grad",edu),("married",marr),("pir",pir),("pir_miss",pir_miss),("smoke",smk),("smoke_miss",smk_miss),("drink",drk),("drink_miss",drk_miss),("active",act),("active_miss",act_miss)]:
        cols.append(v); names.append(nm)
    if add_anti:
        cols.append(d["anti_row"].astype(float).values); names.append("antidepressant")
    X = np.column_stack(cols)
    b,V = sv.design_vcov(X,y,w,d["SDMVSTRA"].values.astype(float),d["SDMVPSU"].values.astype(float))
    out = {}
    for nm in ["PHQ5","antidepressant"]:
        if nm in names:
            i=names.index(nm); out[nm]=sv.or_ci(b,V,i)
    return out, len(d)

res = {}
res["M4_original"] = fit(df,"original",False)[0]
res["M4_original_plus_anti"] = fit(df,"original",True)[0]
res["M4_corrected_race"] = fit(df,"corrected",False)[0]
res["M4_corrected_race_plus_anti"] = fit(df,"corrected",True)[0]
# additional: never-users only; users only descriptive
res["M4_corrected_nonthreshold_5_9_10plus"] = {}
for nm,expr in [("PHQ5",None)]: pass
for k,v in res.items():
    print("\n",k)
    if isinstance(v,dict):
        for nm,val in v.items():
            if isinstance(val,tuple): print(f"  {nm}: OR={val[0]:.3f} ({val[1]:.2f}-{val[2]:.2f})")
with open(os.path.join(REV,"results","rev_antidep_results.json"),"w",encoding="utf8") as f: json.dump(res,f,ensure_ascii=False,indent=2)
df.to_csv(os.path.join(REV,"analytic_all_plus_antidep.csv"),index=False,encoding="utf-8-sig")
