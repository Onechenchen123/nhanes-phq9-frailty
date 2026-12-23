# -*- coding: utf-8 -*-
"""Additional post-feedback sensitivity analyses (2026-12-22):
1) restricted FI removing functional/general self-rated/sleep items
2) continuous FI as outcome (survey-weighted linear regression)
3) alternative RCS knot placements
"""
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
RESULTS = os.path.join(ROOT, "results")
df = pd.read_csv(os.path.join(OUT, "analytic_all.csv"), encoding="utf-8-sig")
n = len(df)
w = df["WTMEC_split"].astype(float).values
phq = df["phq9"].astype(float).values
strata = df["SDMVSTRA"].astype(float).values
psu = df["SDMVPSU"].astype(float).values
age = df["RIDAGEYR"].astype(float).values
sex = (df["RIAGENDR"] == 2).astype(float).values
race = df["RIDRETH1"].astype(float).values
bmi = df["BMXBMI"].astype(float).values
edu = (df["DMDEDUC2"] == 5).astype(float).values
marr = df["DMDMARTL"].isin([1, 6]).astype(float).values
pir = df["INDFMPIR"].astype(float).values
pir_miss = np.isnan(pir).astype(float)
pir = np.where(np.isnan(pir), np.nanmean(pir), pir)
smk = df["smoke_curr"].astype(float).values
smk_miss = np.isnan(smk).astype(float)
smk = np.nan_to_num(smk, nan=0.0)
drk = df["drink_ever"].astype(float).values
drk_miss = np.isnan(drk).astype(float)
drk = np.nan_to_num(drk, nan=0.0)
act = df["active_any"].astype(float).values
act_miss = np.isnan(act).astype(float)
act = np.nan_to_num(act, nan=0.0)

Xcov = np.column_stack([
    np.ones(n), phq / 5.0, age, sex,
    (race == 1).astype(float), (race == 2).astype(float),
    (race == 4).astype(float), (race == 5).astype(float),
    bmi, edu, marr, pir, pir_miss, smk, smk_miss, drk, drk_miss, act, act_miss,
])

PFQ = [f"PFQ061{x}" for x in "ABCDEFGHIJKLMNOPQRST"]
MCQ = ["MCQ160A","MCQ160B","MCQ160C","MCQ160D","MCQ160E","MCQ160F","MCQ160G","MCQ160K","MCQ160L","MCQ160M","MCQ053"]
ITEMS = PFQ + MCQ + ["CDQ010","CDQ008","DIQ010","HUQ010","SLQ050","KIQ005","KIQ010","BPQ020","BPQ090D","HOD050","WHQ030"]
assert len(ITEMS) == 42
SELF_GENERAL = ["HUQ010","SLQ050","HOD050","WHQ030"]

def fit_outcome(y):
    b, V = sv.design_vcov(Xcov, y, w, strata, psu)
    return sv.or_ci(b, V, 1)

def restricted_fi(keep):
    mat = df[keep].apply(pd.to_numeric, errors="coerce")
    nvalid = mat.notna().sum(axis=1)
    f = mat.sum(axis=1, min_count=1) / nvalid
    min_needed = int(math.ceil(0.8 * len(keep)))
    return f, nvalid >= min_needed, nvalid, min_needed

res = {}
y0 = (df["fi"].astype(float).values >= 0.25).astype(float)
res["original_42"] = dict(or_ci=fit_outcome(y0), n=n, prevalence=float(w[y0 == 1].sum() / w.sum()))
print("original 42-item FI: N", n, "events", int(y0.sum()), "weighted prev %.3f" % (w[y0==1].sum()/w.sum()), "OR per5", res["original_42"]["or_ci"])

keepA = [x for x in ITEMS if x not in SELF_GENERAL]
fA, okA, nvA, minA = restricted_fi(keepA)
yA = ((fA >= 0.25) & okA).astype(float)
XA = Xcov[okA]
b, V = sv.design_vcov(XA, yA[okA], w[okA], strata[okA], psu[okA])
res["restricted_38"] = dict(excluded=SELF_GENERAL, min_computable=minA, n=int(okA.sum()), events=int(yA.sum()), or_ci=sv.or_ci(b,V,1), prevalence=float(w[okA][yA[okA]==1].sum()/w[okA].sum()))
print("A exclude HUQ010,SLQ050,HOD050,WHQ030 (keep38; require>=%d): N=%d events=%d prev=%.3f ORper5=" % (minA, okA.sum(), yA.sum(), res["restricted_38"]["prevalence"]), res["restricted_38"]["or_ci"])

keepB = [x for x in keepA if x not in PFQ]
fB, okB, nvB, minB = restricted_fi(keepB)
yB = ((fB >= 0.25) & okB).astype(float)
XB = Xcov[okB]
bB, VB = sv.design_vcov(XB, yB[okB], w[okB], strata[okB], psu[okB])
res["restricted_18"] = dict(excluded=PFQ + SELF_GENERAL, kept=keepB, min_computable=minB, n=int(okB.sum()), events=int(yB.sum()), or_ci=sv.or_ci(bB,VB,1), prevalence=float(w[okB][yB[okB]==1].sum()/w[okB].sum()))
print("B exclude 20 ADL + general self-rated/sleep (keep18; require>=%d): N=%d events=%d prev=%.3f ORper5=" % (minB, okB.sum(), yB.sum(), res["restricted_18"]["prevalence"]), res["restricted_18"]["or_ci"])

fi = df["fi"].astype(float).values
bl, Vl = sv.design_vcov_ls(Xcov, fi, w, strata, psu)
se = math.sqrt(float(Vl[1,1]))
res["continuous_fi"] = dict(n=n, beta_per5=float(bl[1]), se=float(se), lo=float(bl[1]-1.96*se), hi=float(bl[1]+1.96*se), beta_per_point=float(bl[1]/5))
print("Continuous FI: beta per5 %.5f (%.5f, %.5f); per point %.5f; se %.5f" % (bl[1], bl[1]-1.96*se, bl[1]+1.96*se, bl[1]/5, se))

def cube_pos(x):
    return np.maximum(x, 0.0) ** 3

def rcs_cols(x, knots):
    x = np.asarray(x, float); t = list(knots); k = len(t)
    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    for j in range(0, k - 2):
        c = (cube_pos(x - t[j]) - cube_pos(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2]) + cube_pos(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2]))
        cols.append(c / scale)
    return np.column_stack(cols)

knot_sets = {}
# The unweighted 5th/35th percentiles coincide at zero because of the zero mass,
# so sensitivity knots are distinct placements spanning the observed range instead
# of naively duplicating quantiles.
knot_sets["Primary: 4 knots [0,1,3,12]"] = [0.0, 1.0, 3.0, 12.0]
knot_sets["Alternative 4 knots [0,1,5,12]"] = [0.0, 1.0, 5.0, 12.0]
knot_sets["Alternative 3 knots [0,3,12]"] = [0.0, 3.0, 12.0]
knot_sets["Alternative 5 knots [0,1,3,8,12]"] = [0.0, 1.0, 3.0, 8.0, 12.0]
knot_sets["Alternative 4 knots [1,5,10,15]"] = [1.0, 5.0, 10.0, 15.0]

res["knots"] = {}
for label, knots in knot_sets.items():
    B = rcs_cols(phq, knots)
    X = np.column_stack([np.ones(n), B, Xcov[:, 2:]])
    b, V = sv.design_vcov(X, y0, w, strata, psu)
    nbasis = B.shape[1]
    idx_nl = list(range(2, 1 + nbasis))
    stat, dfree, pnl = sv.wald(b, V, idx_nl)
    bx_ref = rcs_cols(np.array([3.0]), knots)[0]
    rows = {}
    for xv in [0, 1, 5, 10, 20]:
        bx = rcs_cols(np.array([float(xv)]), knots)[0]
        d = np.zeros(X.shape[1]); d[1:1 + nbasis] = bx - bx_ref
        lp = float(d @ b); se = math.sqrt(max(float(d @ V @ d), 0.0))
        rows[str(xv)] = [math.exp(lp), math.exp(lp - 1.96 * se), math.exp(lp + 1.96 * se)]
    res["knots"][label] = dict(knots=knots, chi2=float(stat), df=int(dfree), p=float(pnl), OR_vs3=rows)
    print("KNOTS", [round(x,2) for x in knots], "chi2=%.3f df=%d p=%.3g" % (stat, dfree, pnl))
    print("   OR(0,1,5,10,20) vs3:", {k:[round(z,2) for z in v] for k,v in rows.items()})

with open(os.path.join(RESULTS, "extra_sensitivity_results.json"), "w", encoding="utf8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("saved results")
