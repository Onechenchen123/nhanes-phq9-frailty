import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv

CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "analytic_all.csv")
df = pd.read_csv(CSV, encoding="utf-8-sig")
df = df[df["phq9"].notna() & df["fi"].notna() & df["BMXBMI"].notna()].copy()

def cube_pos(x):
    return np.maximum(x, 0.0) ** 3

def rcs_cols(x, knots):
    x = np.asarray(x, float)
    k = len(knots)
    t = knots
    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    # Restricted cubic spline nonlinear terms use the first k-2 interior
    # positive-part knots (j = 0 .. k-3); the previous code started at j=1,
    # which made the last basis column identically zero.
    for j in range(0, k - 2):
        c = (cube_pos(x - t[j])
             - cube_pos(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
             + cube_pos(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2]))
        cols.append(c / scale)
    return np.column_stack(cols)

# covariate matrix following tables2.build_X (Model 4), optionally corrected race coding
def covars_fixed(df, corrected_race=False):
    y = (df["fi"] >= 0.25).astype(float).values
    w = df["WTMEC_split"].astype(float).values
    age = df["RIDAGEYR"].astype(float).values
    sex = (df["RIAGENDR"] == 2).astype(float).values
    race = df["RIDRETH1"].astype(float).values
    bmi = df["BMXBMI"].astype(float).values
    edu = (df["DMDEDUC2"] == 5).astype(float).values
    marr = df["DMDMARTL"].isin([1, 6]).astype(float).values
    pir = df["INDFMPIR"].astype(float).values
    pir_miss = np.isnan(pir).astype(float); pir = np.where(np.isnan(pir), np.nanmean(pir), pir)
    smk = df["smoke_curr"].astype(float).values; smk_miss = np.isnan(smk).astype(float); smk = np.nan_to_num(smk, nan=0.0)
    drk = df["drink_ever"].astype(float).values; drk_miss = np.isnan(drk).astype(float); drk = np.nan_to_num(drk, nan=0.0)
    act = df["active_any"].astype(float).values; act_miss = np.isnan(act).astype(float); act = np.nan_to_num(act, nan=0.0)
    if corrected_race:
        race_cols = [("race1", race==1), ("race2", race==2), ("race4", race==4), ("race5", race==5)]
    else:
        race_cols = [("race2", race==2), ("race4", race==4), ("race5", race==5)]
    cov = []
    for nm, v in [("age", age), ("sex", sex)] + [(nm, v.astype(float)) for nm, v in race_cols]:
        cov.append((nm, v))
    for nm, v in [("bmi", bmi), ("edu_college_grad", edu), ("married", marr), ("pir", pir), ("pir_miss", pir_miss),
                  ("smoke", smk), ("smoke_miss", smk_miss), ("drink", drk), ("drink_miss", drk_miss),
                  ("active", act), ("active_miss", act_miss)]:
        cov.append((nm, v))
    return y, w, cov

out = {}
for corrected in (False, True):
    tag = "corrected_race" if corrected else "as_submitted_covars"
    y, w, cov = covars_fixed(df, corrected)
    knots = [0.0, 1.0, 3.0, 12.0]
    B = rcs_cols(df["phq9"].values.astype(float), knots)
    X = np.column_stack([np.ones(len(df)), B] + [v for _, v in cov])
    strata = df["SDMVSTRA"].values.astype(float); psu = df["SDMVPSU"].values.astype(float)
    b, V = sv.design_vcov(X, y, w, strata, psu)
    idx_nl = [2, 3]
    stat, dfree, p_nl = sv.wald(b, V, idx_nl)
    ref = rcs_cols(np.array([3.0]), knots)[0]
    rows = []
    for xv in [0, 1, 5, 8, 10, 15, 20]:
        bx = rcs_cols(np.array([float(xv)]), knots)[0]
        d = np.zeros(X.shape[1]); d[1:4] = bx - ref
        lp = float(d @ b); se = math.sqrt(max(float(d @ V @ d), 0.0))
        rows.append({"phq": xv, "OR": math.exp(lp), "lo": math.exp(lp - 1.96 * se), "hi": math.exp(lp + 1.96 * se)})
    # also per-5-point linear model under design variance
    out[tag] = {"knots": knots, "n": int(len(df)), "p_nonlin_wald_chi2": stat, "df": dfree, "p_nonlin": p_nl,
                "rcs_pred": rows}
    print("\n===", tag, "===")
    print(f"N={len(df)} p_nonlin chi2={stat:.3f} p={p_nl:.4g}")
    for r in rows:
        print(f"PHQ9={r['phq']:>2}: OR={r['OR']:.2f} ({r['lo']:.2f}-{r['hi']:.2f})")
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rev_rcs_results.json"), "w", encoding="utf8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
