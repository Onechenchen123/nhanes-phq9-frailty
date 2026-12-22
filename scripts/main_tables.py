"""Table 2（设计效应方差版，M1–M4）+ 稳健性分析。

产出:
  out/table2_design.md / .csv   —— 设计效应方差的 OR
  out/robustness.md             —— 年龄 60-79、排除 PHQ-9=0、分周期、FI 逐条剔除
"""
import math
import os
import numpy as np
import pandas as pd

import survey_var as sv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
df0 = pd.read_csv(os.path.join(OUT, "analytic_all.csv"))
df0 = df0[df0["phq9"].notna() & df0["fi"].notna() & df0["BMXBMI"].notna()].copy()

FI_ITEMS = [c for c in df0.columns if c.startswith(("PFQ061", "MCQ160", "MCQ053", "CDQ0", "DIQ010",
                                                    "HUQ010", "SLQ050", "KIQ0", "BPQ0", "HOD050", "WHQ030"))]


def design(df):
    X_parts = []
    return df


def base_arrays(df):
    y = (df["fi"] >= 0.25).astype(float).values
    w = df["WTMEC_split"].astype(float).fillna(0.0).values
    phq = df["phq9"].astype(float).values
    age = df["RIDAGEYR"].astype(float).values
    sex = (df["RIAGENDR"] == 2).astype(float).values
    race = df["RIDRETH1"].astype(float).values
    bmi = df["BMXBMI"].astype(float).values
    edu = (df["DMDEDUC2"] == 5).astype(float).values
    marr = df["DMDMARTL"].isin([1, 6]).astype(float).values
    pir = df["INDFMPIR"].astype(float).values
    pir_miss = np.isnan(pir).astype(float)
    pir = np.where(np.isnan(pir), np.nanmean(pir), pir)
    smk = df["smoke_curr"].astype(float).values if "smoke_curr" in df else np.zeros(len(df))
    smk_miss = np.isnan(smk).astype(float)
    smk = np.where(np.isnan(smk), 0.0, smk)
    drk = df["drink_ever"].astype(float).values if "drink_ever" in df else np.zeros(len(df))
    drk_miss = np.isnan(drk).astype(float)
    drk = np.where(np.isnan(drk), 0.0, drk)
    act = df["active_any"].astype(float).values if "active_any" in df else np.zeros(len(df))
    act_miss = np.isnan(act).astype(float)
    act = np.where(np.isnan(act), 0.0, act)
    strata = df["SDMVSTRA"].astype(float).values
    psu = df["SDMVPSU"].astype(float).values
    return dict(y=y, w=w, phq=phq, age=age, sex=sex, race=race, bmi=bmi, edu=edu, marr=marr,
                pir=pir, pir_miss=pir_miss, smk=smk, smk_miss=smk_miss, drk=drk,
                drk_miss=drk_miss, act=act, act_miss=act_miss, strata=strata, psu=psu)


def build_X(A, exposure, model):
    cols = [np.ones(len(A["y"]))]
    names = ["intercept"]
    expo_idx = []
    if exposure == "per5":
        cols.append(A["phq"] / 5.0)
        names.append("PHQ5")
    elif exposure == "cat":
        for k, (lo, hi) in enumerate([(5, 9), (10, 14), (15, 99)], start=1):
            cols.append(((A["phq"] >= lo) & (A["phq"] <= hi)).astype(float))
            names.append(f"cat{k}")
    else:
        cols.append((A["phq"] >= 10).astype(float))
        names.append("dep")
    expo_idx = list(range(1, len(cols)))
    if model >= 2:
        for nm, v in [("age", A["age"]), ("sex", A["sex"])]:
            cols.append(v)
            names.append(nm)
        for nm, v in [("race1", (A["race"] == 1).astype(float)),
                      ("race2", (A["race"] == 2).astype(float)),
                      ("race4", (A["race"] == 4).astype(float)),
                      ("race5", (A["race"] == 5).astype(float))]:
            cols.append(v)
            names.append(nm)
    if model >= 3:
        for nm, v in [("bmi", A["bmi"]), ("edu", A["edu"]), ("married", A["marr"]),
                      ("pir", A["pir"]), ("pir_miss", A["pir_miss"])]:
            cols.append(v)
            names.append(nm)
    if model >= 4:
        for nm, v in [("smoke", A["smk"]), ("smoke_miss", A["smk_miss"]),
                      ("drink", A["drk"]), ("drink_miss", A["drk_miss"]),
                      ("active", A["act"]), ("active_miss", A["act_miss"])]:
            cols.append(v)
            names.append(nm)
    return np.column_stack(cols), names, expo_idx


def fit_design(df, exposure, model):
    A = base_arrays(df)
    X, names, expo_idx = build_X(A, exposure, model)
    b, V = sv.design_vcov(X, A["y"], A["w"], A["strata"], A["psu"])
    # 朴素方差做 DEFF 比较
    XtWX = X.T @ (X * (A["w"] * 0.25)[:, None])
    return b, V, names, expo_idx


def row_or(df, exposure, model):
    b, V, names, expo_idx = fit_design(df, exposure, model)
    out = []
    for k in expo_idx:
        o, lo, hi = sv.or_ci(b, V, k)
        out.append((names[k], o, lo, hi))
    return out


def design_vs_naive(df, exposure, model, idx):
    A = base_arrays(df)
    X, names, expo_idx = build_X(A, exposure, model)
    b, V = sv.design_vcov(X, A["y"], A["w"], A["strata"], A["psu"])
    # pseudo-ML 朴素
    from numpy.linalg import pinv
    mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    Wm = A["w"] * mu * (1 - mu)
    Hinv = pinv(X.T @ (X * Wm[:, None]))
    r = A["y"] - mu
    Vn = Hinv @ (X.T @ (X * ((A["w"] ** 2) * (r ** 2))[:, None])) @ Hinv
    return float(V[idx, idx] / Vn[idx, idx])


# ---------- Table 2 (design-based) ----------
rows = []
cats = [("per5", "PHQ-9, per 5 points"), ("cat", "PHQ-9 5-9 vs 0-4"),
        ("cat", "PHQ-9 10-14 vs 0-4"), ("cat", "PHQ-9 >=15 vs 0-4"),
        ("binary", "PHQ-9 >=10 vs <10")]
for expo, label in cats:
    cells = []
    for model in (1, 2, 3, 4):
        res = row_or(df0, expo, model)
        key = label.split(" vs")[0]
        pick = None
        if expo == "per5":
            pick = res[0]
        elif expo == "binary":
            pick = res[0]
        else:
            k = {"PHQ-9 5-9": 0, "PHQ-9 10-14": 1, "PHQ-9 >=15": 2}[key]
            pick = res[k]
        o, lo, hi = pick[1], pick[2], pick[3]
        cells.append("%.2f (%.2f-%.2f)" % (o, lo, hi))
    rows.append([label] + cells)

t2 = pd.DataFrame(rows, columns=["Exposure", "Model 1", "Model 2", "Model 3", "Model 4"])
t2.to_csv(os.path.join(OUT, "table2_design.csv"), index=False, encoding="utf-8-sig")

# DEFF（每 5 分，M3 / M4）
A = base_arrays(df0)
Xm3, nm3, e3 = build_X(A, "per5", 3)
deff_m3 = design_vs_naive(df0, "per5", 3, e3[0])
Xm4, nm4, e4 = build_X(A, "per5", 4)
deff_m4 = design_vs_naive(df0, "per5", 4, e4[0])

with open(os.path.join(OUT, "table2_design.md"), "w", encoding="utf-8") as f:
    f.write("# Table 2. Weighted logistic regression for frailty (FI>=0.25), design-based variance\n\n")
    f.write("Model 1: unadjusted. Model 2: age, sex, race/ethnicity. "
            "Model 3: + education, marital status, family income-to-poverty ratio, BMI. "
            "Model 4: + current smoking, alcohol drinking, any recreational physical activity.\n\n")
    f.write("| Exposure | Model 1 OR (95% CI) | Model 2 | Model 3 | Model 4 |\n")
    f.write("|---|---|---|---|---|\n")
    for _, r in t2.iterrows():
        f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    f.write(f"\n- 方差：Taylor 线性化（SDMVSTRA/SDMVPSU，层内 PSU 合计的影响函数）。"
            f"设计效应对「每 5 分」系数：M3 DEFF = {deff_m3:.2f}，M4 DEFF = {deff_m4:.2f}。\n")
    f.write("- N = %d，%d 个周期，权重 WTMEC2YR/7。\n" % (len(df0), df0["cycle"].nunique()))

print(t2.to_string(index=False))
print("DEFF M3=%.2f M4=%.2f" % (deff_m3, deff_m4))

# ---------- 稳健性 ----------
rob = []
# 1) 年龄 60-79
sub = df0[df0["RIDAGEYR"].between(60, 79)]
o = row_or(sub, "per5", 4)[0]
rob.append(("仅 60–79 岁（N=%d）" % len(sub), "%.2f (%.2f-%.2f)" % (o[1], o[2], o[3])))

# 2) 排除 PHQ-9 = 0
sub = df0[df0["phq9"] > 0]
o = row_or(sub, "per5", 4)[0]
rob.append(("排除 PHQ-9=0（N=%d）" % len(sub), "%.2f (%.2f-%.2f)" % (o[1], o[2], o[3])))

# 3) 分周期（M3，每 5 分；设计方差在单周期内仍可用）
per_cycle = []
for c, g in df0.groupby("cycle"):
    o = row_or(g, "per5", 3)[0]
    per_cycle.append((c, len(g), "%.2f (%.2f-%.2f)" % (o[1], o[2], o[3])))
for c, nn, s in per_cycle:
    rob.append((f"仅 {c} 周期（N={nn}）", s))

# 4) FI 逐条剔除（每次去掉 1 项重算 FI，M3，每 5 分）
base_items = [c for c in FI_ITEMS if c in df0.columns]
ors = []
for drop in base_items:
    items = [c for c in base_items if c != drop]
    mat = df0[items].apply(pd.to_numeric, errors="coerce")
    nvalid = mat.notna().sum(axis=1)
    fi = mat.sum(axis=1, min_count=1) / nvalid
    fi = fi.where(nvalid >= 0.8 * len(items))
    tmp = df0.copy()
    tmp["fi"] = fi
    tmp = tmp[tmp["fi"].notna()]
    if len(tmp) < 5000:
        continue
    b, V, names, expo_idx = fit_design(tmp, "per5", 3)
    se = math.sqrt(max(V[expo_idx[0], expo_idx[0]], 0))
    ors.append(math.exp(min(30, b[expo_idx[0]])))
rob.append(("FI 逐条剔除（%d 次重算，M3）" % len(ors),
            "OR 范围 %.2f–%.2f，中位 %.2f" % (min(ors), max(ors), float(np.median(ors)))))

with open(os.path.join(OUT, "robustness.md"), "w", encoding="utf-8") as f:
    f.write("# 稳健性分析（每 5 分 PHQ-9 对衰弱的 OR，均用设计效应方差）\n\n")
    f.write("| 分析 | OR (95% CI) |\n|---|---|\n")
    for a, b2 in rob:
        f.write(f"| {a} | {b2} |\n")
    f.write("\n- 主分析 M4：N=%d。\n" % len(df0))
    f.write("- 分周期结果见上表；若各周期方向一致，说明不是单一周期的偶然。\n")

for a, b2 in rob:
    print(a, "->", b2)
