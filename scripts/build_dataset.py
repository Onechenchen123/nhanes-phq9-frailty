"""Reconstruct the derived NHANES 2005-2018 analytic dataset from public XPT files.

Raw files are downloaded into ../data by fetch_nhanes.py (run it from the repository root
with cycle arguments D E F G H I J). Outputs go to ../out.
FI requires >=80% of the 42 items computable (i.e. at least 34 of 42); frailty is FI >= 0.25.
All nine PHQ-9 items are required. No DPQ item enters the FI.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

CYCLE_YEAR = {"D": 2005, "E": 2007, "F": 2009, "G": 2011,
              "H": 2013, "I": 2015, "J": 2017}
FILES = ["DEMO", "DPQ", "MCQ", "PFQ", "KIQ_U", "SLQ", "WHQ",
         "CDQ", "DIQ", "BPQ", "HUQ", "HOQ", "BMX", "SMQ", "ALQ", "PAQ"]

PFQ_ITEMS = [f"PFQ061{x}" for x in "ABCDEFGHIJKLMNOPQRST"]
MCQ_ITEMS = ["MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E",
             "MCQ160F", "MCQ160G", "MCQ160K", "MCQ160L", "MCQ160M", "MCQ053"]
PHQ_ITEMS = [f"DPQ0{n}0" for n in range(1, 10)]  # DPQ010..DPQ090

FI_SPEC = {
    # name: (file, column, mode)
    **{it: ("PFQ", it, "pfq_diff") for it in PFQ_ITEMS},
    **{it: ("MCQ", it, "yes1") for it in MCQ_ITEMS},
    "CDQ010": ("CDQ", "CDQ010", "yes1"),
    "CDQ008": ("CDQ", "CDQ008", "yes1"),
    "DIQ010": ("DIQ", "DIQ010", "yes_borderline"),
    "HUQ010": ("HUQ", "HUQ010", "genhealth"),
    "SLQ050": ("SLQ", "SLQ050", "yes1"),
    "KIQ005": ("KIQ_U", "KIQ005", "kiq005"),
    "KIQ010": ("KIQ_U", "KIQ010", "kiq010"),
    "BPQ020": ("BPQ", "BPQ020", "yes1"),
    "BPQ090D": ("BPQ", "BPQ090D", "yes1"),
    "HOD050": ("HOQ", "HOD050", "nights"),
    "WHQ030": ("WHQ", "WHQ030", "selfweight"),
}

CORE_COLS = ["SEQN", "SDDSRVYR", "WTMEC2YR", "WTINT2YR", "SDMVPSU", "SDMVSTRA",
             "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL",
             "INDFMPIR", "RIDEXPRG"]


def load(cycle, name):
    path = os.path.join(DATA, f"{name}_{cycle}.xpt")
    if not os.path.exists(path):
        return None
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    df.columns = [c.upper() for c in df.columns]
    # XPORT 把 0 读成 5.4e-79 这类非规格化浮点，必须折回 0，否则 0/1 编码全部失效
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df.loc[df[c].abs() < 1e-30, c] = 0.0
    return df


def recode(series, mode):
    s = pd.to_numeric(series, errors="coerce")
    if mode == "pfq_diff":
        return s.where(s.isin([1, 2, 3, 4])).map({1: 0, 2: 0, 3: 1, 4: 1})
    if mode == "yes1":
        return s.where(s.isin([1, 2])).map({1: 1, 2: 0})
    if mode == "yes_borderline":
        return s.where(s.isin([1, 2, 3])).map({1: 1, 3: 1, 2: 0})
    if mode == "genhealth":
        return s.where(s.isin([1, 2, 3, 4, 5])).map({1: 0, 2: 0, 3: 0, 4: 1, 5: 1})
    if mode == "kiq005":
        return s.where(s.isin([1, 2, 3, 4, 5])).map({1: 0, 2: 0, 3: 0, 4: 1, 5: 1})
    if mode == "kiq010":
        return s.where(s.isin([1, 2, 3, 4])).map({1: 0, 2: 0, 3: 1, 4: 1})
    if mode == "nights":
        ok = s.where((s >= 0) & (s <= 30))
        return (ok >= 1).astype(float).where(ok.notna())
    if mode == "selfweight":
        return s.where(s.isin([1, 2, 3])).map({1: 1, 2: 1, 3: 0})
    raise ValueError(mode)


def build_cycle(cycle):
    frames = {n: load(cycle, n) for n in FILES}
    demo = frames["DEMO"]
    df = demo[[c for c in CORE_COLS if c in demo.columns]].copy()
    df["cycle"] = cycle

    # 合并 FI 条目
    for item, (fname, col, mode) in FI_SPEC.items():
        src = frames.get(fname)
        if src is None or col not in src.columns:
            df[item] = np.nan
            continue
        m = src[["SEQN", col]].copy()
        m["SEQN"] = pd.to_numeric(m["SEQN"], errors="coerce").astype("Int64")
        m[item] = recode(m[col], mode)
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
        df = df.merge(m[["SEQN", item]], on="SEQN", how="left")

    # PHQ-9
    dpq = frames["DPQ"][["SEQN"] + PHQ_ITEMS].copy()
    dpq["SEQN"] = pd.to_numeric(dpq["SEQN"], errors="coerce").astype("Int64")
    phq = dpq[PHQ_ITEMS].apply(lambda s: pd.to_numeric(s, errors="coerce").where(lambda x: x.isin([0, 1, 2, 3])))
    dpq["phq9_nvalid"] = phq.notna().sum(axis=1)
    dpq["phq9"] = phq.sum(axis=1, min_count=1).where(dpq["phq9_nvalid"] == 9)
    df = df.merge(dpq[["SEQN", "phq9"]], on="SEQN", how="left")

    # 协变量
    bmx = frames["BMX"][["SEQN", "BMXBMI"]].copy()
    bmx["SEQN"] = pd.to_numeric(bmx["SEQN"], errors="coerce").astype("Int64")
    df = df.merge(bmx, on="SEQN", how="left")

    # 补充协变量：吸烟、饮酒、体力活动（各周期列名不同，按候选名取第一个存在的）
    def first_col(src, cands):
        for c in cands:
            if c in src.columns:
                return c
        return None

    def add_flag(df, frames, fname, cands, newname, mode):
        src = frames.get(fname)
        col = first_col(src, cands) if src is not None else None
        if col is None:
            df[newname] = np.nan
            return df
        m = src[["SEQN", col]].copy()
        m["SEQN"] = pd.to_numeric(m["SEQN"], errors="coerce").astype("Int64")
        s = pd.to_numeric(m[col], errors="coerce")
        if mode == "smoke_curr":       # 1=every day, 2=some days, 3=not at all
            m[newname] = s.where(s.isin([1, 2, 3])).map({1: 1, 2: 1, 3: 0})
        elif mode == "yes1":
            m[newname] = s.where(s.isin([1, 2])).map({1: 1, 2: 0})
        elif mode == "any_pair":       # 两个来源任一为 1 即算有
            m[newname] = s.where(s.isin([1, 2])).map({1: 1, 2: 0})
        else:
            raise ValueError(mode)
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
        df = df.merge(m[["SEQN", newname]], on="SEQN", how="left")
        return df

    df = add_flag(df, frames, "SMQ", ["SMQ020"], "smoke_ever", "yes1")
    # 当前吸烟：SMQ040 只问曾经吸烟者；从未吸烟（SMQ020=2）补 0
    df = add_flag(df, frames, "SMQ", ["SMQ040"], "smoke_curr", "smoke_curr")
    df.loc[df["smoke_curr"].isna() & (df["smoke_ever"] == 0), "smoke_curr"] = 0
    df = add_flag(df, frames, "ALQ", ["ALQ101", "ALQ111"], "drink_ever", "yes1")

    # 体力活动：剧烈休闲活动 PAQ650（D 周期叫 PAD200）或 中等休闲活动 PAQ665（D 周期 PAD320）
    paq = frames.get("PAQ")
    if paq is not None:
        c1 = first_col(paq, ["PAQ650", "PAD200"])
        c2 = first_col(paq, ["PAQ665", "PAD320"])
        m = paq[["SEQN"]].copy()
        m["SEQN"] = pd.to_numeric(m["SEQN"], errors="coerce").astype("Int64")
        parts = []
        for c in [c1, c2]:
            if c is not None:
                s = pd.to_numeric(paq[c], errors="coerce")
                parts.append(s.where(s.isin([1, 2])).map({1: 1.0, 2: 0.0}))
        if parts:
            arr = np.column_stack([p.values for p in parts])
            m["active_any"] = np.nanmax(arr, axis=1)
            m.loc[np.all(np.isnan(arr), axis=1), "active_any"] = np.nan
        else:
            m["active_any"] = np.nan

        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
        df = df.merge(m[["SEQN", "active_any"]], on="SEQN", how="left")
    else:
        df["active_any"] = np.nan

    # FI
    items = list(FI_SPEC)
    mat = df[items].apply(pd.to_numeric, errors="coerce")
    df["fi_nvalid"] = mat.notna().sum(axis=1)
    df["fi_items"] = len(items)
    df["fi"] = mat.sum(axis=1, min_count=1) / df["fi_nvalid"]
    df.loc[df["fi_nvalid"] < 0.8 * len(items), "fi"] = np.nan
    df["fi_yes"] = (df["fi"] >= 0.25).astype(float).where(df["fi"].notna())
    df["fi_cat"] = pd.cut(df["fi"], [-0.001, 0.0999, 0.2499, 1.0],
                          labels=["robust", "prefrail", "frail"])
    return df, items


def main():
    os.makedirs(OUT, exist_ok=True)
    frames, item_names = [], None
    cycles = ["D", "E", "F", "G", "H", "I", "J"]
    ncycle = 0
    for c in cycles:
        if not os.path.exists(os.path.join(DATA, f"DEMO_{c}.xpt")):
            print(f"skip cycle {c}: 缺 DEMO_{c}.xpt")
            continue
        df, items = build_cycle(c)
        item_names = items
        frames.append(df)
        ncycle += 1
    all_df = pd.concat(frames, ignore_index=True)
    all_df["WTMEC_split"] = pd.to_numeric(all_df["WTMEC2YR"], errors="coerce") / ncycle

    def n(mask):
        return int(mask.sum())

    flow = []
    tot = n(all_df["SEQN"].notna())
    flow.append(f"合并原始人数: {tot}")
    a = all_df["RIDAGEYR"] >= 60
    flow.append(f"年龄>=60: {n(a)}")
    b = a & all_df["phq9"].notna()
    flow.append(f"且有完整 PHQ-9: {n(b)}")
    c1 = b & all_df["fi"].notna()
    flow.append(f"且 FI 有效条目>=80%: {n(c1)}")
    d = c1 & all_df["BMXBMI"].notna()
    flow.append(f"且有 BMI: {n(d)}")
    final = all_df[d].copy()
    flow.append(f"最终分析样本 N = {len(final)}")
    flow.append("")
    flow.append(f"PHQ-9 均分: {final['phq9'].mean():.2f} (SD {final['phq9'].std():.2f})")
    flow.append(f"抑郁(PHQ-9>=10): {int((final['phq9'] >= 10).sum())} ({(final['phq9'] >= 10).mean() * 100:.1f}%)")
    flow.append(f"FI 均值: {final['fi'].mean():.3f} (SD {final['fi'].std():.3f})")
    for lab in ["robust", "prefrail", "frail"]:
        k = int((final["fi_cat"] == lab).sum())
        flow.append(f"  {lab}: {k} ({k / len(final) * 100:.1f}%)")
    flow.append("")
    flow.append("按周期:")
    for c, g in final.groupby("cycle"):
        flow.append(f"  {c}: N={len(g)}, 年龄中位数={g['RIDAGEYR'].median():.0f}, 抑郁={int((g['phq9'] >= 10).sum())}")
    flow.append("")
    flow.append(f"FI 条目数: {len(item_names)}")
    flow.append("FI 条目: " + ", ".join(item_names))

    with open(os.path.join(OUT, "flow.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(flow))
    with open(os.path.join(OUT, "fi_items.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(item_names))
    tag = "".join(c for c in cycles if os.path.exists(os.path.join(DATA, f"DEMO_{c}.xpt")))
    final.to_csv(os.path.join(OUT, f"analytic_{tag}.csv"), index=False, encoding="utf-8-sig")
    final.to_csv(os.path.join(OUT, "analytic_all.csv"), index=False, encoding="utf-8-sig")
    print("\n".join(flow))
    print(f"\n周期数 ncycle = {ncycle}，输出 analytic_{tag}.csv / analytic_all.csv")


if __name__ == "__main__":
    main()
