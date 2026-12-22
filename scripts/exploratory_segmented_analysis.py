"""Design-based exploratory change-point analysis (revised).
Full Model 4 covariates + corrected race coding (ref = non-Hispanic White, RIDRETH1==3).
Piecewise logistic: logit P(frail) = b0 + b1*PHQ + b2*max(0, PHQ-k) + covars.
Primary search k=1..18, sample=full analytic N=11,311.
Design-based inference: Taylor linearization for slope ORs; PSU-within-stratum bootstrap for k.
Also zero-vs-nonzero two-part summaries, and nonzero-only change-point search as sensitivity.
"""
import os, sys, time, json, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import survey_var as sv

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE, "out", "analytic_all.csv"), encoding="utf-8-sig")
df = df[df["phq9"].notna() & df["fi"].notna() & df["BMXBMI"].notna()].reset_index(drop=True)

y = (df["fi"] >= 0.25).astype(float).values
w = df["WTMEC_split"].astype(float).values
phq = df["phq9"].astype(float).values
strata = df["SDMVSTRA"].astype(float).values
psu = df["SDMVPSU"].astype(float).values
n = len(df)

# --- covariate matrix (same as rev_rcs corrected race version) ---
def build_cov(d):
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
    cols = [age, sex, (race==1).astype(float), (race==2).astype(float), (race==4).astype(float), (race==5).astype(float),
            bmi, edu, marr, pir, pir_miss, smk, smk_miss, drk, drk_miss, act, act_miss]
    return np.column_stack(cols)
COV = build_cov(df)

def fit_logit(X, yy, ww, maxit=50, tol=1e-8, beta0=None):
    p = X.shape[1]
    b = np.zeros(p) if beta0 is None else beta0.copy()
    for _ in range(maxit):
        eta = np.clip(X @ b, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = ww * mu * (1.0 - mu)
        H = X.T @ (X * W[:, None])
        g = X.T @ (ww * (yy - mu))
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(p), g)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(H) @ g
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ b, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    ll = float(np.sum(ww * (yy * eta - np.logaddexp(0.0, eta))))
    return b, ll, mu

def design_cols(phq_vec, k):
    return np.column_stack([np.ones(len(phq_vec)), phq_vec, np.maximum(0.0, phq_vec - float(k)), COV]) if len(phq_vec)==len(COV) else np.column_stack([np.ones(len(phq_vec)), phq_vec, np.maximum(0.0, phq_vec - float(k))])

def profile(phq_vec, yv, wv, cov, ks, beta0=None):
    best = None; res = []
    for k in ks:
        X = np.column_stack([np.ones(len(phq_vec)), phq_vec, np.maximum(0.0, phq_vec - float(k)), cov])
        b, ll, _ = fit_logit(X, yv, wv, beta0=beta0)
        res.append((k, ll, b))
        if best is None or ll > best[1]:
            best = (k, ll, b)
    return best, res

t0 = time.time()
ks_full = list(range(1, 19))
best, allres = profile(phq, y, w, COV, ks_full)
print("full search best:", best[0], "ll", best[1], "time", round(time.time()-t0,1), flush=True)

# design-based variance at selected k
Xbest = np.column_stack([np.ones(n), phq, np.maximum(0.0, phq - float(best[0])), COV])
b_sel, V_sel = sv.design_vcov(Xbest, y, w, strata, psu)
def contrast_or(c, b, V):
    c = np.asarray(c, float); lp = float(c @ b); se = math.sqrt(max(float(c @ V @ c), 0.0))
    return {"OR": float(math.exp(lp)), "lo": float(math.exp(lp - 1.96 * se)), "hi": float(math.exp(lp + 1.96 * se))}
e1 = np.zeros(Xbest.shape[1]); e1[1] = 1.0
e2 = np.zeros(Xbest.shape[1]); e2[1] = 1.0; e2[2] = 1.0
or_below = contrast_or(e1, b_sel, V_sel)
or_above = contrast_or(e2, b_sel, V_sel)
# Wald test for slope change (b2)
e3 = np.zeros(Xbest.shape[1]); e3[2] = 1.0
stat, dfree, p_change = sv.wald(b_sel, V_sel, [2])
print("slopes below/above:", or_below, or_above, "p_change:", p_change, flush=True)

# --- zero vs nonzero two-part summaries ---
# (a) binary any symptoms (PHQ>=1 vs 0), fully adjusted
Xb = np.column_stack([np.ones(n), (phq >= 1).astype(float), COV])
bb, Vb = sv.design_vcov(Xb, y, w, strata, psu)
or_any = contrast_or([0,1]+[0]*(Xb.shape[1]-2), bb, Vb)
print("any symptoms OR vs zero:", or_any, flush=True)
# weighted prevalence by zero/nonzero
za = phq == 0; zb = phq >= 1
prev0 = float(np.sum(w[za]*y[za])/np.sum(w[za])); prev1 = float(np.sum(w[zb]*y[zb])/np.sum(w[zb]))
prev_all = float(np.sum(w*y)/np.sum(w))
print("weighted frailty prev: zero %.3f nonzero %.3f overall %.3f" % (prev0, prev1, prev_all), flush=True)

# (b) linear per-5-point model in full sample vs nonzero only (design based)
def per5(df_sub, cov_sub):
    yy = (df_sub["fi"]>=0.25).astype(float).values; ww = df_sub["WTMEC_split"].astype(float).values
    xx = df_sub["phq9"].astype(float).values
    XX = np.column_stack([np.ones(len(df_sub)), xx/5.0, cov_sub])
    b, V = sv.design_vcov(XX, yy, ww, df_sub["SDMVSTRA"].astype(float).values, df_sub["SDMVPSU"].astype(float).values)
    c = np.zeros(XX.shape[1]); c[1]=1.0
    return contrast_or(c,b,V), int(len(df_sub))
sig = df["phq9"]>0
COVsig = build_cov(df[sig])
per5_full, n_full = per5(df, COV)
per5_nonzero, n_nonzero = per5(df[sig], COVsig)
print("per5 full", per5_full, "nonzero", per5_nonzero, "n", n_full, n_nonzero, flush=True)

# --- PSU-within-stratum bootstrap for k ---
# Unique strata/PSU membership matrix
pairs = np.array([strata.astype(int), psu.astype(int)]).T
uniq_pairs = np.unique(pairs, axis=0)
members = {}
for s,p in uniq_pairs:
    members[(int(s),int(p))] = np.where((strata.astype(int)==s) & (psu.astype(int)==p))[0]
stratum_psus = {}
for s,p in uniq_pairs:
    stratum_psus.setdefault(int(s), []).append((int(s),int(p)))
single = [s for s, ps in stratum_psus.items() if len(ps) < 2]
print("strata:", len(stratum_psus), "PSU pairs:", len(uniq_pairs), "single-PSU strata:", single, flush=True)

def bootstrap_k(dataset="full", B=300, seed=20261222):
    rng = np.random.default_rng(seed)
    picks = []
    if dataset == "full":
        phq0, y0, w0, cov0 = phq, y, w, COV
        ks = list(range(1,19))
    else:
        sel = phq > 0
        # subset positions; need separate stratum_psus members from subset
        phq0, y0, w0, cov0 = phq[sel], y[sel], w[sel], COV[sel]
        ks = list(range(2,19))
    # local membership
    loc_pairs = {}
    for s, ps in stratum_psus.items():
        loc=[]
        for (ss,pp) in ps:
            idx=members[(ss,pp)]
            # map to subset positions
            if dataset=="full":
                idx2=idx
            else:
                # positions of full index in sel
                idx2=np.where(sel[idx])[0]
                # cannot use original indices because sel maps; need global to subset position mapping
                # build mapping below outside
                pass
            loc.append(idx2)
        loc_pairs[s]=loc
    if dataset != "full":
        # map global index -> position in subset (since sel sorted True positions)
        posmap = np.full(n, -1, dtype=int)
        posmap[np.where(sel)[0]] = np.arange(int(sel.sum()))
        loc_pairs = {}
        for s, ps in stratum_psus.items():
            loc=[]
            for (ss,pp) in ps:
                idx=members[(ss,pp)]
                idx2=posmap[idx]; idx2=idx2[idx2>=0]
                if len(idx2)>0: loc.append(idx2)
            if len(loc)>0: loc_pairs[s]=loc
    for b in range(B):
        idx_parts=[]
        for s, loc in loc_pairs.items():
            nh=len(loc)
            if nh==0: continue
            # resample PSUs within stratum with replacement
            chosen=rng.integers(0, nh, size=nh)
            for c in chosen:
                idx_parts.append(loc[int(c)])
        idx=np.concatenate(idx_parts)
        best_b,_=profile(phq0[idx], y0[idx], w0[idx], cov0[idx], ks)
        picks.append(int(best_b[0]))
        if (b+1) % 25 == 0:
            print(f"  bootstrap {dataset}: {b+1}/{B}, elapsed {time.time()-t0:.0f}s", flush=True)
    return picks

B = int(sys.argv[1]) if len(sys.argv)>1 else 300
out = {"n": int(n), "best_k_full": int(best[0]), "ll_full": float(best[1]),
       "slope_or_per_point_below": or_below, "slope_or_per_point_above": or_above, "p_slope_change": float(p_change),
       "any_symptoms_vs_zero": or_any,
       "weighted_frailty_prevalence": {"zero":prev0,"nonzero":prev1,"overall":prev_all},
       "per5_full": per5_full, "per5_nonzero": per5_nonzero, "n_full": n_full, "n_nonzero": n_nonzero,
       "candidates_full": [{"k":int(k),"ll":float(ll)} for k,ll,_ in allres], "B":B}
with open(os.path.join(REV,"results","rev_threshold_results.json"),"w",encoding="utf8") as f: json.dump(out,f,ensure_ascii=False,indent=2)

t1=time.time()
print("starting full bootstrap B=",B, flush=True)
picks = bootstrap_k("full", B, seed=20261222)
arr=np.array(picks)
def summarize(p):
    a=np.array(p)
    return {"B":len(a),"median":float(np.median(a)),"q2.5":float(np.percentile(a,2.5)),"q25":float(np.percentile(a,25)),"q75":float(np.percentile(a,75)),"q97.5":float(np.percentile(a,97.5)),
            "hist":{str(int(k)):int((a==k).sum()) for k in sorted(set(a))}}
out["bootstrap_full"]=summarize(picks)
print("full bootstrap summary:",out["bootstrap_full"],"elapsed",round(time.time()-t1,1),flush=True)
with open(os.path.join(REV,"results","rev_threshold_results.json"),"w",encoding="utf8") as f: json.dump(out,f,ensure_ascii=False,indent=2)

# --- nonzero-only search and bootstrap ---
sel = phq>0
t2=time.time()
best_nz, allres_nz = profile(phq[sel], y[sel], w[sel], COVsig, list(range(2,19)))
Xbest_nz = np.column_stack([np.ones(int(sel.sum())), phq[sel], np.maximum(0.0, phq[sel]-float(best_nz[0])), COVsig])
b_nz, V_nz = sv.design_vcov(Xbest_nz, y[sel], w[sel], strata[sel], psu[sel])
e1n=np.zeros(Xbest_nz.shape[1]); e1n[1]=1.0
e2n=e1n.copy(); e2n[2]=1.0
or_below_nz=contrast_or(e1n,b_nz,V_nz); or_above_nz=contrast_or(e2n,b_nz,V_nz)
print("nonzero-only search best:", best_nz[0], "below/above:",or_below_nz,or_above_nz, flush=True)
out["best_k_nonzero"]=int(best_nz[0]); out["ll_nonzero"]=float(best_nz[1])
out["slope_or_nonzero_below"]=or_below_nz; out["slope_or_nonzero_above"]=or_above_nz
out["candidates_nonzero"]=[{"k":int(k),"ll":float(ll)} for k,ll,_ in allres_nz]
# bootstrap nonzero (same B? use B_nz maybe min(B,200) to save time; original used 150. We'll use B if <=300? Set default 150 to match original)
Bnz = int(sys.argv[2]) if len(sys.argv)>2 else min(B,150)
picks_nz = bootstrap_k("nonzero", Bnz, seed=20261223)
out["bootstrap_nonzero"]=summarize(picks_nz)
print("nonzero bootstrap summary:",out["bootstrap_nonzero"],"elapsed",round(time.time()-t2,1),flush=True)
with open(os.path.join(REV,"results","rev_threshold_results.json"),"w",encoding="utf8") as f: json.dump(out,f,ensure_ascii=False,indent=2)
print("ALL DONE total seconds", round(time.time()-t0,1), flush=True)
