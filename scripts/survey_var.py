"""设计效应方差：加权 logistic 的 Taylor 线性化（对应 R survey::svyglm）。

思路：
1. 先用加权 MLE 估 beta（与忽略设计的点估计相同）。
2. 每个观测的影响函数 IF_i = Hinv @ (w_i * x_i * (y_i - mu_i))，Hinv = (X' W X)^-1，W = w_i mu_i (1-mu_i)。
3. 按层内 PSU 汇总 IF，得 PSU 合计 z_hj；层内用 n_h/(n_h-1) 校正后求和，得 V。

注意：点估计不变，只有方差变；CI 会随设计效应调整（通常变宽）。
"""
import math

import numpy as np


def chi2_sf(x, df):
    """卡方分布上尾概率。df=1,2,3 用闭式，其余用不完全伽马级数/连分数。"""
    x = max(float(x), 0.0)
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df == 2:
        return math.exp(-x / 2.0)
    if df == 3:
        return math.erfc(math.sqrt(x / 2.0)) + math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)
    a, xx = df / 2.0, x / 2.0
    if xx <= 0:
        return 1.0
    if xx < a + 1:
        term = 1.0 / a
        s = term
        for n in range(1, 1000):
            term *= xx / (a + n)
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        p = s * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    tiny = 1e-300
    b = xx + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h



def wlogit_point(X, y, w, maxit=80):
    n, p = X.shape
    b = np.zeros(p)
    for _ in range(maxit):
        eta = np.clip(X @ b, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = w * mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        g = X.T @ (w * (y - mu))
        step = np.linalg.solve(H + 1e-8 * np.eye(p), g)
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = np.clip(X @ b, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    return b, mu


def design_vcov(X, y, w, strata, psu):
    """Taylor 线性化协方差。strata/psu 为同长度数组，PSU 只在层内唯一。"""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    b, mu = wlogit_point(X, y, w)
    W = w * mu * (1 - mu)
    H = X.T @ (X * W[:, None])
    Hinv = np.linalg.pinv(H)
    IF = (X * (w * (y - mu))[:, None]) @ Hinv.T  # n x p
    return b, _aggregate(IF, strata, psu)


def design_vcov_ls(X, y, w, strata, psu):
    """加权最小二乘 + Taylor 线性化方差（用于 Table 1 的组间检验、连续结局）。"""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    H = X.T @ (X * w[:, None])
    Hinv = np.linalg.pinv(H)
    b = Hinv @ (X.T @ (w * y))
    r = y - X @ b
    IF = (X * (w * r)[:, None]) @ Hinv.T
    return b, _aggregate(IF, strata, psu)


def wald(b, V, idxs):
    """联合 Wald 检验，返回 (统计量, 自由度, P)。"""
    bj = np.asarray(b)[idxs]
    Vj = np.asarray(V)[np.ix_(idxs, idxs)]
    try:
        stat = float(bj @ np.linalg.solve(Vj, bj))
    except np.linalg.LinAlgError:
        stat = float(bj @ np.linalg.pinv(Vj) @ bj)
    return stat, len(idxs), chi2_sf(stat, len(idxs))


def _aggregate(IF, strata, psu):
    """层内 PSU 汇总影响函数，得设计效应方差（单 PSU 层按惯例跳过）。"""
    strata = np.asarray(strata, float)
    psu = np.asarray(psu, float)
    key = strata.astype(np.int64) * 100000 + psu.astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    z = np.zeros((len(uniq), np.asarray(IF).shape[1]))
    np.add.at(z, inv, IF)

    p = np.asarray(IF).shape[1]
    V = np.zeros((p, p))
    for h in np.unique(strata):
        m = strata == h
        if m.sum() < 2:
            continue
        zz = z[np.unique(inv[m])]
        nh = zz.shape[0]
        if nh < 2:
            continue
        zh = zz.sum(axis=0) / nh
        d = zz - zh
        V += (nh / (nh - 1.0)) * (d.T @ d)
    return V


def or_ci(b, V, idx):
    se = float(np.sqrt(max(V[idx, idx], 0.0)))
    o = float(np.exp(min(30.0, b[idx])))
    lo = float(np.exp(min(30.0, b[idx] - 1.96 * se)))
    hi = float(np.exp(min(30.0, b[idx] + 1.96 * se)))
    return o, lo, hi


def deff(V_design, V_naive, idx):
    a = float(V_design[idx, idx])
    c = float(V_naive[idx, idx])
    return a / c if c > 0 else float("nan")
