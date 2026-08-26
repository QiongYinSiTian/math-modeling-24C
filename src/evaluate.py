"""固定种植方案后，第二阶段的**闭式**求值。

给定第一阶段面积 x 与某个场景，第二阶段问题是：

    max Σ_{i,l,k} p[i,l,k] · (λ·prod + (1−λ)·q)
    s.t. 0 ≤ q[i,l,k] ≤ prod[i,l,k],   Σ_{l,k} q[i,l,k] ≤ D_i·(1+r)

这是一个按作物可分离的**背包型 LP**，且系数结构使贪心最优：把销量配额
按渠道价格从高到低分配即可。因此无需调用求解器——200 个场景的评估
在毫秒级完成，用于场景约简误差、收益分布、VaR/CVaR 与亏损概率统计。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config

CI = {c: i for i, c in enumerate(config.CROPS)}
TI = {t: i for i, t in enumerate(config.YEARS)}


def production(data, area: dict, yield_mult=None) -> dict:
    """(作物, 地块类型, 季次, 年) -> 产量（斤）。"""
    out = defaultdict(float)
    for (i, j, k, t), a in area.items():
        l = config.land_type(j)
        mult = 1.0 if yield_mult is None else yield_mult(i, l, k, t)
        out[i, l, k, t] += a * data.param[i, l, k].yield_ * mult
    return dict(out)


def net_revenue(data, area: dict, lam: float, *,
                yield_mult=None, price_mult=None,
                demand_mult=None, cost_mult=None) -> dict:
    """返回 {'总净收益', '各年净收益', '总超产量', '各作物销量'}。"""
    prod = production(data, area, yield_mult)

    by_crop_year: dict[tuple[str, int], list] = defaultdict(list)
    for (i, l, k, t), pv in prod.items():
        by_crop_year[i, t].append((l, k, pv))

    rev_y = defaultdict(float)
    excess_total = 0.0
    sold = defaultdict(float)
    for (i, t), chans in by_crop_year.items():
        cap = data.demand.get(i, 0.0) * (1.0 if demand_mult is None else demand_mult(i, t))
        # 贪心：配额优先给高价渠道
        chans = sorted(
            chans,
            key=lambda c: data.param[i, c[0], c[1]].price
            * (1.0 if price_mult is None else price_mult(i, c[0], c[1], t)),
            reverse=True,
        )
        for (l, k, pv) in chans:
            p = data.param[i, l, k].price * (
                1.0 if price_mult is None else price_mult(i, l, k, t))
            qv = min(pv, cap)
            cap -= qv
            rev_y[t] += p * (lam * pv + (1.0 - lam) * qv)
            excess_total += pv - qv
            sold[i, t] += qv

    cost_y = defaultdict(float)
    for (i, j, k, t), a in area.items():
        l = config.land_type(j)
        c = data.param[i, l, k].cost * (1.0 if cost_mult is None else cost_mult(i, l, k, t))
        cost_y[t] += c * a

    net = {t: rev_y[t] - cost_y[t] for t in config.YEARS}
    return {
        "总净收益": sum(net.values()),
        "各年净收益": net,
        "各年收入": dict(rev_y),
        "各年成本": dict(cost_y),
        "总超产量": excess_total,
        "各作物销量": dict(sold),
    }


def over_scenarios(data, area: dict, ss, lam: float,
                   idx: np.ndarray | None = None) -> np.ndarray:
    """在场景集 ss 的每个场景下评估该方案，返回收益数组 R_s。"""
    n = ss.n if idx is None else len(idx)
    out = np.empty(n)
    for a, s in enumerate(range(ss.n) if idx is None else idx):
        out[a] = net_revenue(
            data, area, lam,
            yield_mult=lambda i, l, k, t, s=s: ss.yield_mult[s, CI[i], TI[t]],
            price_mult=lambda i, l, k, t, s=s: ss.price_mult[s, CI[i], TI[t]],
            demand_mult=lambda i, t, s=s: ss.demand_mult[s, CI[i], TI[t]],
            cost_mult=lambda i, l, k, t: ss.cost_mult[TI[t]],
        )["总净收益"]
    return out


def pareto_front(points: list[dict], x_key: str, y_key: str) -> list[dict]:
    """(x=CVaR, y=期望收益) 空间中的非支配集，两者都是越大越好。

    为什么需要这一步：直接把若干个 α 各自求解得到的 (期望, CVaR) 连成"有效前沿"
    并不可靠——每个 MILP 都带独立的最优性容差，而本问题的风险-收益权衡跨度
    （约 1%）与容差同量级，噪声会让曲线出现"期望与 CVaR 同时上升"这种
    物理上不可能的非单调点。改为：把所有候选方案在**同一组场景**下用闭式
    求值器精确评估（无求解器误差），再取非支配集。这样单调性由构造保证，
    且每个点都对应一个真实可行的种植方案，是真实有效前沿的下界。
    """
    front = []
    for p in sorted(points, key=lambda d: (-d[x_key], -d[y_key])):
        if not any(q[x_key] >= p[x_key] and q[y_key] >= p[y_key]
                   and (q[x_key] > p[x_key] or q[y_key] > p[y_key]) for q in points):
            if not any(abs(f[x_key] - p[x_key]) < 1e-9 and abs(f[y_key] - p[y_key]) < 1e-9
                       for f in front):
                front.append(p)
    return sorted(front, key=lambda d: d[x_key])


def risk_stats(R: np.ndarray, prob: np.ndarray, beta: float) -> dict:
    """期望、标准差、VaR、CVaR（尾部概率 β）、亏损概率。"""
    order = np.argsort(R)                       # 由差到好
    Rs, ps = R[order], prob[order]
    cum = np.cumsum(ps)
    var_idx = int(np.searchsorted(cum, beta))
    var_idx = min(var_idx, len(Rs) - 1)
    var = Rs[var_idx]
    # CVaR = 最差 β 概率质量上的条件期望
    w = np.clip(np.minimum(ps, np.maximum(0.0, beta - np.concatenate(([0.0], cum[:-1])))), 0, None)
    cvar = float((Rs * w).sum() / w.sum()) if w.sum() > 0 else float(Rs[0])
    mean = float((R * prob).sum())
    std = float(np.sqrt(((R - mean) ** 2 * prob).sum()))
    return {
        "期望收益_元": round(mean, 2),
        "标准差_元": round(std, 2),
        f"VaR_{beta:.0%}_元": round(float(var), 2),
        f"CVaR_{beta:.0%}_元": round(cvar, 2),
        "最差场景_元": round(float(R.min()), 2),
        "最好场景_元": round(float(R.max()), 2),
        "场景间极差_元": round(float(R.max() - R.min()), 2),
        "亏损概率": round(float(prob[R < 0].sum()), 4),
    }
