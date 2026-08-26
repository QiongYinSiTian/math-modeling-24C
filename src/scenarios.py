"""Q2 场景生成：LHS 采样 + K-medoids 约简。

不确定参数（题面给定区间）：
    小麦/玉米 预期销售量年增长率  5% ~ 10%      —— 趋势性增长（建模手建议 4）
    其他作物 预期销售量年变化率  ±5%           —— 逐年独立
    亩产量波动                  ±10%          —— 逐年独立
    食用菌价格年下降率           1% ~ 5%       —— 趋势性
    羊肚菌价格年下降率           5%（确定值）

确定性趋势（不参与抽样）：
    种植成本年增 5%、粮食价格稳定、蔬菜价格年增 5%

建模手建议 4 已采纳：小麦/玉米按每场景抽一个固定年增长率 g_s ~ U(5%,10%)，
销量按 D·(1+g_s)^(t-2023) 复利外推，而非逐年独立抽样——更贴合题面
"每年增长 5%~10%" 的语义，也避免独立抽样造成的年际锯齿。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

import config

TREND_CROPS = ("小麦", "玉米")


@dataclass
class ScenarioSet:
    """约简后的代表场景集。

    demand_mult[s, i_idx, t_idx]  销量上限乘子
    yield_mult[s, i_idx, t_idx]   亩产乘子
    price_mult[s, i_idx, t_idx]   价格乘子（含确定性趋势）
    cost_mult[t_idx]              成本乘子（纯确定性趋势，与场景无关）
    prob[s]                       场景概率
    """
    demand_mult: np.ndarray
    yield_mult: np.ndarray
    price_mult: np.ndarray
    cost_mult: np.ndarray
    prob: np.ndarray
    medoid_index: np.ndarray            # 代表场景在原始 200 个样本中的下标
    raw: "ScenarioSet | None" = None    # 未约简的全量场景（用于约简误差评估）

    @property
    def n(self) -> int:
        return len(self.prob)


def _sample_raw(n: int, rng: np.random.Generator) -> dict:
    """LHS 采样原始场景。返回各不确定源的样本数组。"""
    nc, ny = len(config.CROPS), len(config.YEARS)
    # 维度：趋势增长率(1) + 其他作物逐年销量(nc*ny) + 逐年亩产(nc*ny) + 食用菌趋势(1)
    dim = 1 + nc * ny + nc * ny + 1
    sampler = qmc.LatinHypercube(d=dim, seed=int(rng.integers(2**31)))
    u = sampler.random(n)

    lo, hi = config.WHEAT_CORN_DEMAND_GROWTH
    g_trend = lo + u[:, 0] * (hi - lo)                       # (n,)

    off = 1
    dlo, dhi = config.OTHER_DEMAND_CHANGE
    d_other = dlo + u[:, off:off + nc * ny].reshape(n, nc, ny) * (dhi - dlo)
    off += nc * ny

    ylo, yhi = config.YIELD_FLUCTUATION
    y_fluc = ylo + u[:, off:off + nc * ny].reshape(n, nc, ny) * (yhi - ylo)
    off += nc * ny

    mlo, mhi = config.MUSHROOM_PRICE_DECLINE
    m_decline = mlo + u[:, off] * (mhi - mlo)                # (n,)
    return dict(g_trend=g_trend, d_other=d_other, y_fluc=y_fluc, m_decline=m_decline)


def _assemble(raw: dict, idx: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """把采样值组装成乘子矩阵。idx 为 None 时用全部样本。"""
    g = raw["g_trend"] if idx is None else raw["g_trend"][idx]
    d_other = raw["d_other"] if idx is None else raw["d_other"][idx]
    y_fluc = raw["y_fluc"] if idx is None else raw["y_fluc"][idx]
    m_dec = raw["m_decline"] if idx is None else raw["m_decline"][idx]

    n = len(g)
    nc, ny = len(config.CROPS), len(config.YEARS)
    age = np.arange(1, ny + 1)                       # 距 2023 年的年数

    # --- 销量乘子 ---
    demand = 1.0 + d_other                            # 其他作物：逐年独立 ±5%
    for c in TREND_CROPS:                             # 小麦/玉米：趋势性复利增长
        i = config.CROPS.index(c)
        demand[:, i, :] = (1.0 + g[:, None]) ** age[None, :]

    # --- 亩产乘子：逐年独立 ±10% ---
    yield_mult = 1.0 + y_fluc

    # --- 价格乘子：确定性趋势 + 食用菌不确定下降 ---
    price = np.ones((n, nc, ny))
    for i, c in enumerate(config.CROPS):
        cls = config.ELASTICITY_CLASS[c]
        if cls == "veg":                              # 蔬菜年增 5%（确定）
            price[:, i, :] = (1 + config.VEG_PRICE_GROWTH) ** age[None, :]
        elif cls == "mushroom":
            if c == "羊肚菌":                          # 固定年降 5%
                price[:, i, :] = (1 - config.MOREL_PRICE_DECLINE) ** age[None, :]
            else:                                     # 其他食用菌：年降 1%~5%（不确定）
                price[:, i, :] = (1 - m_dec[:, None]) ** age[None, :]
        # 粮食（含水稻）价格稳定，保持 1.0

    cost = (1 + config.COST_GROWTH) ** age            # (ny,) 与场景无关
    return demand, yield_mult, price, cost


def _kmedoids(X: np.ndarray, k: int, rng: np.random.Generator,
              max_iter: int = 100) -> np.ndarray:
    """PAM 风格的 K-medoids（Voronoi 迭代版），返回 medoid 下标。

    不引入 sklearn 依赖：scikit-learn 本身没有 K-medoids，
    scikit-learn-extra 已停止维护，手写反而更稳。
    """
    n = len(X)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    # k-means++ 风格初始化，保证代表点分散
    med = [int(rng.integers(n))]
    for _ in range(k - 1):
        d = D[med].min(axis=0)
        d = np.where(np.isin(np.arange(n), med), 0.0, d)
        med.append(int(np.argmax(d)) if d.sum() == 0 else
                   int(rng.choice(n, p=d ** 2 / (d ** 2).sum())))
    med = np.array(sorted(set(med)))
    while len(med) < k:                                # 去重后补齐
        cand = np.setdiff1d(np.arange(n), med)
        med = np.append(med, cand[np.argmax(D[med].min(axis=0)[cand])])

    for _ in range(max_iter):
        label = np.argmin(D[med], axis=0)
        new = med.copy()
        for c in range(k):
            members = np.flatnonzero(label == c)
            if len(members):
                new[c] = members[np.argmin(D[np.ix_(members, members)].sum(axis=1))]
        if np.array_equal(np.sort(new), np.sort(med)):
            break
        med = new
    return np.sort(med)


def generate(n_raw: int = config.N_SCENARIO_RAW,
             n_rep: int = config.N_SCENARIO,
             seed: int = config.SEED) -> ScenarioSet:
    rng = np.random.default_rng(seed)
    raw = _sample_raw(n_raw, rng)

    # 聚类特征：把三类乘子拉平并标准化，避免量纲差异主导距离
    dm, ym, pm, cm = _assemble(raw)
    feat = np.hstack([dm.reshape(n_raw, -1), ym.reshape(n_raw, -1),
                      pm.reshape(n_raw, -1)])
    feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-12)

    med = _kmedoids(feat, n_rep, rng)
    D = np.linalg.norm(feat[:, None, :] - feat[None, med, :], axis=-1)
    label = np.argmin(D, axis=1)
    prob = np.bincount(label, minlength=n_rep) / n_raw

    rdm, rym, rpm, rcm = _assemble(raw, med)
    full = ScenarioSet(dm, ym, pm, cm, np.full(n_raw, 1 / n_raw),
                       np.arange(n_raw))
    return ScenarioSet(rdm, rym, rpm, rcm, prob, med, raw=full)


if __name__ == "__main__":
    ss = generate()
    print(f"代表场景 {ss.n} 个，概率和 = {ss.prob.sum():.6f}")
    print(f"最小/最大场景概率 = {ss.prob.min():.4f} / {ss.prob.max():.4f}")
    i = config.CROPS.index("小麦")
    print(f"小麦销量乘子 2030 年范围 = "
          f"{ss.demand_mult[:, i, -1].min():.3f} ~ {ss.demand_mult[:, i, -1].max():.3f}"
          f"  （理论 {1.05**7:.3f} ~ {1.10**7:.3f}）")
    print(f"成本乘子 = {ss.cost_mult.round(3)}")
