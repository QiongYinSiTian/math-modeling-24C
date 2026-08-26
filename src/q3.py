"""问题三：需求弹性 + Copula 相关场景 + 价格网格离散化的精确 MILP。

M7 修订：原方案 max Σ P·q 中 P 与 q 均为决策变量，是非凸双线性；
代入需求函数后二次型矩阵 −diag(η)+Γ 在替代弹性为正时不保证半负定，
因此不能当凸 QP 求解。本实现改为价格网格离散化 + McCormick 精确线性化。

**规模关键**：McCormick 拆分不在"渠道 × 网格"上做，而是先把某作物某年某场景的
基准价毛收入聚合成单个变量 G[i,t,s]，再对 G 做网格拆分：

    G[i,t,s] = Σ_{l,k} p0[i,l,k]·mult · ( λ·prod + (1−λ)·q )      （定义式）
    G[i,t,s] = Σ_g G_g[i,t,s,g],   G_g ≤ U[i,t] · w[i,t,g]
    实际收入 = Σ_g (1 + d_g) · G_g[i,t,s,g]

因为 (1+d[i,t]) 对该作物的所有渠道是同一个乘子，可以提到求和号外面，
所以拆分变量数与渠道数**无关**——比逐渠道拆分少一半以上，且完全等价。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import highspy
import numpy as np

import config
import copula
import data_io
import evaluate
import model_core
import validate

OUT = Path(__file__).resolve().parent.parent / "results"
LAM = config.LAMBDA_CASE2
CI, TI = evaluate.CI, evaluate.TI
DEMAND_CAP = 2.0          # 建议 5：需求函数上界 Q ≤ κ·D⁰，防止极端价格组合失真


def weighted_price_dev(data, area: dict, prices: dict) -> float:
    """按产值加权的平均定价偏差。

    简单算术平均具有误导性：开放定价的作物 × 7 年若干项里，
    很多作物某年产量近乎为零，此时收益 (1+d)·G 中 G≈0，d 取任何档位都不影响
    目标值，求解器给出的档位是任意的（实测曾有 38 项停在 −30%）。
    因此只有按产值加权才反映真实的定价倾向。
    """
    val = defaultdict(float)
    for (i, j, k, t), a in area.items():
        pm = data.param[i, config.land_type(j), k]
        val[i, t] += a * pm.yield_ * pm.price
    num = sum(val.get(key, 0.0) * dv for key, dv in prices.items())
    den = sum(val.get(key, 0.0) for key in prices)
    return float(num / den) if den > 0 else 0.0


def price_grid(levels: int = config.PRICE_GRID_LEVELS) -> np.ndarray:
    """±30% 内等距的相对价格偏差档位。"""
    return np.linspace(-config.PRICE_BAND, config.PRICE_BAND, levels)


def _priced_crops(data, area: dict, top: int = config.N_PRICED_CROPS) -> list[str]:
    """只对实际种植的作物开放定价，按**产值**取前 top 个。

    按种植面积排序是错的：定价决策的价值取决于该作物的收入体量，
    而非占地多少。实测同样取 12 种，按面积选覆盖 76.4% 的产值，
    按产值选覆盖 86.7%——多覆盖 10.3 个百分点，模型规模完全相同。
    """
    val = defaultdict(float)
    for (i, j, k, t), a in area.items():
        pm = data.param[i, config.land_type(j), k]
        val[i] += a * pm.yield_ * pm.price
    return [c for c, _ in sorted(val.items(), key=lambda kv: -kv[1])[:top]]


def _revenue_upper_bound(data, crop: str) -> float:
    """G[i,t,s] 的上界（McCormick 大 M）。

    必须**对渠道求和**而非取最大：一个作物可同时种在水浇地、普通大棚、智慧大棚，
    G 是各渠道毛收入之和，取 max 会低估上界从而割掉合法解。
    同时上界越紧，LP 松弛越强、分支定界越快，所以只叠加确定性趋势的最大涨幅，
    不再乘额外的经验安全系数。
    """
    area_of_type = defaultdict(float)
    for j in data.blocks:
        area_of_type[config.land_type(j)] += data.area[j]
    ny = len(config.YEARS)
    total = 0.0
    for (i, l, k), p in data.param.items():
        if i != crop:
            continue
        total += area_of_type[l] * p.yield_ * p.price
    # 价格最多再涨：网格上限 (1+band) × 蔬菜年增 5% 复利 × 亩产上浮 10%
    trend = (1 + config.VEG_PRICE_GROWTH) ** ny
    return total * (1 + config.PRICE_BAND) * trend * (1 + config.YIELD_FLUCTUATION[1])


def build_and_solve(data, cs, base_area: dict, *, alpha=config.RISK_AVERSION,
                    beta=config.CVAR_BETA, levels=config.PRICE_GRID_LEVELS,
                    eta_scale: float = 1.0, time_limit=None, log=False):
    d_g = price_grid(levels)
    priced = _priced_crops(data, base_area)
    eta, gamma = copula.elasticities()
    eta = {c: e * eta_scale for c, e in eta.items()}

    # 需求函数非负性守卫（建议 5）：线性需求在极端价格组合下可能取负，
    # 而约束 Σq ≤ Q 若右端为负会直接把模型逼成不可行。此处按最坏组合
    # （自身涨到 +30%、所有互补品也涨到 +30%）预先检查下界。
    band = config.PRICE_BAND
    for i in priced:
        worst = 1.0 - eta[i] * band - sum(
            abs(g) * band for (a, b), g in gamma.items()
            if a == i and b in priced and g < 0)
        if worst <= 0:
            raise ValueError(
                f"需求函数下界非正：{i} 最坏情形 Q/D⁰ = {worst:.3f}。"
                f"请调小 η（当前 {eta[i]:.2f}）或收窄价格波动带（当前 ±{band:.0%}）。")

    h = highspy.Highs()
    v = model_core.build_structure(h, data, data.planted_2023())

    # ---- 第一阶段：价格档位选择 w[i,t,g] ----
    w = {}
    dev = {}                                     # d[i,t] 的线性表达式
    for i in priced:
        for t in config.YEARS:
            wg = [h.addBinary() for _ in range(levels)]
            for g in range(levels):
                w[i, t, g] = wg[g]
            h.addConstr(h.qsum(wg) == 1)
            dev[i, t] = h.qsum([float(d_g[g]) * wg[g] for g in range(levels)])

    R = []
    for s in range(cs.n):
        q, prod = model_core.add_channels(
            h, v, data,
            yield_mult=lambda i, l, k, t, s=s: cs.yield_mult[s, CI[i], TI[t]],
            # 需求上限由弹性需求函数接管，此处放开到 κ 倍避免双重限制
            demand_mult=lambda i, t, s=s: DEMAND_CAP * cs.demand_mult[s, CI[i], TI[t]],
        )

        # ---- 弹性需求约束：Σ_{l,k} q ≤ Q[i,t,s] ----
        sold = defaultdict(list)
        for (i, l, k, t), qv in q.items():
            sold[i, t].append(qv)
        for (i, t), terms in sold.items():
            D0 = data.demand.get(i, 0.0) * cs.demand_mult[s, CI[i], TI[t]]
            if D0 <= 0:
                continue
            expr = [1.0]
            if (i, t) in dev:
                expr.append(-eta[i] * dev[i, t])
            for (a, b), g_ij in gamma.items():
                if a == i and (b, t) in dev:
                    expr.append(g_ij * dev[b, t])
            if len(expr) == 1:
                h.addConstr(h.qsum(terms) <= D0)
            else:
                h.addConstr(h.qsum(terms) <= D0 * h.qsum(expr))
            # 上界 Q ≤ κ·D⁰（建议 5）已由 add_channels 的 demand_mult 施加，此处不重复。

        # ---- 基准价毛收入 G[i,t,s]，再做网格拆分 ----
        gross = defaultdict(list)
        for key, qv in q.items():
            i, l, k, t = key
            p0 = data.param[i, l, k].price * cs.price_mult[s, CI[i], TI[t]]
            gross[i, t].append(((1.0 - LAM) * p0) * qv)
            if LAM:
                gross[i, t].append(prod[key] * (LAM * p0))

        rev_terms = []
        n_priced_groups = 0
        for (i, t), terms in gross.items():
            # 注意键的形状：dev 以 (作物, 年份) 为键。曾误写成 `i not in dev`
            # （拿字符串查元组键字典，恒为真），导致所有作物都走基准价分支、
            # 一个 Gg 都没建——于是定价只影响需求上限却不影响收益，
            # 优化器白拿需求扩张，把价格全压到 −30%。
            if (i, t) not in dev:
                rev_terms.extend(terms)          # 未开放定价：按基准价计
                continue
            n_priced_groups += 1
            U = _revenue_upper_bound(data, i)
            Gg = [h.addVariable(lb=0.0) for _ in range(levels)]
            h.addConstr(h.qsum(Gg) == h.qsum(terms))
            for g in range(levels):
                h.addConstr(Gg[g] <= U * w[i, t, g])
                rev_terms.append(float(1.0 + d_g[g]) * Gg[g])
        # 结构自检：开放定价的作物必须真的进入了收益项，否则定价决策会与收益脱钩
        expected_groups = sum(1 for (i, t) in dev if (i, t) in gross)
        if n_priced_groups != expected_groups:
            raise RuntimeError(
                f"定价与收益脱钩：场景 {s} 建了 {n_priced_groups} 组网格拆分，"
                f"应为 {expected_groups} 组")

        cost = model_core.cost_expr(
            h, data, v, cost_mult=lambda i, l, k, t, s=s: cs.cost_mult[s, TI[t]])
        R.append(h.qsum(rev_terms) - cost)

    inf = highspy.kHighsInf
    zeta = h.addVariable(lb=-inf, ub=inf)
    z = [h.addVariable(lb=0.0) for _ in range(cs.n)]
    for s in range(cs.n):
        h.addConstr(z[s] >= -R[s] - zeta)
    cvar = zeta + h.qsum([float(cs.prob[s]) / beta * z[s] for s in range(cs.n)])
    obj = h.qsum([float(cs.prob[s]) * R[s] for s in range(cs.n)]) - alpha * cvar

    info = model_core.solve_max(h, obj, time_limit or config.TIME_LIMIT["q3"], log=log)
    model_core.require_solution(info, f"Q3(S={cs.n}, 网格{levels}档, η×{eta_scale})")
    prices = {}
    if w:
        wv = dict(zip(w, h.vals(list(w.values()))))
        for i in priced:
            for t in config.YEARS:
                g = max(range(levels), key=lambda g: wv[i, t, g])
                prices[i, t] = float(d_g[g])
    return h, v, info, prices


def solve(base_area: dict | None = None, log: bool = False) -> dict:
    data = data_io.load()
    cs_full = copula.generate()
    print(f"   Copula 场景 {cs_full.n} 个；相关性校验 "
          f"Frobenius={cs_full.diagnostics['Frobenius相对误差']:.4f} "
          f"最大偏差={cs_full.diagnostics['逐元素最大偏差']:.4f} "
          f"{'PASS' if cs_full.diagnostics['通过'] else 'FAIL'}")
    cs = copula.reduce(cs_full, config.N_SCENARIO_Q3_REDUCED)
    print(f"   K-medoids 约简至 {cs.n} 个代表场景用于优化，"
          f"最终方案仍在全部 {cs_full.n} 个场景上评估")

    if base_area is None:
        import q1
        base_area = q1.solve_case(data, LAM)["_area"]

    h, v, info, prices = build_and_solve(data, cs, base_area, log=log)
    area = model_core.extract_area(h, v)
    print(f"   求解 {info['solve_time_s']}s gap={info['mip_gap']:.2%} "
          f"目标 = {info['objective']:,.0f} 元")

    errs = validate.check_plan(data, area)
    validate.report("Q3 种植方案", errs)

    R = _evaluate(data, area, prices, cs)
    stats = evaluate.risk_stats(R, cs.prob, config.CVAR_BETA)
    R_full = _evaluate(data, area, prices, cs_full)
    stats_full = evaluate.risk_stats(R_full, cs_full.prob, config.CVAR_BETA)
    red_err = abs(stats["期望收益_元"] - stats_full["期望收益_元"]) / abs(
        stats_full["期望收益_元"])
    print(f"   期望收益 {stats_full['期望收益_元']:,.0f}（全 {cs_full.n} 场景）"
          f"  CVaR20% {stats_full[f'CVaR_{config.CVAR_BETA:.0%}_元']:,.0f}")
    print(f"   场景约简误差：{cs.n} 场景 {stats['期望收益_元']:,.0f} vs "
          f"{cs_full.n} 场景 {stats_full['期望收益_元']:,.0f} -> {red_err:.2%} "
          f"{'PASS' if red_err < 0.02 else 'FAIL(>2%)'}")

    out = {
        "求解信息": info,
        "场景数": cs.n,
        "Copula校验": {k: val for k, val in cs.diagnostics.items()
                       if k not in ("目标秩相关", "经验秩相关")},
        "风险指标": stats,
        "最优定价偏差": {f"{i}|{t}": round(d, 3) for (i, t), d in sorted(prices.items())},
        "产值加权平均定价偏差": round(weighted_price_dev(data, area, prices), 4),
        "定价档位分布": {f"{v:+.0%}": sum(1 for d in prices.values() if abs(d - v) < 1e-9)
                       for v in sorted(set(prices.values()))},
        "_场景收益": R.tolist(),
        # 联动数据用**全部 50 个场景**：评估是闭式的，不必受优化用的约简集限制
        "_价格销量联动": price_sales_linkage(data, area, prices, cs_full),
        "_area": area,
        "_prices": prices,
    }
    write_result3(data, area, prices)

    # ---- 网格粒度对照：7 档 vs 13 档 ----
    # 关键性质：7 档网格（步长 10%）是 13 档网格（步长 5%）的**子集**，
    # 因此 7 档的任一可行解对 13 档模型也可行 => 13 档的真实最优值必然 ≥ 7 档。
    # 若 13 档跑出的 incumbent 反而更低（实测曾低 13.94%），那纯粹是收敛不足，
    # 不能解读为"加密网格反而变差"。故这里不比 incumbent，而给出严格区间：
    #     离散化增益 ∈ [0, 13档对偶界 − 7档incumbent]
    _, _, info13, _ = build_and_solve(
        data, cs, base_area, levels=config.PRICE_GRID_LEVELS_FINE,
        time_limit=config.TIME_LIMIT_Q3_COMPARE)
    lo = info["objective"]                       # 7 档 incumbent，也是 13 档的可行下界
    hi = info13.get("dual_bound", float("nan"))  # 13 档对偶界（上界）
    gain_hi = (hi - lo) / abs(lo) if hi == hi else float("nan")
    out["网格粒度对照"] = {
        "说明": "7 档网格 ⊂ 13 档网格，故 13 档最优值 ≥ 7 档；incumbent 的高低不可直接比较。",
        "7档_incumbent_元": round(lo, 2),
        "7档_gap": round(info["mip_gap"], 5),
        "13档_incumbent_元": round(info13["objective"], 2),
        "13档_gap": round(info13["mip_gap"], 5),
        "13档_对偶界_元": None if hi != hi else round(hi, 2),
        "离散化增益上界": None if gain_hi != gain_hi else round(gain_hi, 5),
        "结论": ("加密网格的潜在增益不超过 "
                 f"{gain_hi:.2%}，7 档已足够" if gain_hi == gain_hi and gain_hi < 0.05
                 else "13 档未收敛到可判定的程度，仅能断言增益 ≥ 0"),
    }
    print(f"   网格对照：7档 incumbent {lo:,.0f}（gap {info['mip_gap']:.2%}）；"
          f"13档 对偶界 {hi:,.0f} -> 离散化增益 ∈ [0, {gain_hi:.2%}]")

    # ---- 弹性敏感性：η 整体 ±50% ----
    sens = []
    for sc in (0.5, 1.0, 1.5):
        hh, vv, ii, pp = build_and_solve(data, cs, base_area, eta_scale=sc,
                                         time_limit=config.TIME_LIMIT_Q3_SENS)
        ar = model_core.extract_area(hh, vv)
        sens.append({"eta_scale": sc, "目标_元": round(ii["objective"], 2),
                     "gap": round(ii["mip_gap"], 5),
                     "产值加权定价偏差": round(weighted_price_dev(data, ar, pp), 4),
                     "算术平均定价偏差": round(float(np.mean(list(pp.values()))), 4)})
        print(f"   η×{sc}: 目标 {ii['objective']:,.0f}  gap={ii['mip_gap']:.2%}  "
              f"加权定价偏差 {sens[-1]['产值加权定价偏差']:+.1%}")
    out["弹性敏感性"] = sens

    OUT.mkdir(exist_ok=True)
    (OUT / "q3_result.json").write_text(
        json.dumps({k: val for k, val in out.items()
                    if k not in ("_area", "_prices")},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def price_sales_linkage(data, area, prices, cs, pairs=None) -> dict:
    """价格–销量联动数据（图 8）。

    定价是第一阶段决策，**跨场景不变**，若直接按场景画散点会退化成一条竖线。
    因此改为：把目标作物的价格在 ±30% 网格上逐档扫描（其余作物固定在最优档），
    对每一档在全部场景下闭式求出实际销量，得到 档数 × 场景数 个点。
    这样既呈现自价格效应（自身销量随价格下降），也呈现交叉效应
    （替代品销量随其涨价而上升），比原设想的纯场景散点信息量更大。
    """
    pairs = pairs or [("小麦", "玉米")]
    eta, gamma = copula.elasticities()
    grid = price_grid()
    out = {}
    prod = evaluate.production(data, area)

    for a, b in pairs:
        rec = {"price": [], "sales": [], "scenario": [], "对照作物销量": []}
        for d in grid:
            for s in range(cs.n):
                base_p = max((data.param[i, l, k].price
                              for (i, l, k) in data.param if i == a), default=0.0)
                eff_p = base_p * cs.price_mult[s, CI[a], TI[2024]] * (1 + d)
                for t in config.YEARS:
                    D0a = data.demand.get(a, 0.0) * cs.demand_mult[s, CI[a], TI[t]]
                    D0b = data.demand.get(b, 0.0) * cs.demand_mult[s, CI[b], TI[t]]
                    Qa = D0a * (1 - eta[a] * d)
                    Qb = D0b * (1 + gamma.get((b, a), 0.0) * d
                                - eta[b] * prices.get((b, t), 0.0))
                    pa = sum(pv for (i, l, k, tt), pv in prod.items() if i == a and tt == t)
                    pb = sum(pv for (i, l, k, tt), pv in prod.items() if i == b and tt == t)
                    rec["price"].append(eff_p)
                    rec["sales"].append(min(pa, max(Qa, 0.0)))
                    rec["对照作物销量"].append(min(pb, max(Qb, 0.0)))
                    rec["scenario"].append(s)
        out[f"{a}（对照 {b}）"] = rec
    return out


def write_result3(data, area, prices) -> Path:
    """扩展结果表：面积按附件 3 模板，另加「最优定价」工作表。"""
    import openpyxl
    import results_io

    path = results_io.write_plan("result2.xlsx", "result3.xlsx", area)
    wb = openpyxl.load_workbook(path)
    ws = wb.create_sheet("最优定价")
    ws.append(["作物", "年份", "基准价_元每斤", "最优价格偏差", "最优售价_元每斤"])
    for (i, t), dv in sorted(prices.items()):
        base = max((data.param[c, l, k].price
                    for (c, l, k) in data.param if c == i), default=0.0)
        ws.append([i, t, round(base, 3), round(dv, 3), round(base * (1 + dv), 3)])
    wb.save(path)
    print(f"   写入 {path.name}：面积表 + 最优定价表（{len(prices)} 行）")
    return path


def _evaluate(data, area, prices, cs) -> np.ndarray:
    """把最优定价代入，逐场景闭式求收益。

    销量上限必须用**弹性需求函数**，与 MILP 内的约束保持同一口径：
    只降价不放大需求，会系统性低估收益，两边的数字也就不可比、
    失去交叉校验的意义。
    """
    eta, gamma = copula.elasticities()

    def demand_factor(i: str, t: int) -> float:
        d_i = prices.get((i, t), 0.0)
        f = 1.0 - eta[i] * d_i
        for (a, b), g_ij in gamma.items():
            if a == i:
                f += g_ij * prices.get((b, t), 0.0)
        return float(np.clip(f, 0.0, DEMAND_CAP))

    out = np.empty(cs.n)
    for s in range(cs.n):
        out[s] = evaluate.net_revenue(
            data, area, LAM,
            yield_mult=lambda i, l, k, t, s=s: cs.yield_mult[s, CI[i], TI[t]],
            price_mult=lambda i, l, k, t, s=s: (
                cs.price_mult[s, CI[i], TI[t]] * (1.0 + prices.get((i, t), 0.0))),
            demand_mult=lambda i, t, s=s: (
                cs.demand_mult[s, CI[i], TI[t]] * demand_factor(i, t)),
            cost_mult=lambda i, l, k, t, s=s: cs.cost_mult[s, TI[t]],
        )["总净收益"]
    return out


if __name__ == "__main__":
    # 独立运行时以 Q2 的最优方案为定价开放范围的基准（与任务单一致）；
    # 若 Q2 结果尚未生成，则回退到 Q1 情形 2 的方案。
    import results_io
    base = None
    if (OUT / "result2.xlsx").exists():
        base = results_io.read_plan("result2.xlsx")
        print(f"   定价基准：Q2 方案（{len(base)} 个非零种植格）")
    solve(base_area=base, log=False)
