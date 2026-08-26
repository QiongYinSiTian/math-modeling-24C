"""问题二：不确定条件下的两阶段随机规划 + CVaR。

第一阶段（here-and-now）：x, y, m —— 种植方案，不依赖场景
第二阶段（wait-and-see）：q[s] —— 各场景下的实际销量

目标： max Σ_s π_s·R_s − α·CVaR_β(−R_s)
CVaR（M5/M6 修订）： ζ + (1/β)·Σ_s π_s·z_s,  z_s ≥ −R_s − ζ,  z_s ≥ 0,  β = 0.20
超产处理沿用问题一情形 2（λ = 0.5）。
"""
from __future__ import annotations

import json
from pathlib import Path

import highspy
import numpy as np

import config
import data_io
import evaluate
import model_core
import results_io
import scenarios
import validate

OUT = Path(__file__).resolve().parent.parent / "results"
LAM = config.LAMBDA_CASE2
CI, TI = evaluate.CI, evaluate.TI


def build_and_solve(data, ss, alpha: float, beta: float = config.CVAR_BETA,
                    time_limit: float = None, log: bool = False,
                    rel_gap: float | None = None):
    h = highspy.Highs()
    v = model_core.build_structure(h, data, data.planted_2023())
    cost = model_core.cost_expr(
        h, data, v, cost_mult=lambda i, l, k, t: ss.cost_mult[TI[t]])

    R = []
    for s in range(ss.n):
        q, prod = model_core.add_channels(
            h, v, data,
            yield_mult=lambda i, l, k, t, s=s: ss.yield_mult[s, CI[i], TI[t]],
            demand_mult=lambda i, t, s=s: ss.demand_mult[s, CI[i], TI[t]],
        )
        rev = model_core.revenue_expr(
            h, data, q, prod, LAM,
            price_mult=lambda i, l, k, t, s=s: ss.price_mult[s, CI[i], TI[t]],
        )
        R.append(rev - cost)

    # ---- CVaR 线性化（Rockafellar–Uryasev，β = 尾部概率）----
    inf = highspy.kHighsInf
    zeta = h.addVariable(lb=-inf, ub=inf)
    z = [h.addVariable(lb=0.0) for _ in range(ss.n)]
    for s in range(ss.n):
        h.addConstr(z[s] >= -R[s] - zeta)
    cvar = zeta + h.qsum([float(ss.prob[s]) / beta * z[s] for s in range(ss.n)])

    expected = h.qsum([float(ss.prob[s]) * R[s] for s in range(ss.n)])
    obj = expected - alpha * cvar

    info = model_core.solve_max(h, obj, time_limit or config.TIME_LIMIT["q2"],
                                log=log, rel_gap=rel_gap)
    model_core.require_solution(info, f"Q2(α={alpha}, S={ss.n})")
    return h, v, info


def _vss(stats: dict, stats_q1: dict, info_q2: dict, info_q1: dict) -> dict:
    """随机规划价值（VSS）及其可分辨性。

    VSS = Q2 随机规划方案 − Q1 确定性方案（在同一组场景下评估）。
    理论上 VSS ≥ 0：随机规划的目标就是最大化场景期望，确定性方案是它的可行解之一。
    但两个方案各自带约 1% 的最优性容差，若 |VSS| 远小于容差，测得的数值
    （含符号）纯属噪声——实测同一模型两轮分别给出 +427,181 与 −3,456，符号都会翻。
    因此必须连同可分辨性一起报告，不能只给一个数。
    """
    ck = f"CVaR_{config.CVAR_BETA:.0%}_元"
    base = stats["期望收益_元"]
    d_exp = stats["期望收益_元"] - stats_q1["期望收益_元"]
    d_cvar = stats[ck] - stats_q1[ck]
    tol = max(info_q2["mip_gap"], info_q1["mip_gap"])
    resolvable = bool(abs(d_exp) / base > 3 * tol)
    return {
        "Q2方案": stats,
        "Q1方案在同场景下": stats_q1,
        "期望收益提升_元": round(d_exp, 2),
        "期望收益提升_相对": round(d_exp / base, 6),
        "CVaR改善_元": round(d_cvar, 2),
        "两方案最大MIP_gap": round(tol, 5),
        "VSS是否可分辨": resolvable,
        "结论": ("随机规划相对确定性规划有可测量的优势" if resolvable else
                 "VSS 的绝对值远小于求解容差，本题不确定性水平下随机规划"
                 "相对确定性规划无可测量优势（符号亦不稳定，不应据此下结论）"),
    }


def solve(log: bool = False) -> dict:
    data = data_io.load()
    ss = scenarios.generate()
    print(f"   场景：LHS {config.N_SCENARIO_RAW} -> K-medoids 约简至 {ss.n}")

    h, v, info = build_and_solve(data, ss, config.RISK_AVERSION, log=log)
    area = model_core.extract_area(h, v)
    print(f"   求解 {info['solve_time_s']}s  gap={info['mip_gap']:.2%}  "
          f"目标(期望−α·CVaR) = {info['objective']:,.0f} 元")

    errs = validate.check_plan(data, area)
    validate.report("Q2 第一阶段方案", errs)

    # ---- 场景收益分布与风险指标（闭式求值）----
    R30 = evaluate.over_scenarios(data, area, ss, LAM)
    stats = evaluate.risk_stats(R30, ss.prob, config.CVAR_BETA)
    print(f"   期望收益 {stats['期望收益_元']:,.0f}  标准差 {stats['标准差_元']:,.0f}  "
          f"CVaR20% {stats[f'CVaR_{config.CVAR_BETA:.0%}_元']:,.0f}")

    # ---- 场景约简误差：同一方案在 200 个原始场景下评估 ----
    R200 = evaluate.over_scenarios(data, area, ss.raw, LAM)
    m30, m200 = stats["期望收益_元"], float(R200.mean())
    red_err = abs(m30 - m200) / abs(m200)
    print(f"   场景约简误差：30 场景期望 {m30:,.0f} vs 200 场景 {m200:,.0f} "
          f"-> {red_err:.2%} {'PASS' if red_err < 0.02 else 'FAIL(>2%)'}")

    # ---- 与 Q1 情形2 方案对比 ----
    import q1
    q1r = q1.solve_case(data, LAM)
    R30_q1 = evaluate.over_scenarios(data, q1r["_area"], ss, LAM)
    stats_q1 = evaluate.risk_stats(R30_q1, ss.prob, config.CVAR_BETA)

    results_io.write_plan("result2.xlsx", "result2.xlsx", area)

    out = {
        "求解信息": info,
        "场景数": ss.n,
        "风险厌恶系数": config.RISK_AVERSION,
        "CVaR尾部概率": config.CVAR_BETA,
        "风险指标": stats,
        "场景约简误差": {
            "期望_30场景_元": round(m30, 2),
            "期望_200场景_元": round(m200, 2),
            "相对误差": round(red_err, 5),
            "通过": bool(red_err < 0.02),
        },
        "对比_Q1情形2": _vss(stats, stats_q1, info, q1r["solver"]),
        "_场景收益_30": R30.tolist(),
        "_场景收益_200": R200.tolist(),
        "_场景概率": ss.prob.tolist(),
        "_area": area,
    }

    # ---- 有效前沿：α 从 0 到 1 ----
    # 每个 α 单独求解都带独立的最优性容差，而本问题的风险-收益跨度与容差同量级，
    # 直接连线会出现"期望与 CVaR 同时上升"的非单调点（实测确有）。
    # 因此：把所有 α 的解汇成候选池 -> 同一场景集下闭式精确评估 -> 取非支配集。
    ck = f"CVaR_{config.CVAR_BETA:.0%}_元"
    pool = [{"alpha": config.RISK_AVERSION, "来源": "主解", **stats,
             "gap": round(info["mip_gap"], 5), "status": info["status"]}]
    for a in config.ALPHA_SWEEP:
        hh, vv, ii = build_and_solve(data, ss, a, time_limit=240, rel_gap=0.002)
        ar = model_core.extract_area(hh, vv)
        st = evaluate.risk_stats(
            evaluate.over_scenarios(data, ar, ss, LAM), ss.prob, config.CVAR_BETA)
        pool.append({"alpha": a, "来源": "α 扫描", **st,
                     "gap": round(ii["mip_gap"], 5), "status": ii["status"]})
        print(f"   α={a:.1f}  期望 {st['期望收益_元']:,.0f}  CVaR {st[ck]:,.0f}"
              f"  (gap {ii['mip_gap']:.2%})")
    pool.append({"alpha": None, "来源": "Q1 确定性方案", **stats_q1,
                 "gap": None, "status": "—"})
    # ---- 参数变化表：场景数 S 的收敛性 ----
    # 注意：不同 S 的 MILP 难度不同，若统一时限则大 S 会因未收敛而目标值偏低，
    # 那反映的是求解难度而非场景近似的统计收敛性。故显式记录 gap 与是否收敛，
    # 解读时必须排除未收敛的行。
    conv = []
    for S in (10, 30, 50, 100):
        ss_s = scenarios.generate(n_rep=S)
        hh, vv, ii = build_and_solve(data, ss_s, config.RISK_AVERSION, time_limit=300)
        ar = model_core.extract_area(hh, vv)
        Rall = evaluate.over_scenarios(data, ar, ss.raw, LAM)
        # 该方案也是一个合法候选，纳入前沿候选池——评估是闭式的，不额外求解
        pool.append({"alpha": config.RISK_AVERSION, "来源": f"S={S} 方案",
                     **evaluate.risk_stats(
                         evaluate.over_scenarios(data, ar, ss, LAM),
                         ss.prob, config.CVAR_BETA),
                     "gap": round(ii["mip_gap"], 5), "status": ii["status"]})
        converged = "ptimal" in ii["status"]
        conv.append({"S": S, "求解时间_s": ii["solve_time_s"],
                     "gap": round(ii["mip_gap"], 5), "已收敛": converged,
                     "在200场景下的期望_元": round(float(Rall.mean()), 2)})
        print(f"   S={S:3d}  {ii['solve_time_s']:6.1f}s  gap={ii['mip_gap']:.2%}"
              f"  {'收敛' if converged else '未收敛(受时限)'}"
              f"  200场景期望 {Rall.mean():,.0f}")
    out["参数变化表_场景数"] = conv
    front = evaluate.pareto_front(pool, ck, "期望收益_元")
    # 可分辨性诊断必须只看**前沿本身**的跨度：若用全部候选的跨度，
    # 那个跨度是被严重未收敛的劣解撑大的，拿它跟 max gap 比是循环论证。
    out["有效前沿_全部候选"] = pool
    out["有效前沿"] = front
    base = stats["期望收益_元"]
    span_c = max(f[ck] for f in front) - min(f[ck] for f in front)
    span_e = max(f["期望收益_元"] for f in front) - min(f["期望收益_元"] for f in front)
    gap_front = max((f["gap"] for f in front if f["gap"] is not None), default=0.0)
    resolvable = bool(min(span_c, span_e) / base > 3 * gap_front)
    out["前沿可分辨性"] = {
        "非支配点数": len(front), "候选点数": len(pool),
        "前沿CVaR跨度_元": round(span_c, 2),
        "前沿CVaR跨度_相对": round(span_c / base, 6),
        "前沿期望跨度_元": round(span_e, 2),
        "前沿期望跨度_相对": round(span_e / base, 6),
        "前沿点最大MIP_gap": gap_front,
        "跨度是否显著大于求解容差": resolvable,
        "结论": ("风险-收益权衡可分辨" if resolvable else
                 "权衡方向正确但幅度小于求解容差，风险偏好对最优方案影响不显著"),
    }
    print(f"   前沿：{len(front)}/{len(pool)} 个非支配点；"
          f"期望跨度 {span_e / base:.3%}、CVaR 跨度 {span_c / base:.3%} "
          f"vs 前沿点最大 gap {gap_front:.2%} -> "
          f"{'可分辨' if resolvable else '不可分辨（幅度小于求解容差）'}")


    out["参数变化表_场景数_说明"] = (
        "在 200 个原始场景下评估各 S 得到的方案。未收敛的行（已收敛=false）其"
        "期望值偏低反映的是 MILP 求解难度随场景数上升，而非场景近似质量下降，"
        "解读收敛性时应仅比较已收敛的行。")

    OUT.mkdir(exist_ok=True)
    (OUT / "q2_result.json").write_text(
        json.dumps({k: val for k, val in out.items() if k != "_area"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    solve(log=False)
