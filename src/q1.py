"""问题一：确定性条件下 2024–2030 年多年种植优化（MILP）。

情形 1（λ=0）：超过预期销售量的部分滞销，收益为 0
情形 2（λ=0.5）：超出部分按 2023 年销售价格的 50% 降价出售

模型 = model_core 的种植结构（C1–C5）+ 渠道级产销平衡（M13）。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import highspy

import config
import data_io
import model_core
import results_io
import validate

OUT = Path(__file__).resolve().parent.parent / "results"


def solve_case(data, lam: float, a_min_ratio: float = config.A_MIN_RATIO,
               time_limit: float = None, log: bool = False,
               record: bool = False) -> dict:
    """求解单个情形，返回结果字典。"""
    h = highspy.Highs()
    v = model_core.build_structure(h, data, data.planted_2023(), a_min_ratio)
    q, prod = model_core.add_channels(h, v, data)

    obj = model_core.revenue_expr(h, data, q, prod, lam) - model_core.cost_expr(h, data, v)
    info = model_core.solve_max(
        h, obj, time_limit or config.TIME_LIMIT["q1"], log=log, record=record
    )
    model_core.require_solution(info, f"Q1(λ={lam}, ρ={a_min_ratio})")

    area = model_core.extract_area(h, v)
    qv = dict(zip(q, h.vals(list(q.values()))))
    # 超产量已被消去，由解出的面积回算：s = 产量 − 正常销量
    prod_val = defaultdict(float)
    for (i, j, k, t), a in area.items():
        prod_val[i, config.land_type(j), k, t] += a * data.param[i, config.land_type(j), k].yield_
    sv = {key: max(0.0, prod_val.get(key, 0.0) - val) for key, val in qv.items()}

    # ---- 逐年净收益（用解出的变量重算，不依赖求解器目标值）----
    rev_y, cost_y = defaultdict(float), defaultdict(float)
    for (i, l, k, t), val in qv.items():
        p = data.param[i, l, k].price
        rev_y[t] += p * val + lam * p * sv[i, l, k, t]
    for (i, j, k, t), a in area.items():
        cost_y[t] += data.param[i, config.land_type(j), k].cost * a
    net_y = {t: rev_y[t] - cost_y[t] for t in config.YEARS}
    total = sum(net_y.values())

    if abs(total - info["objective"]) > max(1.0, 1e-6 * abs(total)):
        raise RuntimeError(
            f"目标值自洽性校验失败：重算 {total:.2f} vs 求解器 {info['objective']:.2f}"
        )

    # ---- 作物级汇总 ----
    crop_area = defaultdict(float)
    for (i, j, k, t), a in area.items():
        crop_area[i, t] += a
    crop_sale = defaultdict(float)
    crop_excess = defaultdict(float)
    for (i, l, k, t), val in qv.items():
        crop_sale[i, t] += val
        crop_excess[i, t] += sv[i, l, k, t]

    errs = validate.check_plan(data, area, a_min_ratio,
                               demand={k: v for k, v in crop_sale.items()})
    validate.report(f"λ={lam}, ρ={a_min_ratio}", errs)

    land_use = defaultdict(float)
    for (i, j, k, t), a in area.items():
        land_use[t, k] += a
    total_land = sum(data.area.values())

    return {
        "lambda": lam,
        "_valid": not errs,
        "土地利用率": {f"{t}s{k}": round(a / total_land, 4)
                     for (t, k), a in sorted(land_use.items())},
        "a_min_ratio": a_min_ratio,
        "solver": info,
        "总净收益_元": round(total, 2),
        "各年净收益_元": {str(t): round(net_y[t], 2) for t in config.YEARS},
        "各年收入_元": {str(t): round(rev_y[t], 2) for t in config.YEARS},
        "各年成本_元": {str(t): round(cost_y[t], 2) for t in config.YEARS},
        "总超产量_斤": round(sum(sv.values()), 2),
        "_area": area,
        "_crop_area": {f"{i}|{t}": round(a, 3) for (i, t), a in sorted(crop_area.items())},
        "_crop_sale": {f"{i}|{t}": round(a, 2) for (i, t), a in sorted(crop_sale.items())},
        "_crop_excess": {f"{i}|{t}": round(a, 2) for (i, t), a in sorted(crop_excess.items())
                         if a > 1e-6},
    }


def hhi(area: dict) -> float:
    """种植集中度（Herfindahl 指数），用于分散度敏感性分析。"""
    tot = defaultdict(float)
    for (i, _, _, t), a in area.items():
        tot[i, t] += a
    grand = sum(tot.values())
    return sum((a / grand) ** 2 for a in tot.values()) if grand else 0.0


def solve(log: bool = False) -> dict:
    data = data_io.load()
    out: dict = {}

    for name, lam, tpl in [("情形1", config.LAMBDA_CASE1, "result1_1.xlsx"),
                           ("情形2", config.LAMBDA_CASE2, "result1_2.xlsx")]:
        r = solve_case(data, lam, log=log, record=True)
        print(f"   {name}(λ={lam})  总净收益 {r['总净收益_元']:,.0f} 元"
              f"  gap={r['solver']['mip_gap']:.2%}  {r['solver']['solve_time_s']}s")
        results_io.write_plan(tpl, tpl, r["_area"])
        out[name] = r

    # ---- 对比分析表：情形1 vs 情形2（任务单硬性要求）----
    c1, c2 = out["情形1"], out["情形2"]
    diff_area = {}
    for key in set(c1["_crop_area"]) | set(c2["_crop_area"]):
        a1v, a2v = c1["_crop_area"].get(key, 0.0), c2["_crop_area"].get(key, 0.0)
        if abs(a2v - a1v) > 1e-6:
            diff_area[key] = round(a2v - a1v, 3)
    crop_tot = lambda r: {  # noqa: E731
        c: round(sum(v for k, v in r["_crop_area"].items() if k.split("|")[0] == c), 2)
        for c in {k.split("|")[0] for k in r["_crop_area"]}}
    t1, t2 = crop_tot(c1), crop_tot(c2)
    out["对比分析表_情形1vs情形2"] = {
        "总净收益_元": {"情形1": c1["总净收益_元"], "情形2": c2["总净收益_元"],
                     "差额": round(c2["总净收益_元"] - c1["总净收益_元"], 2),
                     "相对提升": round(c2["总净收益_元"] / c1["总净收益_元"] - 1, 4)},
        "总超产量_斤": {"情形1": c1["总超产量_斤"], "情形2": c2["总超产量_斤"],
                     "差额": round(c2["总超产量_斤"] - c1["总超产量_斤"], 2)},
        "各年净收益_元": {str(t): {"情形1": c1["各年净收益_元"][str(t)],
                                "情形2": c2["各年净收益_元"][str(t)]}
                       for t in config.YEARS},
        "各作物7年累计面积_亩": {c: {"情形1": t1.get(c, 0.0), "情形2": t2.get(c, 0.0),
                                "差额": round(t2.get(c, 0.0) - t1.get(c, 0.0), 2)}
                            for c in sorted(set(t1) | set(t2),
                                            key=lambda c: -(t1.get(c, 0) + t2.get(c, 0)))},
        "MIP_gap": {"情形1": c1["solver"]["mip_gap"], "情形2": c2["solver"]["mip_gap"]},
    }
    print(f"   对比：情形2 较情形1 总收益 "
          f"{out['对比分析表_情形1vs情形2']['总净收益_元']['相对提升']:+.1%}，"
          f"超产量 {c1['总超产量_斤']:,.0f} -> {c2['总超产量_斤']:,.0f} 斤")

    # ---- 参数变化表：最小种植比例 ρ 的敏感性（M8）----
    sweep = []
    for rho in config.A_MIN_RATIO_SWEEP:
        r = solve_case(data, config.LAMBDA_CASE2, a_min_ratio=rho)
        sweep.append({
            "rho": rho,
            "总净收益_元": r["总净收益_元"],
            "HHI集中度": round(hhi(r["_area"]), 4),
            "非零种植格数": len(r["_area"]),
        })
        print(f"   ρ={rho}  收益 {r['总净收益_元']:,.0f}  HHI {sweep[-1]['HHI集中度']}"
              f"  格数 {sweep[-1]['非零种植格数']}")
    out["参数变化表_最小种植比例"] = sweep

    # ---- 上界校验：松弛重茬与豆类轮作后收益必须不低于完整模型 ----
    out["上界校验"] = _relaxed_upper_bound(data, config.LAMBDA_CASE2,
                                           out["情形2"]["总净收益_元"])

    OUT.mkdir(exist_ok=True)
    serial = {k: ({kk: vv for kk, vv in val.items() if not kk.startswith("_area")}
                  if isinstance(val, dict) else val)
              for k, val in out.items()}
    (OUT / "q1_result.json").write_text(
        json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _relaxed_upper_bound(data, lam: float, full_obj: float) -> dict:
    """松弛重茬/豆类轮作后重解——其最优值必须 ≥ 完整模型，否则建模有误。"""
    import model_core as mc

    h = highspy.Highs()
    v = mc.PlantingVars()
    for j in data.blocks:
        ty = config.land_type(j)
        A = data.area[j]
        for (t, k) in config.season_slots(ty):
            for i in config.allowed_crops(ty, k):
                v.x[i, j, k, t] = h.addVariable(lb=0.0, ub=A)
    for j in data.blocks:
        ty = config.land_type(j)
        for (t, k) in config.season_slots(ty):
            xs = [v.x[i, j, k, t] for i in config.allowed_crops(ty, k)]
            if xs:
                h.addConstr(h.qsum(xs) <= data.area[j])
    q, s = mc.add_channels(h, v, data)
    obj = mc.revenue_expr(h, data, q, s, lam) - mc.cost_expr(h, data, v)
    info = mc.solve_max(h, obj, 120)
    ok = bool(info["objective"] >= full_obj - 1.0)
    print(f"   上界校验：松弛解 {info['objective']:,.0f} >= 完整解 {full_obj:,.0f} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return {"松弛上界_元": round(info["objective"], 2),
            "完整模型_元": full_obj, "通过": ok}


if __name__ == "__main__":
    solve(log=False)
