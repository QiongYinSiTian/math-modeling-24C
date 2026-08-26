"""共享的种植结构模型：变量索引 + 全部第一阶段约束。

Q1/Q2/Q3 共用本模块构建"种什么、种在哪、种多少"的决策结构，
各问只在其上追加各自的收益/场景/定价部分。

实现的约束（编号对应 ../建模修订说明.md）：
    C1 面积上限          Σ_i x[i,j,k,t] ≤ A_j
    C2 开关联动 + 最小面积（M8）  ρ·A_j·y ≤ x ≤ A_j·y
    C3 重茬禁止（M3）    相邻**季次槽位**上 y + y ≤ 1，含同年跨季与 2023 初始状态
    C4 豆类轮作（M1）    **地块层面**对季次求和，窗口 2023-2025 … 2028-2030
    C5 水浇地模式（M12） 一季水稻 或 两季蔬菜，二选一
地块-作物匹配（M4）不写成约束，而是在建变量时就只对合法组合建变量。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import highspy

import config


@dataclass
class PlantingVars:
    """决策变量索引。"""
    x: dict = field(default_factory=dict)   # (crop, block, season, year) -> 面积变量
    y: dict = field(default_factory=dict)   # 同键 -> 是否种植（二元）
    m: dict = field(default_factory=dict)   # (水浇地, year) -> 是否种水稻（二元）

    @property
    def index(self) -> list[tuple]:
        return list(self.x)


def build_structure(
    h: highspy.Highs,
    data,
    plant_2023: dict[tuple[str, str, int], bool],
    a_min_ratio: float = config.A_MIN_RATIO,
) -> PlantingVars:
    """在 h 上建立种植结构变量与 C1–C5 约束。

    data: data_io.ProblemData（提供 .blocks / .area / .param）。

    plant_2023: (crop, block, season) -> 2023 年是否种植（来自附件 2），
                用于重茬的初始状态与豆类轮作首个窗口的常数项。
    """
    v = PlantingVars()

    # ---- 变量：只对合法 (作物, 地块, 季次) 组合建 -------------------------
    for j in data.blocks:
        ty = config.land_type(j)
        A = data.area[j]
        for (t, k) in config.season_slots(ty):
            for i in config.allowed_crops(ty, k):
                v.x[i, j, k, t] = h.addVariable(lb=0.0, ub=A)
                v.y[i, j, k, t] = h.addBinary()

    # ---- C2 开关联动 + 最小种植面积（M8：按地块面积比例）-----------------
    for key, xv in v.x.items():
        _, j, _, _ = key
        A = data.area[j]
        yv = v.y[key]
        h.addConstr(xv <= A * yv)
        h.addConstr(xv >= a_min_ratio * A * yv)

    # ---- C1 每地块每季面积上限 -------------------------------------------
    for j in data.blocks:
        ty = config.land_type(j)
        A = data.area[j]
        for (t, k) in config.season_slots(ty):
            terms = [v.x[i, j, k, t] for i in config.allowed_crops(ty, k)]
            if terms:
                h.addConstr(h.qsum(terms) <= A)

    # ---- C5 水浇地：一季水稻 或 两季蔬菜（M12）----------------------------
    for j in data.blocks:
        if config.land_type(j) != "水浇地":
            continue
        A = data.area[j]
        for t in config.YEARS:
            mv = h.addBinary()
            v.m[j, t] = mv
            # 水稻只在第一季，且需 m=1
            h.addConstr(v.x["水稻", j, 1, t] <= A * mv)
            # 两季蔬菜需 m=0
            veg1 = [v.x[i, j, 1, t] for i in config.VEG_GENERAL]
            h.addConstr(h.qsum(veg1) <= A * (1 - mv))
            veg2 = [v.x[i, j, 2, t] for i in config.VEG_LATE]
            h.addConstr(h.qsum(veg2) <= A * (1 - mv))

    # ---- C3 重茬禁止（M3）------------------------------------------------
    # 采用两条规则的并集（保守口径，见交付说明"建模取舍"）：
    #   (a) 相邻季次槽位：覆盖智慧大棚同年第一季→第二季，以及单季地块的跨年相邻；
    #   (b) 同季次相邻两年：覆盖"中间季结构性为空"的情形——水浇地种水稻时第二季
    #       不存在，若只用 (a)，(t,1) 与 (t+1,1) 在槽位序列中相隔 2，连续两年
    #       种水稻将漏判。
    for j in data.blocks:
        ty = config.land_type(j)
        slots = config.season_slots(ty)
        pos = {s: n for n, s in enumerate(slots)}
        for i in config.CROPS:
            seq = [(t, k) for (t, k) in slots if (i, j, k, t) in v.x]
            if not seq:
                continue
            # 2023 年该地块种过 i，则 2024 年首个可种槽位不得再种
            if any(plant_2023.get((i, j, k), False) for k in (1, 2)):
                t0, k0 = seq[0]
                if pos[(t0, k0)] <= 1:       # 紧接 2023 的头一两个槽位
                    h.addConstr(v.y[i, j, k0, t0] <= 0)
            pairs = set()
            for (t1, k1), (t2, k2) in zip(seq, seq[1:]):        # (a)
                if pos[(t2, k2)] - pos[(t1, k1)] == 1:
                    pairs.add(((t1, k1), (t2, k2)))
            for (t, k) in seq:                                   # (b)
                if (t + 1, k) in pos and (i, j, k, t + 1) in v.y:
                    pairs.add(((t, k), (t + 1, k)))
            for (t1, k1), (t2, k2) in pairs:
                h.addConstr(v.y[i, j, k1, t1] + v.y[i, j, k2, t2] <= 1)

    # ---- C4 豆类轮作（M1：地块层面，对季次求和）---------------------------
    for j in data.blocks:
        ty = config.land_type(j)
        slots = config.season_slots(ty)
        for window in config.LEGUME_WINDOWS:
            # 2023 年落在窗口内且当年种过豆类 -> 该窗口已满足，无需约束
            if config.BASE_YEAR in window and any(
                plant_2023.get((i, j, k), False)
                for i in config.LEGUMES_ORDERED for k in (1, 2)
            ):
                continue
            terms = [
                v.y[i, j, k, t]
                for (t, k) in slots if t in window
                for i in config.LEGUMES_ORDERED if (i, j, k, t) in v.y
            ]
            if not terms:
                raise ValueError(
                    f"地块 {j}（{ty}）在窗口 {window} 内无任何豆类可种，模型不可行"
                )
            h.addConstr(h.qsum(terms) >= 1)

    return v


def add_channels(
    h: highspy.Highs,
    v: PlantingVars,
    data,
    *,
    yield_mult=None,
    demand_mult=None,
    excess_cap: float | None = None,
    tag: str = "",
):
    """按**销售渠道**建立产销平衡（M13）。

    渠道 = (作物 i, 地块类型 l, 季次 k)，共 125 个。价格与亩产都随渠道变化
    （智慧大棚蔬菜有 1.2~1.3 倍冬季溢价），因此产销平衡必须下沉到渠道级：

        prod[i,l,k,t] = Σ_{j: type(j)=l} x[i,j,k,t] · yield[i,l,k] · (1+δ)
        prod[i,l,k,t] = q[i,l,k,t] + s[i,l,k,t]
        Σ_{l,k} q[i,l,k,t] ≤ D_i · (1+r)          （销量上限仍按作物汇总）

    yield_mult(i,l,k,t) / demand_mult(i,t) 用于 Q2/Q3 注入场景扰动，
    默认恒为 1（确定性情形）。返回 (q, s)，键均为 (i, l, k, t)。
    """
    yield_mult = yield_mult or (lambda i, l, k, t: 1.0)
    demand_mult = demand_mult or (lambda i, t: 1.0)

    blocks_of_type: dict[str, list[str]] = {}
    for j in data.blocks:
        blocks_of_type.setdefault(config.land_type(j), []).append(j)

    q, prod = {}, {}
    for (i, l, k) in data.channels():
        base_yield = data.param[i, l, k].yield_
        for t in config.YEARS:
            xs = [v.x[i, j, k, t] for j in blocks_of_type[l] if (i, j, k, t) in v.x]
            if not xs:
                continue
            # 超产量 s 被消去：s = prod − q ≥ 0 等价于 q ≤ prod，第二阶段变量减半。
            # 目标中 q 的系数为 p·(1−λ) > 0，故最优时 q 自然取到 min(产量, 剩余需求)。
            pe = h.qsum(xs) * (base_yield * yield_mult(i, l, k, t))
            qv = h.addVariable(lb=0.0)
            q[i, l, k, t] = qv
            prod[i, l, k, t] = pe
            h.addConstr(qv <= pe)

    by_crop_year: dict[tuple[str, int], list] = {}
    by_crop_year_prod: dict[tuple[str, int], list] = {}
    for (i, _, _, t), qv in q.items():
        by_crop_year.setdefault((i, t), []).append(qv)
    for key, pe in prod.items():
        by_crop_year_prod.setdefault((key[0], key[3]), []).append(pe)
    for (i, t), terms in by_crop_year.items():
        cap = data.demand.get(i, 0.0) * demand_mult(i, t)
        h.addConstr(h.qsum(terms) <= cap)
        if excess_cap is not None:
            # 超产量上限：s = 产量 − 正常销量 ≤ excess_cap · D_i
            # 题面只规定超产按半价出售，未限制折价市场的吸纳能力，
            # 导致最优解靠"大规模超产 + 全部倾销"制造收益（实测占毛收入 74%）。
            h.addConstr(h.qsum(by_crop_year_prod[i, t]) - h.qsum(terms)
                        <= excess_cap * data.demand.get(i, 0.0))
    return q, prod


def revenue_expr(h, data, q, prod, lam: float, price_mult=None):
    """价格按渠道索引（M13）。

    原式 p·(q + λ·s)，代入 s = prod − q 得 p·(λ·prod + (1−λ)·q)，
    与 add_channels 消去 s 的处理一致。
    """
    price_mult = price_mult or (lambda i, l, k, t: 1.0)
    terms = []
    for key, qv in q.items():
        i, l, k, t = key
        p = data.param[i, l, k].price * price_mult(i, l, k, t)
        terms.append(((1.0 - lam) * p) * qv)
        if lam:
            terms.append(prod[key] * (lam * p))
    return h.qsum(terms)


def cost_expr(h, data, v: PlantingVars, cost_mult=None):
    """Σ_{i,j,k,t} c[i,type(j),k] · x[i,j,k,t]，成本按地块类型与季次索引（M2）。"""
    cost_mult = cost_mult or (lambda i, l, k, t: 1.0)
    terms = []
    for (i, j, k, t), xv in v.x.items():
        l = config.land_type(j)
        terms.append((data.param[i, l, k].cost * cost_mult(i, l, k, t)) * xv)
    return h.qsum(terms)


def configure(h: highspy.Highs, time_limit: float, log: bool = False,
              rel_gap: float | None = None) -> None:
    """统一求解器设置。

    注意：必须在 solve_max() / h.maximize() **之前**调用——highspy 的
    maximize() 会立即触发求解，之后再设选项就只对下一次 run() 生效。
    """
    h.setOptionValue("mip_rel_gap",
                     config.MIP_REL_GAP if rel_gap is None else rel_gap)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("random_seed", config.SEED)
    if not log:
        h.setOptionValue("output_flag", False)


def solve_max(h: highspy.Highs, expr, time_limit: float, log: bool = False,
              record: bool = False, rel_gap: float | None = None) -> dict:
    """配置 -> 最大化 -> 返回求解信息。固定"先配置后求解"的顺序。

    record=True 时通过 HiGHS 的 kCallbackMipImprovingSolution 回调记录
    收敛轨迹 (时间, 上界, 下界, gap, 节点数)，用于绘制 MILP 收敛曲线。
    """
    import time as _time

    history: list[dict] = []
    if record:
        def _cb(cb_type, msg, out, inp, user):      # noqa: ARG001
            history.append({
                "t": round(out.running_time, 3),
                "primal": out.mip_primal_bound,
                "dual": out.mip_dual_bound,
                "gap": out.mip_gap,
                "nodes": out.mip_node_count,
            })
        h.setCallback(_cb, None)
        h.startCallback(highspy.cb.kCallbackMipImprovingSolution)

    configure(h, time_limit, log, rel_gap)
    t0 = _time.time()
    h.maximize(expr)                        # highspy: 设目标并立即求解
    status = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    out = {
        "status": status,
        "objective": h.getObjectiveValue(),
        "mip_gap": getattr(info, "mip_gap", float("nan")),
        "dual_bound": getattr(info, "mip_dual_bound", float("nan")),
        "solve_time_s": round(_time.time() - t0, 2),
        "nodes": getattr(info, "mip_node_count", -1),
    }
    if record:
        h.stopCallback(highspy.cb.kCallbackMipImprovingSolution)
        out["convergence"] = history
    # 到达时限但已有可行解，仍是可用结果（gap 已记录在 out 里），不算失败。
    out["has_solution"] = int(getattr(info, "primal_solution_status", 0)) == int(
        highspy.SolutionStatus.kSolutionStatusFeasible)
    return out


def require_solution(info: dict, where: str) -> dict:
    """确认求解产出了可行解；时限中断但有解时放行并提示 gap。"""
    if not info.get("has_solution"):
        raise RuntimeError(f"{where} 未得到可行解：{info['status']}")
    if "ptimal" not in info["status"]:
        print(f"      ! {where} 因{info['status']}提前结束，gap={info['mip_gap']:.2%}")
    return info


def extract_area(h: highspy.Highs, v: PlantingVars, tol: float = 1e-6) -> dict:
    """取出非零种植面积：(crop, block, season, year) -> 亩数。"""
    return {k: val for k, val in zip(v.x, h.vals(list(v.x.values()))) if val > tol}
