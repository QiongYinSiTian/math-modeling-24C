"""后验校验：直接扫描求解结果，独立于求解器复核全部约束。

求解器报告 Optimal 不等于模型写对了——建模错误会让求解器"正确地"解一个错的模型。
本模块不看任何求解器内部状态，只用解出的面积矩阵重新检查题目的每一条规则。
"""
from __future__ import annotations

from collections import defaultdict

import config

TOL = 1e-6


def check_plan(data, area: dict, a_min_ratio: float = config.A_MIN_RATIO,
               demand: dict | None = None) -> list[str]:
    """校验种植方案。area: (crop, block, season, year) -> 亩数（仅非零项）。

    返回违规描述列表，空列表表示全部通过。
    """
    errs: list[str] = []
    planted = set(area)

    # --- 1 地块-作物匹配 & 最小种植面积 ---
    for (i, j, k, t), val in area.items():
        ty = config.land_type(j)
        if i not in config.allowed_crops(ty, k):
            errs.append(f"非法组合：{i} 种在 {j}({ty}) 第{k}季")
        if val < a_min_ratio * data.area[j] - TOL:
            errs.append(f"低于最小种植面积：{i}/{j}/{k}/{t} = {val:.4f} "
                        f"< {a_min_ratio * data.area[j]:.4f}")
        if val > data.area[j] + TOL:
            errs.append(f"单项超过地块面积：{i}/{j}/{k}/{t} = {val:.4f} > {data.area[j]}")

    # --- 2 每地块每季面积上限 ---
    used = defaultdict(float)
    for (i, j, k, t), val in area.items():
        used[j, k, t] += val
    for (j, k, t), tot in used.items():
        if tot > data.area[j] + TOL:
            errs.append(f"超面积：{j} 第{k}季 {t} 年 {tot:.4f} > {data.area[j]}")

    # --- 3 重茬（相邻槽位 ∪ 同季次相邻两年）---
    for j in data.blocks:
        ty = config.land_type(j)
        slots = config.season_slots(ty)
        for i in config.CROPS:
            for n in range(len(slots) - 1):
                (t1, k1), (t2, k2) = slots[n], slots[n + 1]
                if (i, j, k1, t1) in planted and (i, j, k2, t2) in planted:
                    errs.append(f"重茬(相邻槽)：{i}/{j} {t1}季{k1} -> {t2}季{k2}")
            for (t, k) in slots:
                if (i, j, k, t) in planted and (i, j, k, t + 1) in planted:
                    errs.append(f"重茬(同季跨年)：{i}/{j} 第{k}季 {t} -> {t+1}")
    # 与 2023 年的衔接
    for (i, j, k) in data.plant_2023:
        ty = config.land_type(j)
        first = config.season_slots(ty)[0]
        if (i, j, first[1], first[0]) in planted:
            errs.append(f"重茬(接 2023)：{i}/{j} 2023 -> {first[0]}季{first[1]}")

    # --- 4 三年豆类轮作（地块层面）---
    for j in data.blocks:
        ty = config.land_type(j)
        for w in config.LEGUME_WINDOWS:
            ok = (config.BASE_YEAR in w and any(
                data.plant_2023.get((i, j, k), 0) > 0
                for i in config.LEGUMES_ORDERED for k in (1, 2)))
            ok = ok or any((i, j, k, t) in planted for i in config.LEGUMES_ORDERED
                           for (t, k) in config.season_slots(ty) if t in w)
            if not ok:
                errs.append(f"豆类轮作窗口未满足：{j} {w}")

    # --- 5 水浇地模式二选一 ---
    for j in data.blocks:
        if config.land_type(j) != "水浇地":
            continue
        for t in config.YEARS:
            rice = ("水稻", j, 1, t) in planted
            veg = any((i, j, k, t) in planted for k in (1, 2)
                      for i in config.VEG_GENERAL + config.VEG_LATE)
            if rice and veg:
                errs.append(f"水浇地模式冲突：{j} {t} 年 水稻与蔬菜并存")

    # --- 6 销量上限（若提供了逐年销量）---
    if demand is not None:
        for (i, t), sold in demand.items():
            cap = data.demand.get(i, 0.0)
            if sold > cap + max(TOL, abs(cap) * 1e-9):
                errs.append(f"超销量上限：{i} {t} 年 卖出 {sold:.2f} > D_i {cap:.2f}")

    return errs


def report(name: str, errs: list[str], limit: int = 10) -> bool:
    status = "PASS" if not errs else f"FAIL ({len(errs)} 条)"
    print(f"   后验校验 {name}: {status}")
    for e in errs[:limit]:
        print(f"      {e}")
    if len(errs) > limit:
        print(f"      ... 另有 {len(errs) - limit} 条")
    return not errs
