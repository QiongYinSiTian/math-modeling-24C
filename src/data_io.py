"""读取附件 1/2，构建模型所需的全部数据结构。

两处**必须**注意的数据特性（详见 ../数据审计报告.md）：

1. 附件 2「2023 年的农作物种植情况」的「种植地块」列使用**合并单元格**，
   87 行数据里有 33 行地块名为空，需前向填充。不填充会漏掉全部第二季记录，
   导致大白菜/萝卜/食用菌等 11 种作物的 D_i 被误算为 0。

2. 附件 2「2023 年统计的相关数据」中**智慧大棚只有「第二季」一组参数**（18 行），
   没有第一季。按题面智慧大棚每年种两季蔬菜，故两季共用该组参数。

3. 销售价格**随地块类型变化**（智慧大棚蔬菜为其他棚型的 1.2 倍，冬季溢价），
   因此价格必须按 (作物, 地块类型, 季次) 索引，不能只按作物索引。
"""
from __future__ import annotations

import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import openpyxl

import config

ROOT = Path(__file__).resolve().parent.parent
SEASON_MAP = {"单季": 1, "第一季": 1, "第二季": 2}


def _s(v):
    return str(v).strip() if v is not None else None


@dataclass(frozen=True)
class CropParam:
    """(作物, 地块类型, 季次) 的技术经济参数。"""
    yield_: float      # 亩产量 斤/亩
    cost: float        # 种植成本 元/亩
    price_lo: float    # 销售单价区间下界 元/斤
    price_hi: float

    @property
    def price(self) -> float:
        """区间中值（建模口径，见修订说明 M2）。"""
        return (self.price_lo + self.price_hi) / 2


@dataclass
class ProblemData:
    area: dict[str, float]                              # 地块名 -> 面积
    param: dict[tuple[str, str, int], CropParam]        # (作物, 地块类型, 季次)
    plant_2023: dict[tuple[str, str, int], float]       # (作物, 地块, 季次) -> 面积
    demand: dict[str, float]                            # 作物 -> D_i（斤/年）

    @property
    def blocks(self) -> list[str]:
        return sorted(self.area, key=lambda b: (b[0], int(b[1:])))

    def planted_2023(self) -> dict[tuple[str, str, int], bool]:
        """model_core 需要的 0/1 形式。"""
        return {k: v > 0 for k, v in self.plant_2023.items()}

    def channels(self) -> list[tuple[str, str, int]]:
        """(作物, 地块类型, 季次) 销售渠道列表——价格与亩产均按此索引。"""
        return sorted(self.param)


def _parse_price(text: str) -> tuple[float, float]:
    m = re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", text) or re.fullmatch(r"([\d.]+)", text)
    if not m:
        raise ValueError(f"无法解析销售单价：{text!r}")
    g = m.groups()
    return float(g[0]), float(g[-1])


def load(root: Path = ROOT) -> ProblemData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb1 = openpyxl.load_workbook(root / "附件1.xlsx", data_only=True)
        wb2 = openpyxl.load_workbook(root / "附件2.xlsx", data_only=True)

    # ---- 附件1：地块面积 ----
    ws = wb1["乡村的现有耕地"]
    area: dict[str, float] = {}
    for r in range(2, ws.max_row + 1):
        name = _s(ws.cell(r, 1).value)
        if not name:
            continue
        declared = _s(ws.cell(r, 2).value)
        if declared != config.land_type(name):
            raise ValueError(f"{name} 地块类型不符：附件称 {declared}")
        area[name] = float(ws.cell(r, 3).value)

    # ---- 附件1：作物名与编号（交叉校验 config.CROPS 的顺序）----
    ws = wb1["乡村种植的农作物"]
    ordered = []
    for r in range(2, ws.max_row + 1):
        no = _s(ws.cell(r, 1).value)
        if not no or not no.isdigit():
            continue
        ordered.append(_s(ws.cell(r, 2).value))
    if ordered != config.CROPS:
        raise ValueError("附件1 作物顺序与 config.CROPS 不一致")

    # ---- 附件2：技术经济参数 ----
    ws = wb2["2023年统计的相关数据"]
    param: dict[tuple[str, str, int], CropParam] = {}
    for r in range(2, ws.max_row + 1):
        ltype = _s(ws.cell(r, 4).value)
        if not ltype:
            continue                     # 表尾注释行
        crop = _s(ws.cell(r, 3).value)
        k = SEASON_MAP[_s(ws.cell(r, 5).value)]
        lo, hi = _parse_price(_s(ws.cell(r, 8).value))
        param[crop, ltype, k] = CropParam(
            yield_=float(ws.cell(r, 6).value),
            cost=float(ws.cell(r, 7).value),
            price_lo=lo, price_hi=hi,
        )

    # 智慧大棚：附件2 只给第二季，两季共用同一组参数
    for (crop, ltype, k) in list(param):
        if ltype == "智慧大棚" and k == 2 and (crop, ltype, 1) not in param:
            param[crop, ltype, 1] = param[crop, ltype, 2]

    # 覆盖性校验：config 认为合法的组合必须都有参数
    need = {
        (c, config.land_type(b), k)
        for b in area
        for (_, k) in config.season_slots(config.land_type(b))
        for c in config.allowed_crops(config.land_type(b), k)
    }
    if missing := need - param.keys():
        raise ValueError(f"附件2 缺少 {len(missing)} 个参数组合，例如 {sorted(missing)[:5]}")

    # ---- 附件2：2023 年种植情况（合并单元格前向填充）----
    ws = wb2["2023年的农作物种植情况"]
    plant_2023: dict[tuple[str, str, int], float] = defaultdict(float)
    current_block = None
    for r in range(2, ws.max_row + 1):
        if b := _s(ws.cell(r, 1).value):
            current_block = b
        crop = _s(ws.cell(r, 3).value)
        raw_area = ws.cell(r, 5).value
        season = _s(ws.cell(r, 6).value)
        if not crop or raw_area is None or season not in SEASON_MAP:
            continue
        if current_block not in area:
            raise ValueError(f"第 {r} 行地块 {current_block!r} 不在附件1 中")
        k = SEASON_MAP[season]
        ltype = config.land_type(current_block)
        if crop not in config.allowed_crops(ltype, k):
            raise ValueError(f"第 {r} 行：{crop} 不可种在 {current_block}({ltype}) 第{k}季")
        plant_2023[crop, current_block, k] += float(raw_area)

    # ---- D_i：由 2023 年 面积 × 亩产 推导（M9）----
    demand: dict[str, float] = defaultdict(float)
    for (crop, block, k), a in plant_2023.items():
        demand[crop] += a * param[crop, config.land_type(block), k].yield_

    return ProblemData(area=area, param=dict(param),
                       plant_2023=dict(plant_2023), demand=dict(demand))


if __name__ == "__main__":
    d = load()
    print(f"地块 {len(d.area)} 个，总面积 {sum(d.area.values()):.1f} 亩")
    print(f"参数组合 {len(d.param)} 个，2023 种植记录 {len(d.plant_2023)} 条")
    print(f"D_i > 0 的作物 {sum(1 for c in config.CROPS if d.demand.get(c, 0) > 0)}/41")
