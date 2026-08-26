"""按附件 3 模板写结果表。

模板（根目录 result1_1.xlsx / result1_2.xlsx / result2.xlsx）是**只读源**，
每次运行读模板 -> 填数 -> 另存到 results/，绝不原地修改。

模板结构（由 _scan_template 在运行时反查，不硬编码行号）：
    sheet 名 = '2024'..'2030'
    第 1 行   = 表头，第 2 列 '地块名'，第 3~43 列 = 41 种作物
    第一季区  = 54 个地块（A1-A6,B1-B14,C1-C6,D1-D8,E1-E16,F1-F4）
    第二季区  = 28 个地块（D1-D8,E1-E16,F1-F4）
模板注(2)：单季作物的亩数填在**第一季**单元格。
"""
from __future__ import annotations

import warnings
from pathlib import Path

import openpyxl

import config

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = ROOT
OUT_DIR = ROOT / "results"

SEASON_LABELS = {"第一季": 1, "第二季": 2}


def _scan_template(ws) -> tuple[dict[str, int], dict[tuple[str, int], int]]:
    """反查模板布局。

    返回 (作物名 -> 列号, (地块名, 季次) -> 行号)。
    表头中 '菠菜 '/'生菜 ' 带尾随空格，统一 strip 后匹配。
    """
    col_of_crop: dict[str, int] = {}
    for c in range(3, ws.max_column + 1):
        name = ws.cell(1, c).value
        if name and str(name).strip():
            col_of_crop[str(name).strip()] = c

    missing = set(config.CROPS) - col_of_crop.keys()
    extra = col_of_crop.keys() - set(config.CROPS)
    if missing or extra:
        raise ValueError(
            f"模板表头与 config.CROPS 不一致：缺 {sorted(missing)}，多 {sorted(extra)}"
        )

    row_of: dict[tuple[str, int], int] = {}
    season = None
    for r in range(2, ws.max_row + 1):
        label = ws.cell(r, 1).value
        if label:
            key = str(label).replace("\n", "").strip()
            if key not in SEASON_LABELS:
                break                      # 进入表尾注释区
            season = SEASON_LABELS[key]
        block = ws.cell(r, 2).value
        if season is None or not block:
            continue
        row_of[(str(block).strip(), season)] = r
    return col_of_crop, row_of


def write_plan(template_name: str, out_name: str, area) -> Path:
    """把种植面积写入模板副本。

    area: dict[(crop, block, season, year)] -> 亩数（仅含 > 0 的项）
    单季地块的面积统一记在 season=1，与模板注(2)一致。
    """
    src = TEMPLATE_DIR / template_name
    if not src.exists():
        raise FileNotFoundError(f"模板缺失：{src}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # 模板 header/footer 无法解析，无影响
        wb = openpyxl.load_workbook(src)

    written = 0
    for year in config.YEARS:
        ws = wb[str(year)]
        col_of_crop, row_of = _scan_template(ws)
        for (crop, block, season, t), val in area.items():
            if t != year or val <= 0:
                continue
            key = (block, season)
            if key not in row_of:
                raise KeyError(f"模板中无 {block} 第{season}季 的行（{year} 年）")
            ws.cell(row_of[key], col_of_crop[crop]).value = round(float(val), 3)
            written += 1

    OUT_DIR.mkdir(exist_ok=True)
    dst = OUT_DIR / out_name
    wb.save(dst)
    print(f"   写入 {dst.name}：{written} 个非零单元格")
    return dst


def read_plan(name: str, from_results: bool = True) -> dict:
    """回读已写出的结果表 -> (crop, block, season, year) -> 亩数。

    出图直接读这里，不必重跑求解——种植面积矩阵已经以模板格式完整落盘。
    """
    src = (OUT_DIR if from_results else TEMPLATE_DIR) / name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(src, data_only=True)
    area: dict = {}
    for year in config.YEARS:
        ws = wb[str(year)]
        col_of_crop, row_of = _scan_template(ws)
        for (block, season), r in row_of.items():
            for crop, c in col_of_crop.items():
                val = ws.cell(r, c).value
                if isinstance(val, (int, float)) and val > 0:
                    area[crop, block, season, year] = float(val)
    return area


def template_blocks(template_name: str = "result1_1.xlsx") -> dict[str, set[int]]:
    """从模板反查每个地块可用的季次集合，用于与附件 1 交叉校验。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(TEMPLATE_DIR / template_name)
    _, row_of = _scan_template(wb["2024"])
    out: dict[str, set[int]] = {}
    for block, season in row_of:
        out.setdefault(block, set()).add(season)
    return out
