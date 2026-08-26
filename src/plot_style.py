"""论文插图统一样式。

样式约定取自 modelviz-skill 模板库的科研绘图规范：
    serif 字体族、font.size≈12–14、pdf/ps fonttype=42（矢量文字可编辑）、
    低饱和科研配色、去除顶右边框、浅色网格。
中文与拉丁统一用 Songti SC（衬线，自带拉丁字形），避免混排时的缺字问题。

每张图导出 .svg（矢量可编辑）+ 300 DPI .png（论文插图用）。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# 低饱和科研配色（定性），足够 12 类区分
QUALITATIVE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860",
    "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD", "#B07AA1", "#76B7B2",
]
# 地块类型配色（Q1 热力图按作物大类着色）
CATEGORY_COLORS = {
    "粮食": "#8FBC8F", "豆类": "#4C956C", "水稻": "#5B8FF9",
    "蔬菜": "#DD8452", "根菜": "#C44E52", "食用菌": "#8172B3", "闲置": "#EDEDED",
}
SEQUENTIAL = "YlGnBu"
DIVERGING = "RdBu_r"


def setup() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        # Songti SC 必须排在首位：matplotlib 按列表顺序选定单一字体渲染整段文字，
        # 若 Times New Roman 在前，中文会全部渲染成豆腐块（实测 4 条缺字告警）。
        # Songti SC 自带衬线拉丁字形，中英混排风格一致。
        "font.serif": ["Songti SC", "STSong", "Times New Roman", "DejaVu Serif"],
        "font.sans-serif": ["Songti SC", "PingFang SC", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.unicode_minus": False,      # 中文字体下负号显示为方块的经典坑
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,               # 矢量文字保持可编辑，不转曲
        "ps.fonttype": 42,
    })


def export(fig, name: str) -> list[Path]:
    """同时导出 svg 与 300 DPI png。"""
    FIG_DIR.mkdir(exist_ok=True)
    out = []
    for ext, dpi in (("svg", None), ("png", 300)):
        p = FIG_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi) if dpi else fig.savefig(p)
        out.append(p)
    plt.close(fig)
    return out


def crop_category(crop: str) -> str:
    """作物 -> 绘图用大类。"""
    import config
    if crop in config.LEGUMES:
        return "豆类"
    if crop in config.RICE:
        return "水稻"
    if crop in config.GRAIN:
        return "粮食"
    if crop in config.VEG_LATE:
        return "根菜"
    if crop in config.MUSHROOM:
        return "食用菌"
    return "蔬菜"


def money(x, _pos=None) -> str:
    """元 -> 万元/亿元，避免坐标轴上一长串零。"""
    ax = abs(x)
    if ax >= 1e8:
        return f"{x / 1e8:.2f}亿"
    if ax >= 1e4:
        return f"{x / 1e4:.0f}万"
    return f"{x:.0f}"
