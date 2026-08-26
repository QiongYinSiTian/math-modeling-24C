"""生成论文插图（9 张，每张 svg + 300DPI png）。

数据全部读自 results/*.json 与 results/result*.xlsx，不重跑求解。
缺少某问的结果时跳过对应图并提示，便于分阶段出图。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

import config
import plot_style as ps
import results_io

RES = Path(__file__).resolve().parent.parent / "results"


def _load(name: str):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _crop_year_area(area: dict) -> dict:
    out = defaultdict(float)
    for (i, _, _, t), a in area.items():
        out[i, t] += a
    return out


def _top_crops(area: dict, n: int = 10) -> list[str]:
    tot = defaultdict(float)
    for (i, _, _, _), a in area.items():
        tot[i] += a
    return [c for c, _ in sorted(tot.items(), key=lambda kv: -kv[1])[:n]]


# ---------------------------------------------------------------- Q1
def q1_area_stacked(a1: dict, a2: dict):
    top = sorted(set(_top_crops(a1, 9)) | set(_top_crops(a2, 9)))
    colors = {c: ps.QUALITATIVE[i % len(ps.QUALITATIVE)] for i, c in enumerate(top)}
    colors["其他"] = "#BFBFBF"

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
    for ax, area, title in zip(axes, (a1, a2),
                               ("情形 1：超产滞销 (λ=0)", "情形 2：超产半价 (λ=0.5)")):
        cy = _crop_year_area(area)
        bottom = np.zeros(len(config.YEARS))
        for c in top + ["其他"]:
            if c == "其他":
                vals = np.array([
                    sum(v for (i, t2), v in cy.items() if t2 == t and i not in top)
                    for t in config.YEARS])
            else:
                vals = np.array([cy.get((c, t), 0.0) for t in config.YEARS])
            if vals.sum() <= 0:
                continue
            ax.bar(config.YEARS, vals, bottom=bottom, label=c,
                   color=colors[c], edgecolor="white", linewidth=0.5)
            bottom += vals
        ax.set_title(title)
        ax.set_xlabel("年份")
        ax.set_xticks(config.YEARS)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("种植面积 / 亩")
    handles = [Patch(facecolor=colors[c], label=c) for c in top + ["其他"]]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(1.10, 0.5),
               frameon=False, ncol=1)
    # 两季叠加后总量可超过耕地面积（1213 亩），标题里说明避免误读
    fig.suptitle("图 1  问题一：两种超产处理下的逐年作物种植面积构成\n"
                 "（第一季与第二季合计；上限 = 1213 亩 + 第二季可复种 121 亩 = 1334 亩）",
                 y=1.06)
    return ps.export(fig, "q1_area_stacked")


def q1_block_heatmap(area: dict, data):
    cats = ["闲置", "粮食", "豆类", "水稻", "蔬菜", "根菜", "食用菌"]
    cidx = {c: i for i, c in enumerate(cats)}
    blocks = data.blocks
    cols = [(t, k) for t in config.YEARS for k in (1, 2)]
    M = np.zeros((len(blocks), len(cols)))
    for bi, b in enumerate(blocks):
        ty = config.land_type(b)
        for ci, (t, k) in enumerate(cols):
            if (t, k) not in config.season_slots(ty):
                M[bi, ci] = np.nan            # 该地块无此季次
                continue
            here = [(i, a) for (i, jj, kk, tt), a in area.items()
                    if jj == b and kk == k and tt == t]
            M[bi, ci] = cidx[ps.crop_category(max(here, key=lambda x: x[1])[0])] if here else 0

    cmap = ListedColormap([ps.CATEGORY_COLORS[c] for c in cats])
    cmap.set_bad("#FFFFFF")
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.imshow(M, aspect="auto", cmap=cmap,
              norm=BoundaryNorm(np.arange(-0.5, len(cats)), cmap.N))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{t}\n第{k}季" for t, k in cols], fontsize=8)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels(blocks, fontsize=7)
    for x in range(2, len(cols), 2):
        ax.axvline(x - 0.5, color="#666", lw=0.8)
    ax.grid(False)
    ax.set_title("图 2  问题一：54 个真实种植单元的逐年逐季作物结构（情形 2）")
    fig.legend(handles=[Patch(facecolor=ps.CATEGORY_COLORS[c], label=c) for c in cats],
               loc="upper center", bbox_to_anchor=(0.5, 0.055), ncol=7, frameon=False)
    return ps.export(fig, "q1_block_heatmap")


def q1_convergence(o1: dict):
    series = [(n, o1[n]["solver"].get("convergence"), o1[n]["solver"])
              for n in ("情形1", "情形2") if o1.get(n)]
    if not any(s for _, s, _ in series):
        print("      跳过 q1_convergence：结果里无收敛轨迹（需 record=True 重跑）")
        return []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (name, hist, solver) in zip(axes, series):
        if not hist:
            ax.set_visible(False)
            continue
        # 首个改进解出现时尚无有效对偶界（gap=inf），过滤掉非有限的界
        import math
        hist = [h for h in hist if math.isfinite(h["dual"]) and math.isfinite(h["primal"])]
        if not hist:
            ax.set_visible(False)
            continue
        t = [h["t"] for h in hist]
        pr = [h["primal"] for h in hist]
        du = [h["dual"] for h in hist]
        ax.step(t, pr, where="post", color=ps.QUALITATIVE[0], lw=1.8, label="可行解（下界）")
        ax.step(t, du, where="post", color=ps.QUALITATIVE[3], lw=1.8, ls="--", label="最优界（上界）")
        ax.fill_between(t, pr, du, step="post", alpha=0.12, color=ps.QUALITATIVE[3])
        ax.set_xlabel("求解时间 / s")
        ax.set_ylabel("目标函数值 / 元")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(ps.money))
        # 节点数取求解器的最终计数，而非"最后一个改进解被找到时"的计数——
        # 后者对根节点启发式找到最优解的情形会显示为 0，具有误导性。
        ax.set_title(f"{name}（最终 gap {solver['mip_gap']:.2%}，"
                     f"{solver['nodes']:,} 个分支节点，{solver['solve_time_s']:.0f} s）")
        ax.legend(frameon=False)
    fig.suptitle("图 3  问题一：MILP 分支定界收敛过程", y=1.02)
    return ps.export(fig, "q1_convergence")


# ---------------------------------------------------------------- Q2
def q2_revenue_hist(o2: dict):
    R = np.array(o2["_场景收益_30"])
    prob = np.array(o2["_场景概率"])
    st = o2["风险指标"]
    beta = o2["CVaR尾部概率"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(R, bins=12, weights=prob, color=ps.QUALITATIVE[0],
            edgecolor="white", alpha=0.85)
    for key, color, ls in [("期望收益_元", ps.QUALITATIVE[2], "-"),
                           (f"VaR_{beta:.0%}_元", ps.QUALITATIVE[1], "--"),
                           (f"CVaR_{beta:.0%}_元", ps.QUALITATIVE[3], "-.")]:
        ax.axvline(st[key], color=color, ls=ls, lw=2,
                   label=f"{key.rsplit('_', 1)[0]} = {st[key] / 1e4:,.0f} 万元")
    ax.set_xlabel("7 年总净收益 / 元")
    ax.set_ylabel("场景概率")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(ps.money))
    ax.legend(frameon=False)
    ax.set_title(f"图 4  问题二：{o2['场景数']} 个代表场景下的总收益分布"
                 f"（标准差 {st['标准差_元'] / 1e4:,.0f} 万元，"
                 f"变异系数 {st['标准差_元'] / st['期望收益_元']:.2%}）")
    return ps.export(fig, "q2_revenue_hist")


def q2_area_compare(a_q1: dict, a_q2: dict):
    tot1, tot2 = defaultdict(float), defaultdict(float)
    for (i, _, _, _), a in a_q1.items():
        tot1[i] += a
    for (i, _, _, _), a in a_q2.items():
        tot2[i] += a
    crops = [c for c, _ in sorted(
        ((c, tot1.get(c, 0) + tot2.get(c, 0)) for c in set(tot1) | set(tot2)),
        key=lambda kv: -kv[1])[:14]]
    x = np.arange(len(crops))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.2, [tot1.get(c, 0) for c in crops], 0.4,
           label="Q1 确定性方案（情形 2）", color=ps.QUALITATIVE[0])
    ax.bar(x + 0.2, [tot2.get(c, 0) for c in crops], 0.4,
           label="Q2 随机规划方案", color=ps.QUALITATIVE[1])
    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=45, ha="right")
    ax.set_ylabel("7 年累计种植面积 / 亩")
    ax.legend(frameon=False)
    ax.set_title("图 5  问题二：确定性方案与随机规划方案的作物结构差异")
    return ps.export(fig, "q2_area_compare")


def q2_frontier(o2: dict):
    beta = o2["CVaR尾部概率"]
    ck = f"CVaR_{beta:.0%}_元"
    pool = o2.get("有效前沿_全部候选", o2["有效前沿"])
    fr = o2["有效前沿"]
    diag = o2.get("前沿可分辨性", {})

    fig, ax = plt.subplots(figsize=(9, 5.8))
    # 全部候选方案（含被支配的），显示求解产生的散布
    ax.scatter([p[ck] for p in pool], [p["期望收益_元"] for p in pool],
               s=46, color="#B8B8B8", zorder=2, label="候选方案（各 α 求解结果）")
    # 非支配前沿
    ax.plot([f[ck] for f in fr], [f["期望收益_元"] for f in fr], "-o",
            color=ps.QUALITATIVE[0], lw=2, ms=9, zorder=3, label="非支配前沿")
    for f in fr:
        tag = f"α={f['alpha']:.1f}" if isinstance(f.get("alpha"), (int, float)) else f.get("来源", "")
        ax.annotate(tag, (f[ck], f["期望收益_元"]),
                    textcoords="offset points", xytext=(9, -4), fontsize=9)

    # 求解容差参照带：以前沿点为中心，宽度取前沿点的最大 MIP gap。
    # 前沿跨度若落在带内，说明这点差异求解器本身就分辨不出来。
    gap = diag.get("前沿点最大MIP_gap")
    if gap:
        mid = np.mean([f["期望收益_元"] for f in fr])
        ax.axhspan(mid * (1 - gap), mid * (1 + gap), color=ps.QUALITATIVE[3],
                   alpha=0.10, zorder=1, label=f"前沿点 MIP 容差带 ±{gap:.2%}")
    ax.set_xlabel(f"CVaR（尾部概率 β={beta:.0%}）/ 元")
    ax.set_ylabel("期望总净收益 / 元")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plt.FuncFormatter(ps.money))
    ax.legend(frameon=False, loc="lower right")
    se = diag.get("前沿期望跨度_相对", 0)
    sc = diag.get("前沿CVaR跨度_相对", 0)
    ax.set_title(
        f"图 6  问题二：期望收益–CVaR 有效前沿（{diag.get('非支配点数', len(fr))}/"
        f"{diag.get('候选点数', len(pool))} 个非支配点）\n"
        f"前沿期望跨度 {se:.3%}、CVaR 跨度 {sc:.3%}，均小于前沿点 MIP 容差 {(gap or 0):.2%}\n"
        f"—— {diag.get('结论', '')}", fontsize=11)
    return ps.export(fig, "q2_frontier")


# ---------------------------------------------------------------- Q3
def q3_area_diff(a_q2: dict, a_q3: dict):
    t2, t3 = defaultdict(float), defaultdict(float)
    for (i, _, _, t), a in a_q2.items():
        t2[i, t] += a
    for (i, _, _, t), a in a_q3.items():
        t3[i, t] += a
    crops = [c for c, _ in sorted(
        ((c, sum(t2.get((c, t), 0) + t3.get((c, t), 0) for t in config.YEARS))
         for c in {k[0] for k in list(t2) + list(t3)}), key=lambda kv: -kv[1])[:16]]
    M = np.array([[
        (t3.get((c, t), 0) - t2.get((c, t), 0)) / max(t2.get((c, t), 0), 1e-9) * 100
        if t2.get((c, t), 0) > 0 else (100.0 if t3.get((c, t), 0) > 0 else 0.0)
        for t in config.YEARS] for c in crops])
    M = np.clip(M, -100, 100)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(M, cmap=ps.DIVERGING, vmin=-100, vmax=100, aspect="auto")
    ax.set_xticks(range(len(config.YEARS)))
    ax.set_xticklabels(config.YEARS, rotation=45)
    ax.set_yticks(range(len(crops)))
    ax.set_yticklabels(crops)
    ax.grid(False)
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            if abs(M[r, c]) > 5:
                ax.text(c, r, f"{M[r, c]:+.0f}", ha="center", va="center",
                        fontsize=7, color="black" if abs(M[r, c]) < 60 else "white")
    fig.colorbar(im, ax=ax, label="面积变化 / %（Q3 相对 Q2）")
    ax.set_title("图 7  问题三：引入需求弹性与参数相关性后的种植结构调整")
    return ps.export(fig, "q3_area_diff")


def q3_price_sales(o3: dict):
    link = o3.get("_价格销量联动")
    if not link:
        print("      跳过 q3_price_sales：结果里无联动数据")
        return []
    fig, axes = plt.subplots(1, len(link), figsize=(7.2 * len(link), 5.4), squeeze=False)
    for ax, (label, pts) in zip(axes[0], link.items()):
        own, cross = label.split("（对照 ")
        cross = cross.rstrip("）")
        p = np.array(pts["price"])
        q_own = np.array(pts["sales"])
        q_cross = np.array(pts["对照作物销量"])
        # 同一张图上放两条：自价格效应（应下降）与交叉价格效应（替代品应上升）
        for arr, name, color, marker in (
                (q_own, f"{own} 自身销量", ps.QUALITATIVE[0], "o"),
                (q_cross, f"{cross} 销量（替代品）", ps.QUALITATIVE[2], "^")):
            ax.scatter(p, arr, s=26, alpha=0.45, color=color, marker=marker,
                       edgecolor="none", label=name)
            if p.std() > 1e-9:
                k, b = np.polyfit(p, arr, 1)
                xs = np.linspace(p.min(), p.max(), 50)
                ax.plot(xs, k * xs + b, color=color, lw=2.2, ls="--",
                        label=f"　拟合斜率 {k:+,.0f} 斤/(元/斤)")
        ax.set_xlabel(f"{own} 售价 / (元/斤)　（±30% 网格逐档扫描）")
        ax.set_ylabel("年销量 / 斤")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(ps.money))
        ax.legend(frameon=False, fontsize=9)
    n_sc = len(set(link[next(iter(link))]["scenario"]))
    fig.suptitle(f"图 8  问题三：替代作物对的价格–销量联动"
                 f"（{n_sc} 个 Copula 相关场景 × 7 个价格档）\n"
                 "自价格效应为负、交叉价格效应为正，符合替代品的经济含义", y=1.03)
    return ps.export(fig, "q3_price_sales")


def q3_eta_sensitivity(o3: dict):
    sens = o3["弹性敏感性"]
    sc = [s["eta_scale"] for s in sens]
    obj = [s["目标_元"] for s in sens]
    dev = [s.get("产值加权定价偏差", s.get("平均定价偏差", 0)) * 100 for s in sens]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(sc, obj, "-o", color=ps.QUALITATIVE[0], lw=2, ms=8, label="期望收益−α·CVaR")
    ax.set_xlabel("自价格弹性缩放系数 η / η₀")
    ax.set_ylabel("目标函数值 / 元", color=ps.QUALITATIVE[0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(ps.money))
    ax2 = ax.twinx()
    ax2.plot(sc, dev, "-s", color=ps.QUALITATIVE[1], lw=2, ms=7,
             label="产值加权最优定价偏差")
    ax2.set_ylabel("产值加权最优定价偏差 / %", color=ps.QUALITATIVE[1])
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right")
    ax.set_xticks(sc)
    gaps = [s.get("gap", 0) for s in sens]
    ax.set_title("图 9  问题三：自价格弹性 ±50% 扰动下的收益与定价响应\n"
                 f"（三点预算相同，MIP gap {min(gaps):.1%}–{max(gaps):.1%}；"
                 "定价偏差为第一阶段决策，受 gap 影响远小于目标值）", fontsize=11)
    return ps.export(fig, "q3_eta_sensitivity")


# ---------------------------------------------------------------- 入口
def main():
    import data_io

    ps.setup()
    data = data_io.load()
    made = []

    o1 = _load("q1_result.json")
    if o1 and (RES / "result1_1.xlsx").exists():
        a1 = results_io.read_plan("result1_1.xlsx")
        a2 = results_io.read_plan("result1_2.xlsx")
        made += q1_area_stacked(a1, a2)
        made += q1_block_heatmap(a2, data)
        made += q1_convergence(o1)
    else:
        print("      跳过 Q1 图：缺 q1_result.json 或 result1_*.xlsx")

    o2 = _load("q2_result.json")
    if o2 and (RES / "result2.xlsx").exists():
        aq2 = results_io.read_plan("result2.xlsx")
        made += q2_revenue_hist(o2)
        made += q2_area_compare(results_io.read_plan("result1_2.xlsx"), aq2)
        made += q2_frontier(o2)
    else:
        print("      跳过 Q2 图：缺 q2_result.json 或 result2.xlsx")

    o3 = _load("q3_result.json")
    if o3 and (RES / "result3.xlsx").exists():
        made += q3_area_diff(results_io.read_plan("result2.xlsx"),
                             results_io.read_plan("result3.xlsx"))
        made += q3_price_sales(o3)
        made += q3_eta_sensitivity(o3)
    else:
        print("      跳过 Q3 图：缺 q3_result.json 或 result3.xlsx")

    print(f"      共导出 {len(made)} 个文件（{len(made) // 2} 张图 × svg+png）")
    return made


if __name__ == "__main__":
    main()
