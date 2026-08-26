"""唯一复现命令：依次求解 Q1–Q3，写出结果表/JSON/result*.xlsx，再生成全部图。

用法：  python3 run_all.py
所有随机过程使用 config.SEED = 42 固定种子。HiGHS 在同一份代码下可完全复现
（实测同一模型两次求解的目标值、gap、节点数完全一致）。
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config          # noqa: E402
import q1              # noqa: E402
import q2              # noqa: E402
import q3              # noqa: E402
import figures         # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def manifest(timings: dict) -> dict:
    import numpy, scipy, pandas, matplotlib, openpyxl, highspy
    return {
        "生成时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "输入文件": {
            f.name: {"sha256_16": _sha256(f), "bytes": f.stat().st_size}
            for f in [ROOT / "附件1.xlsx", ROOT / "附件2.xlsx",
                      ROOT / "result1_1.xlsx", ROOT / "result1_2.xlsx",
                      ROOT / "result2.xlsx"] if f.exists()
        },
        "环境": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__,
            # highspy 不暴露 __version__，版本号要问求解器实例
            "highspy": highspy.Highs().version(),
        },
        "关键参数": {
            "SEED": config.SEED,
            "最小种植比例_rho": config.A_MIN_RATIO,
            "CVaR尾部概率_beta": config.CVAR_BETA,
            "风险厌恶_alpha": config.RISK_AVERSION,
            "场景数_Q2": config.N_SCENARIO,
            "场景数_Q3": config.N_SCENARIO_Q3,
            "价格网格档数": config.PRICE_GRID_LEVELS,
            "MIPGap": config.MIP_REL_GAP,
        },
        "各问耗时_s": timings,
    }


def main():
    t_all = time.time()
    timings = {}

    print("[1/4] Q1 确定性 MILP（情形1/情形2 + ρ 敏感性 + 上界校验）...")
    t = time.time()
    o1 = q1.solve()
    timings["q1"] = round(time.time() - t, 1)
    print(f"      情形1 {o1['情形1']['总净收益_元']:,.0f} 元 | "
          f"情形2 {o1['情形2']['总净收益_元']:,.0f} 元")

    print("[2/4] Q2 两阶段随机规划 + CVaR（场景约简 + 有效前沿）...")
    t = time.time()
    o2 = q2.solve()
    timings["q2"] = round(time.time() - t, 1)
    print(f"      期望收益 {o2['风险指标']['期望收益_元']:,.0f} 元")

    print("[3/4] Q3 Copula 相关场景 + 价格网格 MILP ...")
    t = time.time()
    o3 = q3.solve(base_area=o2["_area"])
    timings["q3"] = round(time.time() - t, 1)
    print(f"      期望收益 {o3['风险指标']['期望收益_元']:,.0f} 元")

    print("[4/4] 生成论文插图 ...")
    t = time.time()
    figures.main()
    timings["figures"] = round(time.time() - t, 1)

    out = ROOT / "results" / "复现清单.json"
    out.write_text(json.dumps(manifest(timings), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"完成，总用时 {time.time() - t_all:.0f}s -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
