"""全局常量、作物分类与地块-作物匹配规则。

本文件只包含**来自题面的结构性规则**（作物分类、季次规则、匹配关系），
不含任何来自附件的数值（面积/亩产/成本/价格），后者由 data_io.py 读取。

修订口径见 ../建模修订说明.md。
"""

SEED = 42

# ---------------------------------------------------------------- 时间
YEARS = list(range(2024, 2031))      # 决策年份，7 年
BASE_YEAR = 2023                     # 已知初始状态（附件 2）
SEASONS = (1, 2)

# 豆类轮作窗口（M1）：从 2023 年起的每个三年滑窗
LEGUME_WINDOWS = [(t, t + 1, t + 2) for t in range(BASE_YEAR, 2031 - 2)]

# ---------------------------------------------------------------- 作物
# 顺序严格对齐附件 3 模板表头（result1_1.xlsx 第 1 行第 3~43 列）。
# 注意 '菠菜 ' 与 '生菜 ' 在模板中带尾随空格，此处存规范名，写表时按列索引定位。
GRAIN = [
    "黄豆", "黑豆", "红豆", "绿豆", "爬豆",
    "小麦", "玉米", "谷子", "高粱", "黍子",
    "荞麦", "南瓜", "红薯", "莜麦", "大麦",
]                                     # 粮食类（不含水稻），只种在平旱地/梯田/山坡地
RICE = ["水稻"]                       # 仅水浇地，单季
VEG_GENERAL = [
    "豇豆", "刀豆", "芸豆", "土豆", "西红柿", "茄子", "菠菜", "青椒",
    "菜花", "包菜", "油麦菜", "小青菜", "黄瓜", "生菜", "辣椒",
    "空心菜", "黄心菜", "芹菜",
]                                     # 普通蔬菜：水浇地/普通大棚第一季、智慧大棚两季
VEG_LATE = ["大白菜", "白萝卜", "红萝卜"]   # 仅水浇地第二季
MUSHROOM = ["榆黄菇", "香菇", "白灵菇", "羊肚菌"]  # 仅普通大棚第二季

CROPS = GRAIN + RICE + VEG_GENERAL + VEG_LATE + MUSHROOM
assert len(CROPS) == 41, len(CROPS)

# 豆类（M1 轮作约束）：粮食豆类 + 蔬菜豆类
LEGUMES = {"黄豆", "黑豆", "红豆", "绿豆", "爬豆", "豇豆", "刀豆", "芸豆"}
# 迭代豆类时一律用这个有序列表（理由同 allowed_crops：集合迭代顺序不确定）
LEGUMES_ORDERED = [c for c in CROPS if c in LEGUMES]

# 自价格弹性分类（Q3）
ELASTICITY_CLASS = (
    {c: "grain" for c in GRAIN + RICE}
    | {c: "veg" for c in VEG_GENERAL + VEG_LATE}
    | {c: "mushroom" for c in MUSHROOM}
)
SELF_ELASTICITY = {"grain": 0.3, "veg": 0.8, "mushroom": 1.0}

# ---------------------------------------------------------------- 地块
# 地块名前缀 -> 地块类型。数量对齐附件 3 模板（第一季 54 行）。
LAND_TYPE_BY_PREFIX = {
    "A": "平旱地",      # A1-A6
    "B": "梯田",        # B1-B14
    "C": "山坡地",      # C1-C6
    "D": "水浇地",      # D1-D8
    "E": "普通大棚",    # E1-E16
    "F": "智慧大棚",    # F1-F4
}
EXPECTED_BLOCK_COUNT = {"平旱地": 6, "梯田": 14, "山坡地": 6,
                        "水浇地": 8, "普通大棚": 16, "智慧大棚": 4}

# 一年两季的地块类型（其余为单季）
TWO_SEASON_TYPES = {"水浇地", "普通大棚", "智慧大棚"}


def land_type(block: str) -> str:
    """由地块名（如 'B12'）推断地块类型。"""
    try:
        return LAND_TYPE_BY_PREFIX[block[0]]
    except KeyError:
        raise ValueError(f"未知地块名前缀：{block!r}") from None


_CROP_ORDER = {c: n for n, c in enumerate(CROPS)}


def allowed_crops(block_type: str, season: int) -> list[str]:
    """(地块类型, 季次) -> 允许种植的作物列表（M4：直接作用于真实地块）。

    **必须返回有序列表而非集合**：模型按此顺序创建决策变量，而 Python 的
    集合迭代顺序取决于字符串哈希，`PYTHONHASHSEED` 每个进程随机，
    会导致变量构建顺序逐次不同 -> 分支定界路径不同 -> 在 gap 容差内
    落到不同的解。实测同一进程内多次求解完全一致、跨进程却给出四个不同
    目标值（61.90M / 61.97M / 61.99M / 62.11M），根因即在此。
    顺序取附件 1 的作物编号顺序（即 CROPS 的顺序）。

    水浇地第一季同时包含水稻与普通蔬菜，二者的互斥由 model_core 的模式
    二元变量 m[j,t] 处理（M12），而不是在此处切分。
    """
    if block_type in ("平旱地", "梯田", "山坡地"):
        pool = GRAIN if season == 1 else []
    elif block_type == "水浇地":
        pool = RICE + VEG_GENERAL if season == 1 else VEG_LATE
    elif block_type == "普通大棚":
        pool = VEG_GENERAL if season == 1 else MUSHROOM
    elif block_type == "智慧大棚":
        pool = VEG_GENERAL                # 两季均可
    else:
        raise ValueError(f"未知地块类型：{block_type!r}")
    return sorted(pool, key=_CROP_ORDER.__getitem__)


def season_slots(block_type: str) -> list[tuple[int, int]]:
    """该地块类型的有序季次槽位序列，用于重茬约束（M3）。

    单季地块  -> [(2024,1), (2025,1), ...]
    两季地块  -> [(2024,1), (2024,2), (2025,1), (2025,2), ...]
    相邻槽位在时间上连续，因此同年跨季的重茬也能被约束到。
    """
    ks = (1, 2) if block_type in TWO_SEASON_TYPES else (1,)
    return [(t, k) for t in YEARS for k in ks]


# ---------------------------------------------------------------- 模型参数
A_MIN_RATIO = 0.2                    # M8：最小种植面积 = ratio * 地块面积
A_MIN_RATIO_SWEEP = (0.1, 0.2, 0.4)  # 敏感性分析档位

LAMBDA_CASE1 = 0.0                   # Q1 情形 1：超产滞销
LAMBDA_CASE2 = 0.5                   # Q1 情形 2：超产半价

# Q2：两阶段随机规划
N_SCENARIO_RAW = 200                 # LHS 初始采样数
N_SCENARIO = 30                      # K-medoids 约简后的代表场景数
CVAR_BETA = 0.20                     # M6：尾部概率（原任务单 0.05，S=30 下退化）
RISK_AVERSION = 0.3                  # α
ALPHA_SWEEP = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)   # 有效前沿扫描

# 确定性趋势（题面给定）
COST_GROWTH = 0.05                   # 种植成本年均增长
VEG_PRICE_GROWTH = 0.05              # 蔬菜价格年均增长
MOREL_PRICE_DECLINE = 0.05           # 羊肚菌价格年均下降（固定值）
MUSHROOM_PRICE_DECLINE = (0.01, 0.05)  # 其他食用菌年降区间（不确定）

# 不确定区间（题面给定）
WHEAT_CORN_DEMAND_GROWTH = (0.05, 0.10)
OTHER_DEMAND_CHANGE = (-0.05, 0.05)
YIELD_FLUCTUATION = (-0.10, 0.10)

# Q3：Copula 相关场景 + 价格网格
N_SCENARIO_Q3 = 50
# Q3 优化用的代表场景数（K-medoids 约简，最终仍在全部 50 个场景上评估）。
# 理由：50 场景下 900s 只能到 4.75% gap，横向对照全被收敛差异污染。
N_SCENARIO_Q3_REDUCED = 20
PRICE_BAND = 0.30                    # 价格波动限制：基准价 ±30%
PRICE_GRID_LEVELS = 7                # M7：网格档数（-30%..+30% 均匀 7 档）
# 只对产值最高的若干作物开放定价：实测 S=10/180s 下，20 种 -> gap 3.19%，
# 12 种 -> gap 1.28%（规模减半、gap 减半以上），故定档 12 种。
N_PRICED_CROPS = 12
PRICE_GRID_LEVELS_FINE = 13          # 网格加密对照，用于评估离散化误差
CROSS_ELASTICITY_SUB = (0.2, 0.4)    # 替代品交叉弹性区间（正）
CROSS_ELASTICITY_COMP = (-0.2, -0.1)  # 互补品交叉弹性区间（负）
# 目标秩相关（Gaussian Copula）
RANK_CORR = {
    ("cost", "price"): 0.6,
    ("yield", "price"): -0.4,
    ("demand_sub", "demand_sub"): 0.5,
    ("demand_veg", "demand_mushroom"): 0.3,
}

# ---------------------------------------------------------------- 求解器
MIP_REL_GAP = 0.01
# Q3 是三问中最难的 MILP（约 8400 个二元变量 × 20 场景），1% gap 在合理时间内
# 达不到；算力优先给主解，对照实验保证预算相等以保可比性，gap 如实披露。
TIME_LIMIT = {"q1": 300, "q2": 600, "q3": 1500}
TIME_LIMIT_Q3_COMPARE = 750          # 网格对照
TIME_LIMIT_Q3_SENS = 500             # 弹性敏感性（三个 η 预算必须相同）
