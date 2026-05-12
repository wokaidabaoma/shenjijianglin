#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Backtest 6.1.4 — KF-SSVI 波动率曲面套利（完整注释教学版）
=============================================================================

【策略概述】
本策略基于 SVI（Stochastic Volatility Inspired）参数化的隐含波动率曲面，
通过卡尔曼滤波（Kalman Filter）追踪曲面参数的动态变化，当参数偏离历史中枢
（Z-score 超过阈值）时，建立结构性期权组合，等待参数回归。

【SVI 模型简介】
SVI 用 5 个参数描述某一到期日的波动率微笑：
  w(k) = a + b * [ρ(k-m) + √((k-m)² + σ²)]
  其中 k = log(K/F) 是对数价值系数，w(k) 是总方差（IV² × T）
  - a：曲面整体水平（ATM 总方差）
  - b：曲线斜率/翅膀宽度（越大 = 翅膀越贵）
  - ρ：偏度（负数 = 左偏，put 更贵，A 股典型）
  - m：微笑最低点位置
  - σ：曲率（ATM 附近的弯曲程度）

【五种交易策略】
1. Level    ：a 参数偏高/低 → 卖出/买入 ATM 跨式（straddle）
2. Skewness ：ρ 参数偏高/低 → Risk Reversal（风险逆转）
3. Kurtosis ：b 参数偏高/低 → 蝶式价差（butterfly spread）
4. TermStructure：近/远月曲面斜率异常 → 日历价差（calendar spread）
5. Mispricing  ：单合约 IV 偏离理论曲面 → 单腿买卖

【已修复的问题（相对 6.1.2/6.1.3）】
[Fix-A] 平仓查找使用全量快照（ms_full），避免合约移出 moneyness 区间后
        亏损被隐藏（原代码记录开仓价 → PnL=0，虚假乐观）
[Fix-B] SVI 拟合区间扩大到 [0.90, 1.10]，交易执行仍限 [0.95, 1.05]
        原因：只用 5% 的区间拟合 5 个参数会导致参数识别性崩溃
[Fix-C] TermStructure 方向修正：z_ts>0 → 远月贵 → 应卖远买近（原代码方向反了）
[Fix-D] Kurtosis 三腿重合检查：若 ATM 与翼的行权价相同则放弃（退化为单腿）
[Fix-E] Mispricing 净 Delta 暴露上限：防止大量同向单腿堆积成方向押注
[Fix-F] TermStructure Z-score 统计修正：历史均值/std 不包含当前点

【本版新增调整（基于实盘回测诊断）】
[Adj-1] Z_EXIT = 0.1（更低 → 持仓更久，给均值回归充分时间）
[Adj-2] 止损区分结构性（0.15）和单腿（0.20），避免 bid-ask 噪声触发止损
[Adj-3] 最小名义价值过滤：手续费不得超过名义价值的 MAX_COMM_RATIO，
        防止小合约被手续费完全侵蚀
[Adj-4] 研究模式新增 Z-score 自相关分析（诊断信号是动量还是均值回归）
[Adj-5] 各策略最短持仓时间（MIN_HOLD_SEC）：
        Mispricing=10min / Skewness=20min / Level=30min
        Kurtosis=30min / TermStructure=60min
        防止 Z_EXIT 被短期噪声抖动触发、手续费白交两次

【关于持续亏损的诊断】
从实盘回测数据发现：KF 残差 Z-score 在 1 分钟频率下具有"动量性"
（正自相关），而非"均值回归性"（负自相关）。这意味着：
- b 偏高 → b 继续涨 → 做空翅膀亏损
- b 偏低 → b 继续跌 → 做多翅膀亏损
解决方向：加长信号窗口（5min 或日频），或用自相关分析找到合适的信号频率。
=============================================================================
"""

# ── Python 标准库 ──────────────────────────────────────────────────────────
from __future__ import annotations   # 允许在类型注解中使用字符串前向引用

import pickle                         # 用于序列化/反序列化 KF 状态（跨日持久化）
import warnings                       # 屏蔽非关键警告
from collections import deque         # 双端队列，用于固定长度的滚动窗口
from datetime import datetime         # 生成运行时间戳
from pathlib import Path              # 面向对象的文件路径操作
from typing import Dict, List, Optional, Tuple  # 类型注解

# ── 第三方库 ───────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')                 # 使用无显示器的后端（服务器/Mac 非交互模式）
import matplotlib.dates as mdates     # 日期轴格式化
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

import numpy as np                    # 数值计算核心
import pandas as pd                   # 数据处理
from scipy.optimize import minimize   # L-BFGS-B 优化器（SVI 拟合）
from scipy.special import ndtr        # 正态分布 CDF（比 scipy.stats.norm.cdf 更快）
from scipy.stats import norm as sp_norm  # 正态分布（用于 Vega 计算）

warnings.filterwarnings('ignore')

# 中文字体配置（macOS/Linux 通用）
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


# ══════════════════════════════════════════════════════════════════════════
#  §1  全局配置
#  所有策略参数集中在这里，方便调参时一目了然
# ══════════════════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent                           # 脚本所在目录
DATA_DIR = BASE_DIR.parent / 'output' / 'option_snapshots' # 30s 快照 parquet 文件
RUN_TS   = datetime.now().strftime('%Y%m%d_%H%M%S')        # 本次运行时间戳
OUT_DIR  = BASE_DIR / f'run614_{RUN_TS}'                   # 输出目录
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

# ── §1.1 运行模式 ──────────────────────────────────────────────────────────
RESEARCH_MODE = True    # True = 研究模式：不限开仓次数，输出信号分析报告
                        # False = 执行模式：限制每合约最大持仓数
FREQ_MODE     = '1min'  # 采样频率：'1min' 或 '5min'
                        # 直接从 30s 快照中等间隔取样，不重新计算任何字段

# ── §1.2 采样与拟合参数 ────────────────────────────────────────────────────
# 触发曲面重算的条件（满足任意一个即触发）：
T_MAX_SEC       = 60 if FREQ_MODE == '1min' else 300  # (a) 最大时间间隔（秒）
DELTA_F_TRIGGER = 0.0015  # (b) 标的价格变动超过 0.15% 时立即触发
SVI_MIN_POINTS  = 5       # SVI 拟合最少需要几个有效数据点
EPSILON_SKIP    = 1e-4    # 如果 KF 创新（innovation）极小，跳过本次更新节省算力

# [Fix-B] 拟合区间 vs 交易区间分离
# SVI 拟合需要更宽的区间以保证 5 个参数可识别（否则 m/ρ/σ 在极窄区间线性相关）
FIT_MONEYNESS_LO   = 0.90  # SVI 拟合用：K/F 最低 0.90
FIT_MONEYNESS_HI   = 1.10  # SVI 拟合用：K/F 最高 1.10
TRADE_MONEYNESS_LO = 0.95  # 交易执行用：K/F 最低 0.95（流动性更好的区间）
TRADE_MONEYNESS_HI = 1.05  # 交易执行用：K/F 最高 1.05

# 无套利约束惩罚系数（SVI 拟合时施加，防止曲面出现套利机会）
BUTTERFLY_LAMBDA = 40.0   # 蝶式无套利惩罚强度（g(k) >= 0 约束）
CALENDAR_LAMBDA  = 25.0   # 日历无套利惩罚强度（远月总方差 >= 近月）
SPREAD_WIDE_THR  = 0.10   # bid-ask 价差 / mid > 10% 视为报价过宽（目前仅记录）

# ── §1.3 卡尔曼滤波参数 ────────────────────────────────────────────────────
# Q 矩阵（过程噪声协方差）：控制参数允许游走的速度
# Q 越大 → KF 越信任新观测，参数追踪越快但噪声越大
# Q 越小 → KF 越信任历史，参数平滑但响应慢
# 5 个参数的游走速度不同：a（整体水平）变化最快，b/σ 变化最慢
KF_Q_DIAG_BASE    = np.array([1e-5, 1e-6, 5e-6, 1e-6, 1e-6])
                    # 对应 [a,    b,    rho,  m,    sig]
KF_Q_5MIN_SCALE   = 5.0  # 5min 模式下 Q 放大倍数（采样间隔长，允许更多游走）
KF_Q_JUMP_SCALE   = 5.0  # 连续大 innovation 时 Q 临时放大（适应市场跳跃）

# R 矩阵（观测噪声协方差）：SVI 拟合结果的可信度
# R 越大 → KF 对新观测越不信任（权重低），参数更平滑
KF_R_BASE_DIAG    = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
KF_R_NOISY        = 10.0  # 报价异常（crossed market）时 R 放大倍数

# 自适应 Q：连续 N 次大 innovation 时触发 Q 放大
ADAPTIVE_Q_CONSEC = 3     # 连续几次超过 3σ 才触发
KF_STATE_FILE     = OUT_DIR / 'kf_state.pkl'  # KF 状态持久化路径

# ── §1.4 信号参数 ──────────────────────────────────────────────────────────
# Z-score 阈值：参数残差 / 历史标准差 > Z_BASE 时产生信号
Z_BASE       = 2.0   # 自适应 Z 阈值的基准值（实际阈值 = Z_BASE × (1 + 0.5 × VIX分位数)）

# [Adj-1] Z_EXIT = 0.1（原代码 0.5 太高，会过早平仓）
# 逻辑：Z_EXIT 越低 → 需要更多回归才触发平仓 → 持仓时间越长 → 给均值回归更多机会
# 注意：Z_EXIT 低会增加手续费次数（因为平仓更少），需要权衡
Z_EXIT       = 0.1

PARAM_WIN    = 30   # 计算 KF 参数残差 Z-score 的滚动窗口（触发快照数量）
TS_SLOPE_WIN = 20   # TermStructure 斜率历史窗口长度
MISP_Z_WIN   = 60   # Mispricing 单合约 IV 残差窗口长度
VIX_RANK_WIN = 60   # ATM IV 分位数历史窗口（交易日数）
OTM_TARGET_K = 0.05 # Skewness/Kurtosis 翅膀目标对数价值系数（约 5% OTM）

# ── §1.5 执行参数 ──────────────────────────────────────────────────────────
COMMISSION_PER_LEG    = 15     # 每腿每次（开或平）手续费（元）
CONTRACT_MULT         = 100    # 合约乘数（1 手 = 100 份）
INITIAL_CAPITAL       = 2_000_000  # 初始资金（元）
MARGIN_RATIO          = 0.5    # 保证金比例（期权买方为权利金，卖方为名义价值×比例）
MAX_POSITIONS         = 40     # 最大同时持仓数（风控上限）

# 单合约最大持仓数：研究模式无限制（评估信号），执行模式限制为 3 笔
N_MAX_PER_CONTRACT    = 3 if not RESEARCH_MODE else int(1e9)

MONTHLY_LOSS_LIMIT    = 0.15   # 月度亏损上限（初始资金的 15%）→ 超过则当月停止开仓
NO_OPEN_DAYS          = 6      # 到期前 N 个交易日禁止开仓新头寸
FORCE_CLOSE_DAYS      = 5      # 到期前 N 个交易日起强制平仓

# [Adj-2] 区分结构性组合与单腿的止损比例
# 结构性组合（蝶式/跨式/日历）：止损 15%，给策略足够的运作空间
# 单腿 Mispricing：止损 20%，因为单腿 delta 敞口更大、风险更集中
# 注意：期权 bid-ask spread 本身约 5-10%，止损不能低于这个值
SPREAD_STOP_LOSS_STRUCTURAL = 0.15  # 结构性组合止损比例（相对名义价值）
SPREAD_STOP_LOSS_SINGLE     = 0.20  # 单腿止损比例

# [Adj-3] 最小名义价值过滤：避免小合约被手续费完全侵蚀
# 例：单腿 Mispricing 的手续费 = 30元，要求名义价值 >= 30/0.02 = 1500元
MAX_COMM_RATIO = 0.02  # 手续费不得超过名义价值的 2%

# [Fix-E] 全组合净 Delta 绝对值上限（防止 Mispricing 单腿堆积成方向押注）
NET_DELTA_CAP = 5.0   # 净 delta 超过此值时，停止新增 Mispricing 开仓

# ── §1.6 各策略最短持仓时间（秒）─────────────────────────────────────────
# 【为什么需要最短持仓时间？】
# Z_EXIT=0.1 的设计目标是"给均值回归充足时间"，但如果开仓后下一个快照
# Z-score 恰好因噪声抖动到 0.1 以下，仓位会立即平仓，
# 结果是：付了两次手续费，几乎没有持仓时间，策略完全没有机会发挥。
#
# 不同策略的信号时间尺度差异巨大：
#   Mispricing：IV 残差回归最快，但也需要数分钟
#   Level/Skewness：整体 IV 水平和偏度回归需要数十分钟
#   Kurtosis：b 参数在回测中显示动量性，需要更长时间
#   TermStructure：期限结构变化最慢，需要 1 小时以上
#
# 实盘数据中大量 30-90 秒平仓（spread_stop_loss 或 z_exit）是手续费黑洞的根源。
# 最短持仓时间直接阻断这种情况，让策略至少有足够时间等待信号发挥。
#
# 单位：秒。1min=60, 10min=600, 30min=1800, 60min=3600
MIN_HOLD_SEC: Dict[str, int] = {
    'Mispricing':    600,    # 10 分钟：单腿 IV 残差，最快回归，但也需要时间
    'Skewness':     1200,    # 20 分钟：偏度（ρ）回归比整体 IV 快，略快于 Level
    'Level':        1800,    # 30 分钟：整体 IV 水平（a 参数）回归需要较长时间
    'Kurtosis':     1800,    # 30 分钟：b 参数在 1min 数据中有动量性，需要等待
    'TermStructure': 3600,   # 60 分钟：期限结构变化最慢，日历价差需要最长等待
}
# 注：在 5min 模式下，以上时间对应的快照数量减少 5 倍，
#    可考虑等比例缩短（用快照数而不是秒数作为单位），此处暂用秒，逻辑不变。

# 跳空冷却：开盘大幅跳空后暂停开仓，等待报价稳定
JUMP_COOLDOWN_STRONG  = 20 * 60  # |gap| > 2% → 冷却 20 分钟
JUMP_COOLDOWN_WEAK    = 10 * 60  # |gap| > 1% → 冷却 10 分钟
JUMP_THRESHOLD_STRONG = 0.02
JUMP_THRESHOLD_WEAK   = 0.01

# 蝶式最短期限（避免 Theta 衰减太快的短期合约做蝶式）
MIN_T_BUTTERFLY = 15 / 365  # 至少还有 15 个自然日到期

# 预计算 KF 的 Q 对角向量
_KF_Q_DIAG = KF_Q_DIAG_BASE * (KF_Q_5MIN_SCALE if FREQ_MODE == '5min' else 1.0)


# ══════════════════════════════════════════════════════════════════════════
#  §2  Black-Scholes（Black-76）解析公式
#  注意：6.1.4 开仓时直接使用预计算字段（iv/delta/vega），
#       这里的 BS 公式仅用于：① SVI 理论 IV → 与实际 IV 比较（Mispricing 信号）
#                            ② 调试时的数值验证
# ══════════════════════════════════════════════════════════════════════════

def _d1d2(F: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
    """
    计算 Black-76 模型的 d1 和 d2。

    Black-76 适用于以期货为标的的期权（中证 1000 指数期权使用期货远期价格 F）：
    d1 = [ln(F/K) + 0.5σ²T] / (σ√T)
    d2 = d1 - σ√T

    参数：
      F     : 标的期货价格（不是股票现货价）
      K     : 行权价
      T     : 剩余年化期限（年）
      r     : 无风险利率（连续复利）
      sigma : 隐含波动率（年化，小数）
    """
    sq = sigma * np.sqrt(T)           # σ√T，多处用到，先算好
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / sq
    return d1, d1 - sq                # d2 = d1 - σ√T


def bs_price(F: float, K: float, T: float, r: float, sigma: float, cp: str) -> float:
    """
    Black-76 期权理论价格。
    cp = 'C' 为看涨期权，'P' 为看跌期权。
    disc = e^(-rT) 是折现因子。
    """
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1, d2 = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        # Call = e^(-rT) × [F × N(d1) - K × N(d2)]
        return disc * (F * ndtr(d1) - K * ndtr(d2))
    # Put = e^(-rT) × [K × N(-d2) - F × N(-d1)]
    return disc * (K * ndtr(-d2) - F * ndtr(-d1))


def bs_delta(F: float, K: float, T: float, r: float, sigma: float, cp: str) -> float:
    """
    Black-76 delta（期权价格对 F 的一阶偏导数）。
    Call delta = e^(-rT) × N(d1)，范围 (0, 1)
    Put delta  = e^(-rT) × [N(d1) - 1]，范围 (-1, 0)
    """
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return float('nan')   # [Fix from 6.1.3] 不用 0.5 替代，直接返回 NaN
    d1, _ = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        return float(disc * ndtr(d1))
    return float(disc * (ndtr(d1) - 1.0))


# ══════════════════════════════════════════════════════════════════════════
#  §3  SVI 模型：参数化 + L-BFGS-B 拟合
#
#  SVI 总方差曲线：w(k) = a + b × [ρ(k-m) + √((k-m)² + σ²)]
#  其中 k = ln(K/F)，w = IV² × T（总方差）
#
#  为什么在 w（总方差）空间拟合，而不在 IV 空间？
#  → IV 在到期日 T→0 时会数值爆炸；w 空间数值稳定
#  → 无套利约束（蝶式、日历）都是在 w 空间表达的
# ══════════════════════════════════════════════════════════════════════════

def svi_w(k: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    SVI 总方差曲线。
    输入：k 是 log(K/F) 数组，p = [a, b, rho, m, sig]
    输出：w(k) 数组（总方差）
    """
    a, b, rho, m, sig = p
    dk = k - m                              # k 相对于微笑中心 m 的偏移
    return a + b * (rho * dk + np.sqrt(dk ** 2 + sig ** 2))


def svi_iv_arr(k: np.ndarray, p: np.ndarray, T: float) -> np.ndarray:
    """
    由 SVI 参数计算理论 IV 数组。
    IV = sqrt(w / T)，其中 w >= 1e-10 防止负值开方。
    """
    w = np.maximum(svi_w(k, p), 1e-10)
    return np.sqrt(w / T)


def _svi_residual_grad(k: np.ndarray, p: np.ndarray,
                       w_obs: np.ndarray, weights: np.ndarray):
    """
    SVI 拟合的加权最小二乘目标函数 + 解析梯度。

    目标函数：L = Σ weights_i × (w_model(k_i) - w_obs_i)²
    梯度：∂L/∂p_j = 2 × Σ weights_i × r_i × ∂w/∂p_j

    解析梯度比数值梯度（中心差分）快 3-5 倍，是使用 L-BFGS-B 的关键。

    返回：(loss, grad) 元组
    """
    a, b, rho, m, sig = p
    dk  = k - m
    sq  = np.sqrt(dk ** 2 + sig ** 2)   # √((k-m)² + σ²)
    w_p = a + b * (rho * dk + sq)        # w_model
    r   = w_p - w_obs                    # 残差向量

    # 2 × weights × residual（链式法则的公因子）
    f = 2.0 * weights * r

    # ∂w/∂a = 1（a 是常数项）
    # ∂w/∂b = ρ(k-m) + √(...)
    # ∂w/∂ρ = b(k-m)
    # ∂w/∂m = b(-ρ - (k-m)/√(...))（注意 m 在两处出现）
    # ∂w/∂σ = b × σ/√(...)
    grad = np.array([
        np.dot(f, np.ones_like(k)),        # ∂L/∂a
        np.dot(f, rho * dk + sq),          # ∂L/∂b
        np.dot(f, b * dk),                 # ∂L/∂rho
        np.dot(f, b * (-rho - dk / sq)),   # ∂L/∂m
        np.dot(f, b * sig / sq),           # ∂L/∂sig
    ])
    loss = float(np.dot(weights, r ** 2))
    return loss, grad


def _butterfly_penalty_val(k_grid: np.ndarray, p: np.ndarray) -> float:
    """
    蝶式无套利惩罚项。

    Gatheral (2004) 给出的 SVI 无蝶式套利条件是：
      g(k) = (1 - k×w'/2w)² - w'²/4(1/w + 1/4) + w''/2 >= 0
    其中 w' = dw/dk，w'' = d²w/dk²

    当 g(k) < 0 时，存在蝶式套利机会，施加 Σ max(-g, 0)² 惩罚。
    这个惩罚会驱使优化器找到满足无套利条件的参数。
    """
    a, b, rho, m, sig = p
    dk  = k_grid - m
    sq  = np.sqrt(dk ** 2 + sig ** 2)
    w_  = np.maximum(a + b * (rho * dk + sq), 1e-10)
    wp  = b * (rho + dk / sq)            # dw/dk（一阶导数）
    wpp = b * sig ** 2 / (sq ** 3)       # d²w/dk²（二阶导数）
    g   = (1.0 - k_grid * wp / (2.0 * w_)) ** 2 \
          - (wp ** 2 / 4.0) * (1.0 / w_ + 0.25) \
          + wpp / 2.0
    return float(np.sum(np.maximum(-g, 0.0) ** 2))


def _calendar_penalty_val(k_grid: np.ndarray,
                           p_near: np.ndarray, p_far: np.ndarray) -> float:
    """
    日历无套利惩罚项。

    无日历套利要求：远期总方差 >= 近期总方差（同行权价处）
    即：w_far(k) >= w_near(k)，否则存在日历套利
    施加 Σ max(w_near - w_far, 0)² 惩罚。
    """
    w_n = svi_w(k_grid, p_near)
    w_f = svi_w(k_grid, p_far)
    return float(np.sum(np.maximum(w_n - w_f, 0.0) ** 2))


def _check_valid(p: np.ndarray) -> bool:
    """
    检查 SVI 参数是否在合理范围内。
    防止优化器跑到物理意义不合理的区域（如 b<0 意味着负总方差）。
    """
    a, b, rho, m, sig = p
    return (b > 1e-5             # b > 0：翅膀有正斜率
            and -0.999 < rho < 0.999  # -1 < ρ < 1：相关系数有界
            and sig > 1e-5        # σ > 0：ATM 曲率为正
            and 0.0 <= a < 5.0   # a 为 ATM 总方差，应在合理范围
            and b < 5.0          # b 不应过大
            and abs(m) < 2.0     # 微笑中心不偏离过远
            and sig < 2.0)       # 曲率不应过大


def fit_svi_lbfgsb(k: np.ndarray, iv_obs: np.ndarray, T: float,
                   weights: Optional[np.ndarray] = None,
                   x0_hot: Optional[np.ndarray] = None,
                   k_grid: Optional[np.ndarray] = None,
                   params_other: Optional[np.ndarray] = None,
                   other_is_near: bool = True) -> Optional[np.ndarray]:
    """
    用 L-BFGS-B 算法拟合 SVI 曲线（w 空间）。

    L-BFGS-B 是有界约束的拟牛顿法，比 Nelder-Mead 快 5-15 倍（因为使用梯度信息）。

    参数：
      k            : log(K/F) 数组
      iv_obs       : 对应的实际 IV 数组（已预计算，直接使用）
      T            : 剩余年化期限
      weights      : 各点权重（通常用 vega 加权，强调 ATM）
      x0_hot       : 热启动点（上一时刻 KF 平滑值），减少迭代次数
      k_grid       : 用于检查无套利约束的稠密网格
      params_other : 另一个到期日的 SVI 参数（用于日历约束）
      other_is_near: True = params_other 是近月（当前拟合远月）

    返回：最优 SVI 参数向量 [a, b, ρ, m, σ]，或 None（拟合失败）
    """
    if len(k) < SVI_MIN_POINTS or T <= 0:
        return None

    # 将 IV 转换为总方差 w = IV² × T（在 w 空间拟合数值更稳定）
    w_obs = (iv_obs ** 2 * T).astype(np.float64)
    if np.any(w_obs <= 0):
        return None

    # 权重归一化：确保各点权重之和为 1
    if weights is None:
        weights = np.ones(len(k), dtype=np.float64)
    else:
        weights = weights.astype(np.float64)
    weights /= weights.sum() + 1e-12

    # k 网格：用于计算惩罚项（比观测点更密集，确保全区间无套利）
    if k_grid is None:
        k_grid = np.linspace(k.min() - 0.05, k.max() + 0.05, 30)

    # 参数边界（L-BFGS-B 支持盒约束）
    bounds = [(0.0, 4.9),      # a：ATM 总方差
              (1e-5, 4.9),     # b：翅膀斜率
              (-0.999, 0.999), # ρ：偏度
              (-1.9, 1.9),     # m：微笑中心
              (1e-5, 1.9)]     # σ：ATM 曲率

    def obj_jac(p):
        """
        目标函数 = 主残差项 + 无套利惩罚项
        同时返回目标值和梯度（供 L-BFGS-B 使用）
        """
        if not _check_valid(p):
            return 1e10, np.zeros(5)  # 参数越界时返回大值，引导优化器回来

        # 主残差（解析梯度）
        loss_main, grad_main = _svi_residual_grad(k, p, w_obs, weights)

        # 蝶式和日历惩罚（仅在违约时非零，用数值梯度开销小）
        bp  = BUTTERFLY_LAMBDA * _butterfly_penalty_val(k_grid, p)
        cp  = 0.0
        if params_other is not None:
            if other_is_near:  # 当前拟合远月，params_other 是近月
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, params_other, p)
            else:              # 当前拟合近月，params_other 是远月
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, p, params_other)
        pen = bp + cp

        # 惩罚项的数值梯度（只在惩罚非零时才计算，节省时间）
        if pen > 1e-12:
            eps = 1e-6
            grad_pen = np.zeros(5)
            for j in range(5):
                p_f = p.copy(); p_f[j] += eps
                p_b = p.copy(); p_b[j] -= eps
                bp_f = BUTTERFLY_LAMBDA * _butterfly_penalty_val(k_grid, p_f)
                bp_b = BUTTERFLY_LAMBDA * _butterfly_penalty_val(k_grid, p_b)
                cp_f = cp_b = 0.0
                if params_other is not None:
                    if other_is_near:
                        cp_f = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, params_other, p_f)
                        cp_b = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, params_other, p_b)
                    else:
                        cp_f = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, p_f, params_other)
                        cp_b = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, p_b, params_other)
                grad_pen[j] = (bp_f + cp_f - bp_b - cp_b) / (2 * eps)
            grad_main += grad_pen
        return loss_main + pen, grad_main

    # 多起始点策略：热启动点 + 标准起始点
    # 热启动点来自上一时刻 KF 平滑值，通常很接近最优，减少迭代次数
    starts = []
    if x0_hot is not None and _check_valid(x0_hot):
        starts.append(x0_hot.copy())
    starts.append(np.array([0.03, 0.2, -0.2, 0.0, 0.1]))  # 典型市场参数

    best_p, best_loss = None, np.inf
    for x0 in starts:
        try:
            res = minimize(obj_jac, x0, method='L-BFGS-B', jac=True,
                           bounds=bounds,
                           options={'maxiter': 300, 'ftol': 1e-12, 'gtol': 1e-8})
            if res.fun < best_loss and _check_valid(res.x):
                best_loss = res.fun
                best_p    = res.x.copy()
        except Exception:
            continue
    return best_p


# ══════════════════════════════════════════════════════════════════════════
#  §4  卡尔曼滤波器（KalmanFilterSSVI）
#
#  【为什么要用卡尔曼滤波？】
#  SVI 拟合的结果（z_obs）是噪声观测，本身有误差（bid-ask 导致）。
#  KF 将 z_obs 视为对真实参数状态（x_t）的含噪测量，通过最优权重融合
#  历史信息和新观测，得到更平滑的参数估计。
#
#  【状态空间模型】
#  状态方程（参数随机游走）：x_t = x_{t-1} + w_t，  w_t ~ N(0, Q)
#  观测方程（SVI 拟合为噪声测量）：z_t = x_t + v_t，  v_t ~ N(0, R)
#
#  【KF 两步更新】
#  预测步：x_{t|t-1} = x_{t-1|t-1}，P_{t|t-1} = P_{t-1} + Q
#  更新步：
#    创新 y = z_t - x_{t|t-1}（观测与预测的差距）
#    卡尔曼增益 K = P_{t|t-1} / (P_{t|t-1} + R)
#    x_{t|t} = x_{t|t-1} + K × y（用创新修正预测）
#    P_{t|t} = (I - K) × P_{t|t-1}（更新不确定性）
# ══════════════════════════════════════════════════════════════════════════

class KalmanFilterSSVI:
    """
    针对 SVI 5 参数的卡尔曼滤波器。

    状态向量 x = [a, b, ρ, m, σ]，维度 n=5。
    Q、R 均为对角矩阵（假设各参数独立），计算效率高。
    """

    def __init__(self, Q_diag: np.ndarray = _KF_Q_DIAG,
                 R_diag: np.ndarray = KF_R_BASE_DIAG,
                 param_win: int = PARAM_WIN):
        n = 5
        self.n = n

        # 初始状态：接近典型 MO 市场的 ATM 附近 SVI 参数
        self.x = np.array([0.04, 0.20, -0.20, 0.0, 0.10])

        # 初始协方差：较大（不确定性高），随观测积累逐渐收缩
        self.P = np.diag(R_diag * 100.0)

        self._Q_base = np.diag(Q_diag.copy())
        self.Q       = self._Q_base.copy()
        self.R_base  = np.diag(R_diag)

        # 状态转移矩阵 F = I（随机游走：下一时刻 = 当前时刻 + 噪声）
        self.F = np.eye(n)
        # 观测矩阵 H = I（直接观测参数，不需要变换）
        self.H = np.eye(n)

        self.initialized = False  # 是否已经有至少一次有效更新

        # 自适应 Q：追踪最近几次创新范数（innovation norm）
        self._innov_history: deque = deque(maxlen=ADAPTIVE_Q_CONSEC + 2)
        self._innov_std     = np.ones(n) * 0.01  # EWMA 估计的创新标准差
        self._q_boosted     = False               # 是否处于 Q 放大状态

        # 参数残差历史（用于 Z-score 信号生成）
        # _residuals[param_name] 存储最近 param_win 次的创新（innovation）
        self._param_names = ['a', 'b', 'rho', 'm', 'sig']
        self._residuals: Dict[str, deque] = {
            nm: deque(maxlen=param_win) for nm in self._param_names}

    def update(self, z_obs: np.ndarray,
               spread_noisy: bool = False) -> np.ndarray:
        """
        KF 预测 + 更新一步（合并为一个函数，减少中间变量）。

        spread_noisy=True 时：报价异常（crossed market），放大 R，
        降低本次观测对状态的影响（信任历史更多）。

        返回：更新后的状态向量（平滑后的 SVI 参数）
        """
        # ── 预测步 ─────────────────────────────────
        x_p = self.F @ self.x          # x_{t|t-1} = F × x_{t-1}（随机游走 F=I 所以不变）
        P_p = self.F @ self.P @ self.F.T + self.Q  # P_{t|t-1} = P + Q

        # ── 更新步 ─────────────────────────────────
        R = self.R_base * (KF_R_NOISY if spread_noisy else 1.0)
        S = self.H @ P_p @ self.H.T + R     # 创新协方差 S = H P H' + R
        K = P_p @ self.H.T @ np.linalg.inv(S)  # 卡尔曼增益 K = P H' S^{-1}

        innov  = z_obs - self.H @ x_p       # 创新（innovation）：观测 - 预测
        self.x = x_p + K @ innov            # 后验均值（最优估计）
        self.P = (np.eye(self.n) - K @ self.H) @ P_p  # 后验协方差

        # ── 更新残差历史（供 Z-score 计算） ─────────
        for i, nm in enumerate(self._param_names):
            self._residuals[nm].append(float(innov[i]))

        # ── 自适应 Q：检测连续大创新 ─────────────────
        innov_norm = float(np.linalg.norm(innov))
        self._innov_history.append(innov_norm)
        if len(self._innov_history) >= ADAPTIVE_Q_CONSEC:
            recent = list(self._innov_history)[-ADAPTIVE_Q_CONSEC:]
            threshold = 3.0 * (self._innov_std.mean() + 1e-8)
            if all(v > threshold for v in recent):
                if not self._q_boosted:
                    self.Q = self._Q_base * KF_Q_JUMP_SCALE  # 放大 Q
                    self._q_boosted = True
            else:
                if self._q_boosted:
                    self.Q = self._Q_base.copy()  # 恢复正常 Q
                    self._q_boosted = False

        # EWMA 更新创新标准差（半衰期约 20 次）
        self._innov_std = 0.95 * self._innov_std + 0.05 * np.abs(innov)
        self.initialized = True
        return self.x.copy()

    def get_param_zscore(self, param_name: str) -> float:
        """
        计算某 SVI 参数的 Z-score。

        Z-score = 最新创新 / 历史创新标准差
        Z-score 绝对值大 → 参数偏离历史中枢较多 → 产生均值回归信号

        【重要诊断提示】
        如果 Z-score 的时序自相关 > 0（动量），说明参数有趋势性，
        均值回归信号会系统性失效（应先运行研究模式做自相关分析）。
        """
        hist = list(self._residuals[param_name])
        if len(hist) < 5:
            return 0.0       # 历史点不足，不产生信号
        arr = np.array(hist, dtype=np.float64)
        std = arr.std()
        return float(arr[-1] / std) if std > 1e-10 else 0.0

    def get_smoothed_params(self) -> np.ndarray:
        """返回当前 KF 后验均值（平滑后的 SVI 参数）。"""
        return self.x.copy()

    def to_dict(self) -> dict:
        """序列化 KF 状态（用于跨日持久化）。"""
        return {
            'x': self.x.copy(), 'P': self.P.copy(),
            'Q': self.Q.copy(), '_Q_base': self._Q_base.copy(),
            '_innov_std': self._innov_std.copy(),
            '_q_boosted': self._q_boosted,
            'initialized': self.initialized,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'KalmanFilterSSVI':
        """从序列化字典恢复 KF 状态。"""
        obj = cls()
        obj.x = d['x'].copy(); obj.P = d['P'].copy()
        obj.Q = d['Q'].copy(); obj._Q_base = d['_Q_base'].copy()
        obj._innov_std = d['_innov_std'].copy()
        obj._q_boosted = d['_q_boosted']
        obj.initialized = d['initialized']
        return obj


# ══════════════════════════════════════════════════════════════════════════
#  §5  自适应采样器（AdaptiveSampler）
#
#  决定什么时候触发新的 SVI 拟合 + KF 更新。
#  【两个触发条件】（满足任意一个）：
#  (a) 距上次触发超过 T_MAX_SEC（时间到期）
#  (b) 标的价格 F 变动超过 DELTA_F_TRIGGER（价格跳动足够大）
#
#  【为什么需要自适应采样？】
#  在平稳行情中，每 30 秒更新一次曲面是浪费算力（IV 几乎不变）。
#  在大行情中，需要更频繁更新。自适应采样在两者间取得平衡。
# ══════════════════════════════════════════════════════════════════════════

class AdaptiveSampler:

    def __init__(self):
        self._last_trigger_t: Optional[pd.Timestamp] = None
        self._last_F: float = 0.0

    def check(self, t: pd.Timestamp, F: float,
              bid1_arr: np.ndarray, ask1_arr: np.ndarray) -> Tuple[bool, bool]:
        """
        检查本次快照是否应触发曲面计算。

        返回：(triggered, spread_noisy)
          triggered    = True：应重新计算 SVI 并更新 KF
          spread_noisy = True：存在报价交叉（bid > ask），报价异常
        """
        # 检测 crossed market（买一 > 卖一），通常是报价错误或流动性极差
        crossed = bool(np.any(bid1_arr > ask1_arr))
        if crossed:
            # 报价异常时：重置计时器（避免后续触发），但标记为噪声
            self._last_trigger_t = t
            self._last_F = F
            return False, True  # 不触发拟合，但标记 noisy

        # 首次触发
        if self._last_trigger_t is None:
            self._last_trigger_t = t
            self._last_F = F
            return True, False

        dt   = (t - self._last_trigger_t).total_seconds()
        dF_F = abs(F - self._last_F) / (self._last_F + 1e-6)

        if dt >= T_MAX_SEC or dF_F > DELTA_F_TRIGGER:
            self._last_trigger_t = t
            self._last_F = F
            return True, False

        return False, False


# ══════════════════════════════════════════════════════════════════════════
#  §6  VIX 分位数追踪器（自适应 Z 阈值）
#
#  【为什么需要自适应 Z 阈值？】
#  固定 Z=2.0 在低波动期可能不够敏感，在高波动期可能过于敏感（假信号多）。
#  解决方案：追踪 ATM IV 的历史分位数，在高 IV 环境下提高 Z 阈值。
#
#  公式：Z_threshold = Z_BASE × (1 + 0.5 × VIX_分位数)
#  例：当前 ATM IV = 历史第 90 百分位 → Z_threshold = 2.0 × 1.45 = 2.9
#     当前 ATM IV = 历史第 10 百分位 → Z_threshold = 2.0 × 1.05 = 2.1
# ══════════════════════════════════════════════════════════════════════════

class VIXPercentileTracker:

    def __init__(self, window: int = VIX_RANK_WIN):
        # 滚动窗口：最多保留最近 VIX_RANK_WIN 个交易日的 ATM IV
        self._daily_atm: deque = deque(maxlen=window)

    def update_daily(self, atm_iv: float):
        """每个交易日收盘时调用一次，记录当日 ATM IV。"""
        self._daily_atm.append(atm_iv)

    def adaptive_z(self, current_iv: float) -> float:
        """
        计算当前时刻的自适应 Z 阈值。
        历史数据不足 5 个时返回基准 Z_BASE。
        """
        if len(self._daily_atm) < 5:
            return Z_BASE
        arr  = np.array(self._daily_atm)
        # 分位数排名：当前 IV 在历史中处于什么位置（0~1）
        rank = float(np.mean(arr <= current_iv))
        return Z_BASE * (1.0 + 0.5 * rank)


# ══════════════════════════════════════════════════════════════════════════
#  §7  合约 Z-score 追踪器（ContractZScoreTracker）
#
#  对每个合约维护 IV 残差历史：residual = IV_实际 - IV_理论
#  当残差相对历史标准差偏大时，说明该合约 IV 偏离理论曲面较多。
#
#  【注意】residual 的均值回归速度决定了 Mispricing 信号的有效性。
#  如果 residual 自相关 > 0（动量），则信号方向是错的。
# ══════════════════════════════════════════════════════════════════════════

class ContractZScoreTracker:

    def __init__(self, window: int = MISP_Z_WIN):
        self._w = window
        self._h: Dict[str, deque] = {}  # 每个合约的残差历史

    def update(self, code: str, residual: float) -> float:
        """
        更新合约的残差历史并返回当前 Z-score。
        历史少于 8 个点时返回 0（避免小样本误判）。
        """
        if code not in self._h:
            self._h[code] = deque(maxlen=self._w)
        q = self._h[code]
        q.append(residual)
        if len(q) < 8:
            return 0.0
        arr = np.array(q)
        std = arr.std()
        return float(arr[-1] / std) if std > 1e-8 else 0.0

    def get_zscore(self, code: str) -> float:
        """获取最新 Z-score（不更新历史，用于平仓判断）。"""
        q = self._h.get(code)
        if not q or len(q) < 8:
            return 0.0
        arr = np.array(q)
        std = arr.std()
        return float(arr[-1] / std) if std > 1e-8 else 0.0

    def get_all_history(self) -> Dict[str, list]:
        """返回所有合约的完整残差历史（研究模式自相关分析用）。"""
        return {code: list(q) for code, q in self._h.items()}


# ══════════════════════════════════════════════════════════════════════════
#  §8  数据筛选辅助函数
# ══════════════════════════════════════════════════════════════════════════

def _get_valid_trade(ms: pd.DataFrame, slot: int, cp: str) -> pd.DataFrame:
    """
    从快照中获取可用于交易的合约行。

    过滤条件：
    1. exp_slot == slot（当月或次月合约）
    2. call_put == cp（C 或 P）
    3. iv 不为 NaN 且 > 0（预计算字段有效）
    4. delta 不为 NaN（[Fix-B from 6.1.3] NaN delta 直接跳过，不用 0.5 替代）
    5. bid1/ask1 有效（保证可以成交）
    6. K/F ∈ [0.95, 1.05]（[Fix-C from 6.1.3] 只交易流动性好的近平值合约）
    """
    return ms[
        (ms['exp_slot'] == slot)
        & (ms['call_put'] == cp)
        & ms['iv'].notna() & (ms['iv'] > 0)
        & ms['delta'].notna()
        & ms['bid1'].notna() & (ms['bid1'] > 0)
        & ms['ask1'].notna() & (ms['ask1'] > 0)
        & ms['log_k'].notna()
        & (ms['moneyness'] >= TRADE_MONEYNESS_LO)
        & (ms['moneyness'] <= TRADE_MONEYNESS_HI)
    ].copy()


def _nearest_k_trade(ms: pd.DataFrame, slot: int, cp: str,
                     target_k: float) -> Optional[pd.Series]:
    """
    在有效合约中找到 log_k 最接近目标值的合约。
    target_k = 0.0  → ATM（平值）
    target_k = 0.05 → 约 5% OTM call
    target_k = -0.05 → 约 5% OTM put
    """
    cands = _get_valid_trade(ms, slot, cp)
    if cands.empty:
        return None
    cands = cands.copy()
    cands['_d'] = (cands['log_k'] - target_k).abs()
    return cands.sort_values('_d').iloc[0]


# ══════════════════════════════════════════════════════════════════════════
#  §9  五大交易策略模块
#  每个策略实现 generate() 方法，返回信号 dict 或 None。
#  信号 dict 包含：legs（各腿详情）、signal_type、direction、z_score 等。
# ══════════════════════════════════════════════════════════════════════════

class LevelTrader:
    """
    水平面套利：a 参数异常 → ATM 跨式（Straddle）

    【信号逻辑】
    a 控制整个曲面的整体 IV 水平。
    a 偏高（Z > 0）：当前整体 IV 高于历史中枢 → 卖出跨式（做空 Vega）
    a 偏低（Z < 0）：当前整体 IV 低于历史中枢 → 买入跨式（做多 Vega）

    【结构特性】
    同时买/卖同到期的 ATM call + ATM put
    call delta ≈ +0.5，put delta ≈ -0.5，净 delta ≈ 0（天然对冲）
    主要暴露 Vega（IV 敏感度）和 Theta（时间价值衰减）
    """

    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_a = kf.get_param_zscore('a')
        if abs(z_a) < adaptive_z:
            return None  # Z-score 未超过阈值，不产生信号

        direction = 'sell' if z_a > 0 else 'buy'  # a 高→卖，a 低→买

        # 找最接近 ATM 的 call 和 put
        c = _nearest_k_trade(ms, slot, 'C', 0.0)
        p = _nearest_k_trade(ms, slot, 'P', 0.0)
        if c is None or p is None:
            return None

        # 买入用 ask1（市场卖价），卖出用 bid1（市场买价）
        # 这是保守假设：总是以对自己不利的价格成交
        px_c = float(c['bid1'] if direction == 'sell' else c['ask1'])
        px_p = float(p['bid1'] if direction == 'sell' else p['ask1'])

        return {
            'signal_type': 'Level',
            'direction':   direction,
            'z_score':     z_a,
            'slot':        slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_c, 'delta': float(c['delta']),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_p, 'delta': float(p['delta']),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,   # 开仓 2 腿，计算手续费用
            'is_structural': True,  # 结构性组合（用于止损阈值选择）
        }


class SkewnessTrader:
    """
    偏度套利：ρ 参数异常 → 风险逆转（Risk Reversal）

    【信号逻辑】
    ρ 控制微笑曲线的倾斜方向（负值 = put 比 call 贵，A 股典型）。
    ρ 偏高（Z > 0）：put 相对 call 过贵 → 买 OTM call，卖 OTM put（做平偏度）
    ρ 偏低（Z < 0）：call 相对 put 过贵 → 卖 OTM call，买 OTM put

    【结构特性】
    一买一卖，净 delta 部分抵消（但不为零，有残余方向性风险）
    """

    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_rho = kf.get_param_zscore('rho')
        if abs(z_rho) < adaptive_z:
            return None

        # ρ > 0（put 贵）→ 买 call 卖 put；ρ < 0（call 贵）→ 反之
        c_side = 'buy'  if z_rho > 0 else 'sell'
        p_side = 'sell' if z_rho > 0 else 'buy'

        # OTM_TARGET_K = 0.05，对应约 5% OTM
        c = _nearest_k_trade(ms, slot, 'C',  OTM_TARGET_K)   # OTM call
        p = _nearest_k_trade(ms, slot, 'P', -OTM_TARGET_K)   # OTM put

        if c is None or p is None:
            return None
        px_c = float(c['ask1'] if c_side == 'buy' else c['bid1'])
        px_p = float(p['ask1'] if p_side == 'buy' else p['bid1'])

        return {
            'signal_type':   'Skewness',
            'direction':     f'c_{c_side}_p_{p_side}',
            'z_score':       z_rho,
            'slot':          slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': c_side, 'qty': 1, 'px': px_c, 'delta': float(c['delta']),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': p_side, 'qty': 1, 'px': px_p, 'delta': float(p['delta']),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
            'is_structural': True,
        }


class KurtosisTrader:
    """
    峰度套利：b 参数异常 → 蝶式价差（Butterfly Spread）

    【信号逻辑】
    b 控制曲线的整体斜率/曲率（越大 = OTM 期权越贵）。
    b 偏高（Z > 0）：翅膀（OTM 期权）相对 ATM 过贵 → 买 ATM×2，卖两翼
    b 偏低（Z < 0）：翅膀相对 ATM 便宜 → 卖 ATM×2，买两翼

    【结构特性】
    ATM×2 - 左翼×1 - 右翼×1，净 delta ≈ 0（最接近 delta 中性的结构）
    主要暴露 Vega 凸性（gamma 和 vanna 相关）

    [Fix-D] 检查三腿行权价两两不同，防止退化为单腿
    """

    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1,
                 cp: str = 'C', T_year: float = 1.0) -> Optional[dict]:

        # 5min 模式下，T<15天的合约 Theta 衰减太快，蝶式的 Vega 收益不够覆盖 Theta 损失
        if FREQ_MODE == '5min' and T_year < MIN_T_BUTTERFLY:
            return None

        z_b = kf.get_param_zscore('b')
        if abs(z_b) < adaptive_z:
            return None

        atm_side  = 'buy'  if z_b > 0 else 'sell'
        wing_side = 'sell' if z_b > 0 else 'buy'

        atm = _nearest_k_trade(ms, slot, cp,  0.0)           # ATM
        wlo = _nearest_k_trade(ms, slot, cp, -OTM_TARGET_K)  # 左翼（低行权价）
        whi = _nearest_k_trade(ms, slot, cp,  OTM_TARGET_K)  # 右翼（高行权价）

        if atm is None or wlo is None or whi is None:
            return None

        # [Fix-D] 检查三腿行权价两两不同
        strikes = {float(atm['strike_price']),
                   float(wlo['strike_price']),
                   float(whi['strike_price'])}
        if len(strikes) < 3:
            # 行权价间距不足，无法构成真正的蝶式
            return None

        px_atm = float(atm['ask1'] if atm_side  == 'buy' else atm['bid1'])
        px_wlo = float(wlo['ask1'] if wing_side == 'buy' else wlo['bid1'])
        px_whi = float(whi['ask1'] if wing_side == 'buy' else whi['bid1'])

        return {
            'signal_type': 'Kurtosis',
            'direction':   f'atm_{atm_side}_w_{wing_side}',
            'z_score':     z_b,
            'slot':        slot,
            'legs': [
                # ATM 腿：qty=2（蝶式中间腿需要 2 倍数量平衡两翼的 delta）
                {'cp': cp, 'strike': atm['strike_price'], 'delivery': atm['delivery_date'],
                 'side': atm_side, 'qty': 2, 'px': px_atm, 'delta': float(atm['delta']),
                 'code': str(atm.get('securityCode', ''))},
                # 左翼
                {'cp': cp, 'strike': wlo['strike_price'], 'delivery': wlo['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_wlo, 'delta': float(wlo['delta']),
                 'code': str(wlo.get('securityCode', ''))},
                # 右翼
                {'cp': cp, 'strike': whi['strike_price'], 'delivery': whi['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_whi, 'delta': float(whi['delta']),
                 'code': str(whi.get('securityCode', ''))},
            ],
            'n_comm_legs': 4,   # ATM×2 手续费算 2 腿，两翼各 1 腿，共 4 腿
            'is_structural': True,
        }


class TermStructureTrader:
    """
    期限结构套利：近月/远月 ATM theta 斜率异常 → 日历价差（Calendar Spread）

    【信号逻辑】
    用 SVI ATM 总方差（theta ≈ a + b×σ×√(1-ρ²)）衡量 ATM IV 水平。
    斜率 = (theta_远月 - theta_近月) / (T_远月 - T_近月)

    [Fix-C] 斜率偏高（z_ts > 0）：远月 IV 相对近月偏贵
      → 卖远月（贵）买近月（便宜）：near_side='buy', far_side='sell'
      原代码方向反了（卖近买远），导致系统性亏损。

    [Fix-F] Z-score 计算：均值和 std 用历史数据（arr[:-1]），当前点只用于偏差计算
      原代码：std = arr.std()（包含当前点，统计上不一致）

    【结构特性】
    同行权价不同到期的 ATM call，净 delta ≈ 0（近月和远月 delta 相消）
    """

    def __init__(self, window: int = TS_SLOPE_WIN):
        self._slopes: deque = deque(maxlen=window)

    def _theta(self, p: np.ndarray) -> float:
        """
        SVI ATM 总方差代理指标。
        在 k=m 处（ATM 附近），SVI 总方差约等于：
        w(m) = a + b × σ × √(1-ρ²)
        这就是 theta 的近似。
        """
        a, b, rho, m, sig = p
        return float(a + b * sig * np.sqrt(max(1.0 - rho ** 2, 1e-8)))

    def update_and_signal(self, ms: pd.DataFrame,
                          kf1: KalmanFilterSSVI, kf2: KalmanFilterSSVI,
                          T1: float, T2: float,
                          adaptive_z: float) -> Optional[dict]:
        if not kf1.initialized or not kf2.initialized:
            return None
        if T1 <= 0 or T2 <= T1:
            return None

        # 计算期限结构斜率
        slope = (self._theta(kf2.get_smoothed_params()) -
                 self._theta(kf1.get_smoothed_params())) / (T2 - T1)
        self._slopes.append(slope)

        if len(self._slopes) < 5:
            return None

        arr  = np.array(self._slopes)
        hist = arr[:-1]   # [Fix-F] 历史部分（不含当前点）
        hist_std = hist.std()
        if hist_std < 1e-10:
            return None

        # [Fix-F] Z-score = (当前斜率 - 历史均值) / 历史std
        z_ts = float((arr[-1] - hist.mean()) / hist_std)
        if abs(z_ts) < adaptive_z:
            return None

        # [Fix-C] 方向修正：z_ts > 0 → 远月偏贵 → 买近月卖远月
        near_side = 'buy'  if z_ts > 0 else 'sell'  # 近月：买便宜的
        far_side  = 'sell' if z_ts > 0 else 'buy'   # 远月：卖贵的

        # 找近月 ATM call
        c1 = _nearest_k_trade(ms, 1, 'C', 0.0)
        if c1 is None:
            return None

        K = c1['strike_price']  # 用近月 ATM 行权价，再找远月同行权价的 call

        # 在远月中找同行权价且满足交易条件的 call
        far = ms[
            (ms['exp_slot'] == 2) & (ms['call_put'] == 'C')
            & (ms['strike_price'] == K)
            & ms['iv'].notna() & ms['delta'].notna()
            & ms['bid1'].notna() & (ms['bid1'] > 0)
            & ms['ask1'].notna() & (ms['ask1'] > 0)
            & (ms['moneyness'] >= TRADE_MONEYNESS_LO)
            & (ms['moneyness'] <= TRADE_MONEYNESS_HI)
        ]
        if far.empty:
            return None

        c2  = far.iloc[0]
        px1 = float(c1['bid1'] if near_side == 'sell' else c1['ask1'])
        px2 = float(c2['bid1'] if far_side  == 'sell' else c2['ask1'])

        return {
            'signal_type': 'TermStructure',
            'direction':   f'near_{near_side}_far_{far_side}',
            'z_score':     z_ts,
            'legs': [
                {'cp': 'C', 'strike': K, 'delivery': c1['delivery_date'],
                 'side': near_side, 'qty': 1, 'px': px1, 'slot': 1,
                 'delta': float(c1['delta']),
                 'code': str(c1.get('securityCode', ''))},
                {'cp': 'C', 'strike': K, 'delivery': c2['delivery_date'],
                 'side': far_side, 'qty': 1, 'px': px2, 'slot': 2,
                 'delta': float(c2['delta']),
                 'code': str(c2.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
            'is_structural': True,
        }

    def current_zscore(self) -> float:
        """[Fix-F] 当前期限结构 Z-score（不更新历史）。"""
        if len(self._slopes) < 5:
            return 0.0
        arr  = np.array(self._slopes)
        hist = arr[:-1]
        std  = hist.std()
        if std < 1e-10:
            return 0.0
        return float((arr[-1] - hist.mean()) / std)


class MispricingTrader:
    """
    单点 Mispricing 套利：单合约 IV 偏离 SVI 理论曲面 → 单腿买卖

    【信号逻辑】
    对每个合约计算：residual = IV_实际 - IV_理论（来自 SVI 曲面）
    若 |Z-score| > 阈值 且 |residual| 能覆盖 bid-ask → 开仓

    【重要警告】
    单腿 Mispricing 的 delta ≈ ±0.3~0.5，有明显方向性敞口。
    如果大量同向信号堆积，会成为方向押注而非 vol 套利。
    [Fix-E] 通过净 delta 上限（NET_DELTA_CAP）控制总敞口。

    【诊断提示】
    从实盘回测发现：Mispricing Z-score 在 1min 频率下有动量性（不回归）。
    应先检验 Z-score 的时序自相关，再决定是否使用此信号。
    """

    def __init__(self, contract_tracker: ContractZScoreTracker):
        self._ct = contract_tracker
        self._open_count: Dict[str, int] = {}  # 各合约当前开仓数

    def notify_open(self, code: str):
        """开仓时调用，该合约持仓计数 +1。"""
        self._open_count[code] = self._open_count.get(code, 0) + 1

    def notify_close(self, code: str):
        """平仓时调用，该合约持仓计数 -1（不低于 0）。"""
        self._open_count[code] = max(0, self._open_count.get(code, 0) - 1)

    def scan(self, ms: pd.DataFrame,
             kf_by_slot: Dict[int, KalmanFilterSSVI],
             T_by_slot: Dict[int, float],
             adaptive_z: float, slot: int = 1,
             current_net_delta: float = 0.0) -> List[dict]:
        """
        扫描当前快照中的 Mispricing 机会。
        按 |Z-score| 降序返回最多 3 个信号。

        参数 current_net_delta：全组合当前净 delta（[Fix-E] 用于控制方向性敞口）
        """
        kf = kf_by_slot.get(slot)
        T  = T_by_slot.get(slot, 0.0)
        if kf is None or not kf.initialized or T <= 0:
            return []

        params  = kf.get_smoothed_params()
        signals = []

        # 合并该到期月的所有有效 call 和 put
        cands = pd.concat(
            [_get_valid_trade(ms, slot, 'C'),
             _get_valid_trade(ms, slot, 'P')],
            ignore_index=True)
        if cands.empty:
            return []

        for _, row in cands.iterrows():
            k      = float(row['log_k'])
            iv_act = float(row['iv'])              # 实际 IV（预计算）
            iv_th  = float(svi_iv_arr(np.array([k]), params, T)[0])  # 理论 IV
            if np.isnan(iv_th) or iv_th <= 0:
                continue

            residual = iv_act - iv_th
            code     = str(row.get('securityCode',
                                    f"{row['call_put']}{int(row['strike_price'])}"))

            # 更新该合约的残差历史并获取 Z-score
            z = self._ct.update(code, residual)
            if abs(z) < adaptive_z:
                continue

            # 残差需能覆盖 bid-ask 价差（在 IV 空间）
            # 否则即使信号正确，也会被价差吃掉
            mid = (float(row['bid1']) + float(row['ask1'])) / 2.0
            if mid <= 0:
                continue
            vega_v = float(row.get('vega') or 0.0) if pd.notna(row.get('vega')) else 0.0
            if vega_v > 0:
                # 用 vega 将价格差转化为 IV 差（更精确）
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / (vega_v * CONTRACT_MULT)
            else:
                # 退化估算
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / mid * iv_act
            if abs(residual) < spread_iv:
                continue   # 残差不够覆盖价差，不开仓

            # 单合约持仓上限检查
            if self._open_count.get(code, 0) >= N_MAX_PER_CONTRACT:
                continue

            direction = 'sell' if residual > 0 else 'buy'
            leg_delta = float(row['delta'])

            # [Fix-E] 净 delta 暴露上限检查
            sign = 1 if direction == 'buy' else -1
            new_net_delta = current_net_delta + sign * leg_delta
            if abs(new_net_delta) > NET_DELTA_CAP:
                # 开这笔仓会导致全组合净 delta 过大，跳过
                continue

            px = float(row['bid1'] if direction == 'sell' else row['ask1'])
            signals.append({
                'signal_type': 'Mispricing',
                'direction':   direction,
                'z_score':     z,
                'residual_iv': residual,
                'slot':        slot,
                'legs': [
                    {'cp': row['call_put'], 'strike': row['strike_price'],
                     'delivery': row['delivery_date'],
                     'side': direction, 'qty': 1, 'px': px,
                     'delta': leg_delta, 'code': code},
                ],
                'n_comm_legs': 1,
                'is_structural': False,   # 单腿，使用更宽松的止损
            })

        signals.sort(key=lambda s: abs(s['z_score']), reverse=True)
        return signals[:3]


# ══════════════════════════════════════════════════════════════════════════
#  §10  研究模式：Z-score 自相关分析
#
#  【目的】
#  诊断 KF 参数残差 Z-score 是否具有均值回归性（负自相关）。
#  如果 lag-1 自相关 > 0（动量），说明信号方向会系统性失效。
#  必须找到自相关转为负值的时间尺度（那才是策略真正应该用的频率）。
#
#  【实际发现】
#  从 6.1.4 的回测数据：
#  - b（蝶式信号）和 ρ（偏度信号）的 Z-score 在 1min 频率下自相关 > 0
#  - 这意味着用 1min 信号做反转策略会系统性亏损
# ══════════════════════════════════════════════════════════════════════════

def compute_zscore_autocorr(ic_records: list) -> pd.DataFrame:
    """
    计算 KF 参数 Z-score 的时序自相关（lag 1 到 30）。

    输入：ic_records 列表，每条包含 snap_time、param、z_score
    输出：自相关矩阵 DataFrame，行=lag（分钟），列=参数名
    """
    if not ic_records:
        return pd.DataFrame()

    ic_df = pd.DataFrame(ic_records)
    ic_df['snap_time'] = pd.to_datetime(ic_df['snap_time'])

    results = {}
    for param_name in ['a', 'b', 'rho']:
        # 取该参数的 Z-score 时序
        sub = ic_df[ic_df['param'] == param_name].set_index('snap_time')['z_score']
        sub = sub.sort_index()

        acorrs = {}
        for lag in range(1, 31):  # lag 1 到 30（单位：触发间隔，约 1 分钟）
            if len(sub) > lag + 1:
                # 计算 lag 阶自相关
                acorrs[lag] = float(sub.autocorr(lag=lag))
            else:
                acorrs[lag] = float('nan')
        results[param_name] = acorrs

    return pd.DataFrame(results)  # 行=lag，列=参数名


# ══════════════════════════════════════════════════════════════════════════
#  §11  回测引擎辅助函数
# ══════════════════════════════════════════════════════════════════════════

def _out(name: str) -> Path:
    """生成带时间戳的输出文件路径。"""
    return OUT_DIR / f'{RUN_TS}_{name}'


def _cap_needed(legs: list) -> float:
    """
    估算开仓所需保证金（元）。
    = Σ(各腿价格 × 数量) × 合约乘数 × 保证金比例 + 手续费
    注意：买方期权的保证金 = 权利金全额，卖方期权按名义价值比例。
    """
    total_px = sum(leg['px'] * leg.get('qty', 1) for leg in legs)
    return (total_px * CONTRACT_MULT * MARGIN_RATIO
            + COMMISSION_PER_LEG * sum(leg.get('qty', 1) for leg in legs))


def _notional(legs: list) -> float:
    """
    仓位名义价值（元）= Σ(各腿价格 × 数量) × 合约乘数。
    用于计算止损阈值（相对名义价值的百分比）。
    """
    return sum(leg['px'] * leg.get('qty', 1) for leg in legs) * CONTRACT_MULT


def _spread_mtm_pnl(pos: dict, ms_full: pd.DataFrame) -> float:
    """
    计算整个 spread 仓位的浮动盈亏（mark-to-market，MTM）。

    [Fix-A] 使用 ms_full（未经 moneyness 过滤的全量快照）查找当前价格。
    原代码使用过滤后的 ms → 合约移出 [0.95,1.05] 区间后找不到 → 记录开仓价 → 亏损隐形。

    使用 mid price = (bid1 + ask1) / 2 估算，避免 bid-ask 对 MTM 的偏差。
    实际平仓时会有价差摩擦，但 MTM 估算用 mid 是标准做法。
    """
    total_pnl = 0.0
    for leg in pos['legs']:
        # 在全量快照中按 call_put / strike / delivery 查找当前报价
        rows = ms_full[
            (ms_full['call_put'] == leg['cp'])
            & (ms_full['strike_price'] == leg['strike'])
            & (ms_full['delivery_date'] == leg['delivery'])
            & ms_full['bid1'].notna() & (ms_full['bid1'] > 0)
            & ms_full['ask1'].notna() & (ms_full['ask1'] > 0)
        ]
        if rows.empty:
            continue   # 合约已到期或数据缺失，跳过

        r      = rows.iloc[0]
        mid_px = (float(r['bid1']) + float(r['ask1'])) / 2.0

        # 买入腿：mid 上涨为盈；卖出腿：mid 下跌为盈
        if leg['side'] == 'buy':
            total_pnl += (mid_px - leg['px']) * CONTRACT_MULT * leg.get('qty', 1)
        else:
            total_pnl += (leg['px'] - mid_px) * CONTRACT_MULT * leg.get('qty', 1)
    return total_pnl


def _compute_net_delta(positions: Dict[int, dict]) -> float:
    """
    计算全组合净 delta（有符号）。
    买入腿 delta 为正贡献，卖出腿为负贡献。
    """
    net = 0.0
    for pos in positions.values():
        for leg in pos['legs']:
            sign = 1 if leg['side'] == 'buy' else -1
            net += sign * leg.get('delta', 0.0) * leg.get('qty', 1)
    return net


def _get_stop_loss_frac(pos: dict) -> float:
    """
    [Adj-2] 根据仓位类型返回对应的止损比例。
    结构性组合（butterfly/straddle/calendar）：15%
    单腿 Mispricing：20%
    逻辑：bid-ask spread 本身约 5-10%，止损不能低于这个值，
    否则会被 bid-ask 噪声随机触发（不是真正的不利行情）。
    """
    if pos.get('is_structural', True):
        return SPREAD_STOP_LOSS_STRUCTURAL
    return SPREAD_STOP_LOSS_SINGLE


# ══════════════════════════════════════════════════════════════════════════
#  §12  回测主函数
# ══════════════════════════════════════════════════════════════════════════

def run_backtest():
    """
    回测主循环。

    执行流程：
    1. 枚举交易日（扫描 parquet 文件）
    2. 预计算每日跳空幅度（用于冷却期逻辑）
    3. 预计算强制平仓窗口（到期日倒推）
    4. 初始化 KF、各策略模块、账户状态
    5. 主循环：逐日、逐快照处理
       A → 标记强平仓位
       B → 执行强平
       C → 组合止损检查（[Fix-A] 使用全量快照）
       D → 自适应采样 + SVI 拟合 + KF 更新
       E → Z-score 回归平仓
       F → 新开仓信号生成和执行
    6. 统计输出（绩效报告、交易明细）
    7. 研究模式输出（Z-score 自相关分析）
    8. KF 状态持久化
    9. 图表生成
    """

    # ══ 步骤 1：枚举交易日 ══════════════════════════════════════════════════
    print('[1/9] 枚举交易日...')
    files_by_date: Dict[pd.Timestamp, Path] = {}
    for f in sorted(DATA_DIR.glob('*.parquet')):
        try:
            dt = pd.Timestamp(f.stem)   # 文件名即为交易日（YYYY-MM-DD）
            files_by_date[dt] = f
        except Exception:
            continue

    all_trade_dates = sorted(files_by_date.keys())
    if not all_trade_dates:
        raise FileNotFoundError(f'No parquet files in {DATA_DIR}')
    print(f'  交易日：{len(all_trade_dates)}  '
          f'{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')

    # ══ 步骤 2：预计算跳空幅度 ══════════════════════════════════════════════
    print('[2/9] 预计算跳空...')
    jump_map: Dict[pd.Timestamp, float] = {}
    daily_close_F: Dict[pd.Timestamp, float] = {}
    daily_open_F:  Dict[pd.Timestamp, float] = {}

    for td, fp in files_by_date.items():
        try:
            # 只读必要列节省内存（不读 IV/delta 等大字段）
            tmp = pd.read_parquet(fp, columns=['snap_time', 'F', 'exp_slot', 'snap_quality'])
            tmp = tmp[(tmp['snap_quality'] == 'ok') & (tmp['exp_slot'] == 1)]
            tmp['snap_time'] = pd.to_datetime(tmp['snap_time'])
            tmp = tmp.sort_values('snap_time')
            if not tmp.empty and tmp['F'].notna().any():
                daily_open_F[td]  = float(tmp['F'].dropna().iloc[0])   # 当日首个有效 F
                daily_close_F[td] = float(tmp['F'].dropna().iloc[-1])  # 当日最后 F
        except Exception:
            pass

    for i in range(1, len(all_trade_dates)):
        td, prev = all_trade_dates[i], all_trade_dates[i - 1]
        c_p = daily_close_F.get(prev, float('nan'))
        o_n = daily_open_F.get(td,   float('nan'))
        if not (pd.isna(c_p) or pd.isna(o_n)) and c_p > 0:
            jump_map[td] = float((o_n - c_p) / c_p)   # 跳空幅度（有符号）

    # ══ 步骤 3：预计算强平窗口 ══════════════════════════════════════════════
    print('[3/9] 预计算强平窗口...')
    all_delivery_dates: set = set()
    for fp in files_by_date.values():
        try:
            tmp = pd.read_parquet(fp, columns=['delivery_date'])
            all_delivery_dates.update(
                pd.to_datetime(tmp['delivery_date']).dt.normalize().unique())
        except Exception:
            pass

    # fc_window_start[delivery_date] = 开始强平的时间点（到期前 N 个交易日的 14:00）
    fc_window_start: Dict[pd.Timestamp, pd.Timestamp] = {}
    for dd_n in all_delivery_dates:
        tds_before = [td for td in all_trade_dates if td <= dd_n]
        if len(tds_before) >= FORCE_CLOSE_DAYS:
            fc_td = tds_before[-FORCE_CLOSE_DAYS]
            fc_window_start[dd_n] = pd.Timestamp(
                fc_td.year, fc_td.month, fc_td.day, 14, 0, 0)

    # ══ 步骤 4：初始化 ══════════════════════════════════════════════════════
    print('[4/9] 初始化...')

    # 每个到期月（slot 1 = 近月，slot 2 = 远月）维护独立的 KF
    kf: Dict[int, KalmanFilterSSVI] = {
        1: KalmanFilterSSVI(),
        2: KalmanFilterSSVI()}
    T_by_slot: Dict[int, float] = {1: 0.0, 2: 0.0}  # 各 slot 最新剩余年化期限

    sampler   = AdaptiveSampler()
    vix_track = VIXPercentileTracker()
    ct        = ContractZScoreTracker()   # 合约 Z-score 追踪器

    # 五个策略模块
    lv = LevelTrader()
    sk = SkewnessTrader()
    ku = KurtosisTrader()
    ts = TermStructureTrader()
    mp = MispricingTrader(ct)

    # 账户状态
    positions:     Dict[int, dict] = {}   # 当前持仓 {pid: position_dict}
    force_pending: set             = set()  # 待强平的 pid 集合
    no_open_dates: set             = set()  # 禁止开仓的到期日集合
    closed_trades: list            = []     # 已平仓的交易记录
    daily_pnl:     Dict            = {}     # 每日净利润
    available_cash = float(INITIAL_CAPITAL)
    capital_used   = 0.0
    pos_counter    = 0                      # 全局仓位 ID 计数器
    monthly_loss:  Dict            = {}     # 月度累计亏损
    jump_cooldown_until: Dict      = {}     # 各日的跳空冷却截止时间

    # 统计计数器
    signal_counts = {k: 0 for k in ['Level', 'Skewness', 'Kurtosis', 'TermStructure', 'Mispricing']}
    open_counts   = {k: 0 for k in signal_counts}

    # 研究模式：记录每次信号触发时的 Z-score（用于自相关分析）
    ic_records: list = [] if RESEARCH_MODE else None

    # ── 内嵌辅助函数（使用上面的 nonlocal 变量）────────────────────────────

    def _is_cooldown(t: pd.Timestamp) -> bool:
        """判断当前时刻是否在跳空冷却期内（避免在跳空后的混乱报价中开仓）。"""
        e = jump_cooldown_until.get(t.normalize())
        return e is not None and t < e

    def _can_open(t: pd.Timestamp) -> bool:
        """
        四个条件：
        ① 不在跳空冷却期
        ② 本月亏损未超上限
        ③ 持仓数未达上限
        ④ 有足够资金（至少够交 10 次手续费）
        """
        mk = (t.year, t.month)
        return (not _is_cooldown(t)
                and monthly_loss.get(mk, 0.0) > -MONTHLY_LOSS_LIMIT * INITIAL_CAPITAL
                and len(positions) < MAX_POSITIONS
                and available_cash > COMMISSION_PER_LEG * 10)

    def _open_trade(t: pd.Timestamp, signal: dict) -> bool:
        """
        尝试开仓。
        [Adj-3] 检查手续费比例：commission / notional < MAX_COMM_RATIO。
        返回 True 表示开仓成功。
        """
        nonlocal available_cash, capital_used, pos_counter
        legs = signal['legs']
        cap  = _cap_needed(legs)
        ntnl = _notional(legs)

        # 保证金不足，无法开仓
        if cap > available_cash:
            return False

        # [Adj-3] 手续费过高相对于名义价值，跳过（避免小合约被手续费侵蚀）
        total_comm = COMMISSION_PER_LEG * signal['n_comm_legs'] * 2  # 开+平两次
        if ntnl > 0 and total_comm / ntnl > MAX_COMM_RATIO:
            return False

        pos_counter    += 1
        available_cash -= cap
        capital_used   += cap

        if signal['signal_type'] == 'Mispricing':
            for leg in legs:
                mp.notify_open(leg.get('code', ''))

        positions[pos_counter] = {
            'open_time':      t,
            'signal_type':    signal['signal_type'],
            'direction':      signal['direction'],
            'z_open':         signal['z_score'],
            'legs':           legs,
            'n_comm_legs':    signal['n_comm_legs'],
            'cap':            cap,
            'notional':       ntnl,
            'is_structural':  signal.get('is_structural', True),
        }
        return True

    def _close_trade(pid: int, t: pd.Timestamp,
                     ms_full: pd.DataFrame, reason: str) -> Optional[dict]:
        """
        平仓。

        [Fix-A] 使用 ms_full（无 moneyness 过滤）查找平仓价格。
        买入腿以 bid1 卖出（对自己不利），卖出腿以 ask1 买回（对自己不利）。
        手续费 = 每腿手续费 × 腿数 × 2（开+平各一次）。
        """
        nonlocal available_cash, capital_used
        pos = positions.pop(pid, None)
        if pos is None:
            return None

        gross = 0.0
        close_pxs = []
        for leg in pos['legs']:
            # [Fix-A] 在全量快照中查找合约（不受 moneyness 过滤影响）
            rows = ms_full[
                (ms_full['call_put'] == leg['cp'])
                & (ms_full['strike_price'] == leg['strike'])
                & (ms_full['delivery_date'] == leg['delivery'])
                & ms_full['bid1'].notna() & (ms_full['bid1'] > 0)
                & ms_full['ask1'].notna() & (ms_full['ask1'] > 0)
            ]

            if rows.empty:
                # 真正找不到（已到期/数据缺失）→ 用开仓价，PnL 估算为 0
                # 注意：这里不再是 Bug，而是真实的数据缺失处理
                cpx = leg['px']
            else:
                r   = rows.iloc[0]
                # 平仓方向与开仓相反：买入腿 → 以 bid1 卖出；卖出腿 → 以 ask1 买回
                cpx = float(r['bid1'] if leg['side'] == 'buy' else r['ask1'])

            close_pxs.append(cpx)

            # 单腿盈亏 = (平仓价 - 开仓价) × 合约乘数 × 数量（买入腿）
            #         或 (开仓价 - 平仓价) × 合约乘数 × 数量（卖出腿）
            pnl_leg = (cpx - leg['px']) if leg['side'] == 'buy' else (leg['px'] - cpx)
            gross  += pnl_leg * CONTRACT_MULT * leg.get('qty', 1)

        comm = COMMISSION_PER_LEG * pos['n_comm_legs'] * 2   # 开仓+平仓共 2 次
        net  = gross - comm

        # 归还保证金并记录净收益
        available_cash += pos['cap'] + net
        capital_used   -= pos['cap']

        if pos['signal_type'] == 'Mispricing':
            for leg in pos['legs']:
                mp.notify_close(leg.get('code', ''))

        return {
            'open_time':     pos['open_time'],
            'close_time':    t,
            'signal_type':   pos['signal_type'],
            'direction':     pos['direction'],
            'z_open':        pos['z_open'],
            'close_reason':  reason,
            'gross_pnl':     round(gross, 2),
            'commission':    comm,
            'net_pnl':       round(net, 2),
            'hold_sec':      int((t - pos['open_time']).total_seconds()),
            'cap':           round(pos['cap'], 2),
            'notional':      round(pos['notional'], 2),
            'open_pxs':      [leg['px'] for leg in pos['legs']],
            'close_pxs':     close_pxs,
        }

    # ══ 步骤 5：主循环（逐日流式处理，避免全量加载 OOM）═══════════════════
    print('[5/9] 执行回测主循环...')
    total_snaps = 0

    for day_idx, td in enumerate(all_trade_dates):
        fp = files_by_date[td]
        try:
            raw_day = pd.read_parquet(fp)
        except Exception as e:
            print(f'  ⚠ 读取失败 {fp.name}: {e}')
            continue

        # ── 日级公共基础过滤 ────────────────────────────────────────────
        # 保留：snap_quality=='ok' + slot 1/2 + 各字段不为 NaN
        # 注意：这里不过滤 moneyness，保留全量用于平仓（[Fix-A]）
        base_mask = (
            (raw_day['snap_quality'] == 'ok')
            & raw_day['exp_slot'].isin([1, 2])
            & raw_day['bid1'].notna() & (raw_day['bid1'] > 0)
            & raw_day['ask1'].notna() & (raw_day['ask1'] > 0)
            & raw_day['F'].notna() & (raw_day['F'] > 0)
            & raw_day['T_year'].notna() & (raw_day['T_year'] > 0)
            & raw_day['iv'].notna() & (raw_day['iv'] > 0)
            & raw_day['delta'].notna()   # [Fix-B from 6.1.3] NaN delta 直接跳过
        )
        day_base = raw_day[base_mask].copy()
        if day_base.empty:
            continue

        # 时间和日期字段转换
        day_base['snap_time']     = pd.to_datetime(day_base['snap_time'])
        day_base['delivery_date'] = pd.to_datetime(day_base['delivery_date'])

        # 计算 log_k = log(K/F)（clip 防止极端值导致 log 溢出）
        day_base['log_k'] = np.log(
            (day_base['strike_price'] / day_base['F']).clip(0.5, 2.0)).astype(np.float32)

        # 计算 moneyness = K/F（用于 moneyness 过滤）
        day_base['moneyness'] = (day_base['strike_price'] / day_base['F']).astype(np.float32)

        # ── 跳空冷却期设置 ──────────────────────────────────────────────
        # 每日只设置一次，避免重复计算
        if td not in jump_cooldown_until:
            gap = abs(jump_map.get(td, 0.0))
            cd  = (JUMP_COOLDOWN_STRONG if gap >= JUMP_THRESHOLD_STRONG
                   else JUMP_COOLDOWN_WEAK  if gap >= JUMP_THRESHOLD_WEAK
                   else 300)   # 默认开盘 5 分钟冷却（等待报价稳定）
            jump_cooldown_until[td] = (
                pd.Timestamp(td.year, td.month, td.day, 9, 30, 0)
                + pd.Timedelta(seconds=cd))

        # ── VIX 分位数日更新 ────────────────────────────────────────────
        # 用当日 ATM IV 的中位数（避免单点异常值影响）
        atm_rows = day_base[day_base['log_k'].abs() < 0.01]
        if not atm_rows.empty:
            vix_track.update_daily(float(atm_rows['iv'].median()))

        # ── 快照列表（两个版本）────────────────────────────────────────
        # day_base：全量（无 moneyness 过滤），用于 [Fix-A] 平仓查找
        # day_trade：交易区间过滤，用于信号生成和 SVI 拟合（交易层）
        day_trade = day_base[
            (day_base['moneyness'] >= TRADE_MONEYNESS_LO)
            & (day_base['moneyness'] <= TRADE_MONEYNESS_HI)
        ]

        # 快照时间列表（5min 模式下等间隔下采样）
        all_snaps = sorted(day_base['snap_time'].unique())
        if FREQ_MODE == '5min':
            step = max(1, T_MAX_SEC // 30)          # 5min = 10 个 30s 快照
            all_snaps = all_snaps[step - 1::step]   # 取每组的最后一帧

        # 预先 groupby 以提升循环速度（避免每次快照都全表扫描）
        gb_full  = day_base.groupby('snap_time', sort=False)
        gb_trade = day_trade.groupby('snap_time', sort=False)
        total_snaps += len(all_snaps)

        # ── 快照级内层循环 ──────────────────────────────────────────────
        for snap_t in all_snaps:
            if snap_t not in gb_full.groups:
                continue

            # ms_full：全量快照（无 moneyness 限制），用于平仓和 MTM 计算
            ms_full = gb_full.get_group(snap_t)
            # ms：交易区间快照，用于信号生成
            ms = gb_trade.get_group(snap_t) if snap_t in gb_trade.groups else pd.DataFrame()

            snap_pnl = 0.0   # 本快照的净利润累计

            # 当前标的期货价格（用 slot 1 的中位数，多合约取中值更稳定）
            F_vals = ms_full['F'].dropna()
            F_now  = float(F_vals.median()) if len(F_vals) > 0 else 0.0

            # ── A: 标记强平仓位（到期前 N 个交易日）──────────────────
            for pid, pos in list(positions.items()):
                for leg in pos['legs']:
                    dd_n     = pd.Timestamp(leg['delivery']).normalize()
                    fc_start = fc_window_start.get(dd_n)
                    if fc_start is not None and snap_t >= fc_start:
                        force_pending.add(pid)
                        no_open_dates.add(dd_n)   # 该到期日禁止新开仓
                        break

            # ── B: 执行强平 ──────────────────────────────────────────
            for pid in list(force_pending):
                if pid not in positions:
                    force_pending.discard(pid)
                    continue
                rec = _close_trade(pid, snap_t, ms_full, 'force_close')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']
                    force_pending.discard(pid)

            # ── C: 组合整体止损检查 ───────────────────────────────────
            # [Fix from 6.1.3] 对整个 spread 计算 MTM PnL，超阈值才止损
            # 单腿亏损不触发止损（spread 的本质：一腿亏+另一腿赚）
            # [Adj-2] 止损阈值按策略类型区分
            sl_pids = []
            for pid, pos in positions.items():
                if pid in force_pending:
                    continue
                spread_pnl = _spread_mtm_pnl(pos, ms_full)   # [Fix-A] 用 ms_full
                sl_frac    = _get_stop_loss_frac(pos)          # [Adj-2] 动态止损
                if spread_pnl < -sl_frac * pos['notional']:
                    sl_pids.append(pid)
            for pid in sl_pids:
                if pid not in positions:
                    continue
                rec = _close_trade(pid, snap_t, ms_full, 'spread_stop_loss')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']

            # ── D: 自适应采样 + SVI 拟合 + KF 更新 ──────────────────
            b1_all = ms_full['bid1'].fillna(0).values
            a1_all = ms_full['ask1'].fillna(0).values
            triggered, spread_noisy = sampler.check(snap_t, F_now, b1_all, a1_all)

            if triggered:
                for slot in [1, 2]:
                    # [Fix-B] SVI 拟合用更宽区间 [0.90, 1.10]
                    # 从 day_base（全量）中筛选拟合区间数据
                    sl_df = day_base[
                        (day_base['snap_time'] == snap_t)
                        & (day_base['exp_slot'] == slot)
                        & day_base['iv'].notna() & (day_base['iv'] > 0)
                        & day_base['log_k'].notna()
                        & (day_base['moneyness'] >= FIT_MONEYNESS_LO)
                        & (day_base['moneyness'] <= FIT_MONEYNESS_HI)
                    ].copy()

                    # 如果有 bid1_volume 字段，进一步过滤无成交量的报价
                    if 'bid1_volume' in day_base.columns:
                        sl_df = sl_df[sl_df['bid1_volume'].notna() & (sl_df['bid1_volume'] > 0)]

                    if len(sl_df) < SVI_MIN_POINTS:
                        continue

                    T_s = float(sl_df['T_year'].median())
                    if T_s <= 0:
                        continue
                    T_by_slot[slot] = T_s

                    k_arr  = sl_df['log_k'].values.astype(np.float64)
                    iv_arr = sl_df['iv'].values.astype(np.float64)   # 预计算字段

                    # vega 加权：ATM 附近的点对拟合贡献更大（因为 ATM 流动性最好）
                    vg_arr = (sl_df['vega'].fillna(0.0).values.astype(np.float64)
                              if 'vega' in sl_df.columns else np.zeros(len(sl_df)))
                    w_arr  = np.where(vg_arr > 0, vg_arr, 0.01)   # 无 vega 时用均等权重

                    # 热启动：用上一时刻 KF 平滑值（通常已接近最优，减少迭代次数）
                    x0_hot = kf[slot].get_smoothed_params() if kf[slot].initialized else None

                    # 日历无套利约束：另一到期月的参数
                    other_slot    = 2 if slot == 1 else 1
                    params_other  = (kf[other_slot].get_smoothed_params()
                                     if kf[other_slot].initialized else None)
                    other_is_near = (slot == 2)   # slot==2 拟合远月，params_other 是近月

                    p_obs = fit_svi_lbfgsb(
                        k_arr, iv_arr, T_s, w_arr, x0_hot,
                        None, params_other, other_is_near)

                    if p_obs is None:
                        continue

                    # 创新范数过小 → 跳过更新（节省计算，减少噪声积累）
                    if kf[slot].initialized:
                        innov_norm = float(np.linalg.norm(
                            p_obs - kf[slot].get_smoothed_params()))
                        if innov_norm < EPSILON_SKIP:
                            continue

                    kf[slot].update(p_obs, spread_noisy=spread_noisy)

            # ── E: Z-score 回归平仓 ──────────────────────────────────
            # [Adj-1] Z_EXIT = 0.1（低于此值才平仓，给均值回归充足时间）
            # [Adj-5] 最短持仓时间保护：持仓时长不足 MIN_HOLD_SEC[策略] 时
            #         即使 Z-score 已回落到 Z_EXIT 以下，也不允许平仓。
            #
            # 【为什么这很重要？】
            # 从实盘回测数据中发现大量 30-390 秒就平仓的交易：
            #   - 开仓支付一次手续费
            #   - 市场噪声让 Z-score 短暂抖动到 0.1 以下
            #   - 立即触发平仓，再支付一次手续费
            #   - 净利润几乎必然是负数（双倍手续费 vs 极小的价格变动）
            # 最短持仓时间直接切断这个路径，确保策略有足够时间等待信号发挥。
            #
            # 各策略的 MIN_HOLD_SEC 设计逻辑：
            #   Mispricing(600s)：单腿 IV 残差，最快回归，10 分钟够用
            #   Skewness(1200s)：偏度需要 20 分钟的市场调整时间
            #   Level(1800s)：整体 IV 水平波动比偏度慢，需要 30 分钟
            #   Kurtosis(1800s)：b 参数回测中有动量性，30 分钟是最低要求
            #   TermStructure(3600s)：期限结构是所有参数中最慢变化的，需要 1 小时
            if kf[1].initialized:
                exit_pids = []
                for pid, pos in positions.items():
                    if pid in force_pending:
                        continue
                    st = pos['signal_type']

                    # [Adj-5] 最短持仓时间检查：未达到最短持仓时间的仓位跳过
                    hold_elapsed = (snap_t - pos['open_time']).total_seconds()
                    min_hold     = MIN_HOLD_SEC.get(st, 600)  # 默认 10 分钟
                    if hold_elapsed < min_hold:
                        # 持仓时间不足，即使 Z-score 已回落也不平仓
                        # 这是策略的"耐心等待期"——不能因为短期噪声放弃仓位
                        continue

                    # 根据策略类型读取对应 KF 参数的当前 Z-score
                    if st == 'Level':
                        z_now = abs(kf[1].get_param_zscore('a'))
                    elif st == 'Skewness':
                        z_now = abs(kf[1].get_param_zscore('rho'))
                    elif st == 'Kurtosis':
                        z_now = abs(kf[1].get_param_zscore('b'))
                    elif st == 'TermStructure':
                        z_now = abs(ts.current_zscore())
                    elif st == 'Mispricing':
                        code  = pos['legs'][0].get('code', '')
                        z_now = abs(ct.get_zscore(code))
                    else:
                        continue

                    if z_now < Z_EXIT:
                        exit_pids.append(pid)  # Z-score 已充分回归 + 持仓够久 → 平仓

                for pid in exit_pids:
                    if pid not in positions:
                        continue
                    rec = _close_trade(pid, snap_t, ms_full, 'z_exit')
                    if rec:
                        closed_trades.append(rec)
                        snap_pnl += rec['net_pnl']

            # ── F: 新开仓 ────────────────────────────────────────────
            if triggered and _can_open(snap_t) and kf[1].initialized and not ms.empty:

                # 计算自适应 Z 阈值（高 IV 环境需要更显著的偏差才开仓）
                atm_mask = ms['log_k'].abs() < 0.01
                atm_iv_now = float(ms.loc[atm_mask, 'iv'].median()) \
                             if atm_mask.any() else 0.2
                adap_z = vix_track.adaptive_z(atm_iv_now)

                # [Fix-E] 计算当前组合净 delta（传给 Mispricing 扫描器）
                net_delta_now = _compute_net_delta(positions)

                # 按优先级生成各策略信号
                new_sigs = []

                sig = lv.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Level'] += 1; new_sigs.append(sig)

                sig = sk.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Skewness'] += 1; new_sigs.append(sig)

                # Kurtosis：call 和 put 蝶式各尝试，取第一个成功的
                for cp_try in ['C', 'P']:
                    sig = ku.generate(ms, kf[1], adap_z, slot=1,
                                      cp=cp_try, T_year=T_by_slot.get(1, 0.0))
                    if sig:
                        signal_counts['Kurtosis'] += 1; new_sigs.append(sig); break

                # TermStructure 需要两个 KF 都初始化（近月+远月）
                if kf[2].initialized:
                    sig = ts.update_and_signal(
                        ms, kf[1], kf[2],
                        T_by_slot.get(1, 0.0), T_by_slot.get(2, 0.0), adap_z)
                    if sig:
                        signal_counts['TermStructure'] += 1; new_sigs.append(sig)

                # Mispricing：扫描所有候选合约，最多取 3 个
                m_sigs = mp.scan(ms, kf, T_by_slot, adap_z, slot=1,
                                 current_net_delta=net_delta_now)
                if m_sigs:
                    signal_counts['Mispricing'] += 1; new_sigs.append(m_sigs[0])

                # 逐个尝试开仓（账户限制可能中途停止）
                for sig in new_sigs:
                    if not _can_open(snap_t):
                        break   # 账户资金或仓位限制

                    # 检查该信号的所有腿是否满足开仓条件
                    valid = True
                    for leg in sig['legs']:
                        dd_n = pd.Timestamp(leg['delivery']).normalize()
                        if dd_n in no_open_dates:
                            valid = False; break  # 到期日在禁止列表中
                        tds_left = len([x for x in all_trade_dates if td <= x <= dd_n])
                        if tds_left < NO_OPEN_DAYS:
                            valid = False; break  # 剩余交易日不足

                    if not valid:
                        continue

                    if _open_trade(snap_t, sig):
                        open_counts[sig['signal_type']] += 1

                # 研究模式：记录当前时刻的 Z-score（供事后自相关分析）
                if RESEARCH_MODE and ic_records is not None:
                    for nm in ['a', 'b', 'rho']:
                        ic_records.append({
                            'snap_time':  snap_t,
                            'param':      nm,
                            'z_score':    kf[1].get_param_zscore(nm),
                            'atm_iv':     atm_iv_now,
                            'adaptive_z': adap_z,
                        })

            # 更新日度和月度盈亏
            daily_pnl[td] = daily_pnl.get(td, 0.0) + snap_pnl
            mk = (snap_t.year, snap_t.month)
            if snap_pnl < 0:
                monthly_loss[mk] = monthly_loss.get(mk, 0.0) + snap_pnl

        # 每 20 个交易日打印一次进度
        if day_idx % 20 == 0:
            print(f'  [{day_idx+1}/{len(all_trade_dates)}] {td.date()}  '
                  f'pos={len(positions)}  closed={len(closed_trades)}  '
                  f'cash={available_cash:,.0f}')

    # ══ 期末清仓（数据最后一天）══════════════════════════════════════════
    last_td = all_trade_dates[-1]
    try:
        last_raw = pd.read_parquet(files_by_date[last_td])
        last_raw = last_raw[
            (last_raw['snap_quality'] == 'ok')
            & last_raw['exp_slot'].isin([1, 2])
            & last_raw['bid1'].notna() & (last_raw['bid1'] > 0)
            & last_raw['ask1'].notna() & (last_raw['ask1'] > 0)
        ].copy()
        last_raw['snap_time']     = pd.to_datetime(last_raw['snap_time'])
        last_raw['delivery_date'] = pd.to_datetime(last_raw['delivery_date'])
        if not last_raw.empty:
            t_last  = last_raw['snap_time'].max()
            ms_last = last_raw[last_raw['snap_time'] == t_last]
            for pid in list(positions.keys()):
                rec = _close_trade(pid, t_last, ms_last, 'end_of_data')
                if rec:
                    closed_trades.append(rec)
                    daily_pnl[last_td] = daily_pnl.get(last_td, 0.0) + rec['net_pnl']
    except Exception as e:
        print(f'  ⚠ 期末清仓失败: {e}')

    # ══ 步骤 6：统计输出 ════════════════════════════════════════════════════
    print(f'\n[6/9] 统计输出...')
    print(f'  总快照数：{total_snaps:,}  信号触发：{signal_counts}')
    print(f'  开仓统计：{open_counts}')

    trades_df = pd.DataFrame(closed_trades)
    if trades_df.empty:
        print('  ⚠ 无成交记录')
        return

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    # 日度 PnL 时间序列（用于计算 Sharpe 和最大回撤）
    pnl_ts  = pd.Series(daily_pnl).sort_index().reindex(
        pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
    cum_pnl = pnl_ts.cumsum()
    dd      = cum_pnl - cum_pnl.cummax()   # 回撤 = 累计净利 - 历史最高点
    max_dd  = dd.min()

    # Sharpe ratio（只用有交易的交易日，避免大量零值拉低 std）
    nz     = pnl_ts[pnl_ts != 0]
    sharpe = (nz.mean() / nz.std() * np.sqrt(252)
              if len(nz) > 1 and nz.std() > 0 else 0.0)

    total = trades_df['net_pnl'].sum()
    wm    = trades_df['net_pnl'] > 0
    wr    = wm.mean()
    ann_d = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_r = (total / INITIAL_CAPITAL) * (365 / max(ann_d, 1)) * 100

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 6.1.4  |  KF-SSVI 修正注释版 [{FREQ_MODE}]  |  {RUN_TS}')
    print(sep)
    print(f'  修正：[A]平仓全量查找 [B]拟合0.90-1.10 [C]TS方向 '
          f'[D]蝶式重合 [E]净Delta上限 [F]TS统计')
    print(f'  调整：[1]Z_EXIT={Z_EXIT} [2]止损15%/20% [3]手续费比例<{MAX_COMM_RATIO:.0%} '
          f'[4]自相关分析 [5]最短持仓{list(MIN_HOLD_SEC.values())}s')
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  模式：{"研究" if RESEARCH_MODE else "执行"}  频率：{FREQ_MODE}')
    print(f'  Z_ENTRY=自适应(基准{Z_BASE})  Z_EXIT={Z_EXIT}  NET_DELTA_CAP={NET_DELTA_CAP}')
    print(f'  笔数：{len(trades_df)}  '
          f'(L={open_counts["Level"]} Sk={open_counts["Skewness"]} '
          f'Ku={open_counts["Kurtosis"]} TS={open_counts["TermStructure"]} '
          f'Mp={open_counts["Mispricing"]})')
    print(f'  净利：{total:,.0f}  毛利：{trades_df["gross_pnl"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{wr:.1%}  Sharpe(日)：{sharpe:.3f}  MaxDD：{max_dd:,.0f}')

    pf_denom = abs(trades_df.loc[~wm, 'net_pnl'].sum())
    pf = trades_df.loc[wm, 'net_pnl'].sum() / pf_denom if pf_denom > 0 else float('inf')
    print(f'  盈亏比：{pf:.2f}  年化（初）：{ann_r:.2f}%')

    print('\n  按策略类型：')
    for st, g in trades_df.groupby('signal_type'):
        wr_s = (g['net_pnl'] > 0).mean()
        print(f'    {st:15s}: {len(g):4d}笔  净利={g["net_pnl"].sum():>10,.0f}  '
              f'胜率={wr_s:.0%}  均持={g["hold_sec"].mean()/60:.1f}min')

    print('\n  月度绩效：')
    for m, row in trades_df.groupby('month').agg(
            n=('net_pnl', 'count'),
            pnl=('net_pnl', 'sum'),
            wr=('net_pnl', lambda x: (x > 0).mean())).iterrows():
        print(f'    {m}: {int(row["n"]):4d}笔 | {row["pnl"]:>10,.0f}元 | {row["wr"]:.0%}')

    print('\n  平仓原因分布：')
    for reason, g in trades_df.groupby('close_reason'):
        print(f'    {reason:25s}: {len(g):4d}笔 | {g["net_pnl"].sum():>10,.0f}元')

    # 保存交易明细
    trades_df.sort_values('open_time').to_csv(
        _out('trades.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out("trades.csv").name}')

    # ══ 步骤 7：研究模式输出（Z-score 自相关分析）══════════════════════════
    if RESEARCH_MODE:
        print('[7/9] 研究模式输出...')

        # 7a. IC 记录
        if ic_records:
            ic_df = pd.DataFrame(ic_records)
            ic_df.to_csv(_out('ic_log.csv'), index=False, encoding='utf-8-sig')
            print(f'  IC 记录：{len(ic_df)} 条')

            # 7b. [Adj-4] Z-score 自相关分析
            # 关键诊断：如果 lag-1 自相关 > 0，说明 Z-score 有动量性，不适合做反转
            print('  计算 Z-score 自相关...')
            acorr_df = compute_zscore_autocorr(ic_records)
            if not acorr_df.empty:
                acorr_path = _out('zscore_autocorr.csv')
                acorr_df.to_csv(acorr_path, encoding='utf-8-sig')
                print(f'  → {acorr_path.name}')

                # 打印 lag 1-10 的自相关（快速诊断）
                print('\n  【关键诊断】Z-score 时序自相关（前 10 阶）：')
                print(f'  {"lag":>5}  {"a(Level)":>12}  {"b(Kurtosis)":>12}  {"rho(Skewness)":>14}')
                print(f'  {"说明":>5}  {"正=动量，负=均值回归":>40}')
                for lag in range(1, 11):
                    row = acorr_df.loc[lag]
                    marker = '← !' if any(abs(v) > 0.1 for v in row.values) else ''
                    print(f'  {lag:>5}  '
                          f'{row.get("a", float("nan")):>12.4f}  '
                          f'{row.get("b", float("nan")):>12.4f}  '
                          f'{row.get("rho", float("nan")):>14.4f}  {marker}')
                print()
                print('  ✓ 若 lag-1 自相关 > 0.1：信号在 1min 频率下有动量，'
                      '均值回归策略会系统性亏损')
                print('  ✓ 建议：找到自相关首次转负的 lag N，'
                      '换用 N 分钟频率重新回测')
    else:
        print('[7/9] 非研究模式，跳过 IC 和自相关分析')

    # ══ 步骤 8：KF 状态持久化（用于多日连续回测）══════════════════════════
    print('[8/9] 持久化 KF 状态...')
    with open(KF_STATE_FILE, 'wb') as f:
        pickle.dump({slot: kf[slot].to_dict() for slot in [1, 2]}, f)
    print(f'  → {KF_STATE_FILE.name}')

    # ══ 步骤 9：图表生成 ════════════════════════════════════════════════════
    print('[9/9] 绘制图表...')
    C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_DARK = '#2c3e50'; C_GRAY = '#95a5a6'

    fig = plt.figure(figsize=(18, 20))
    gs  = gridspec.GridSpec(5, 2, figure=fig, hspace=0.52, wspace=0.35)

    # 子图 1：累计净利 + 回撤（全宽）
    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl >= 0), alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl < 0), alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(dd.index, dd, 0, alpha=0.2, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.1.4 [{FREQ_MODE}]  Sharpe={sharpe:.2f}  '
                  f'MaxDD={max_dd:,.0f}', fontsize=12)
    ax1.set_ylabel('元'); ax1.legend(fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='x', rotation=30)

    # 子图 2：月度净利柱状图
    ax2 = fig.add_subplot(gs[1, 0])
    mo_pnl = trades_df.groupby('month')['net_pnl'].sum()
    ax2.bar(range(len(mo_pnl)), mo_pnl.values,
            color=[C_GREEN if v >= 0 else C_RED for v in mo_pnl], alpha=0.8)
    ax2.set_xticks(range(len(mo_pnl)))
    ax2.set_xticklabels([str(m) for m in mo_pnl.index], rotation=45, fontsize=7)
    ax2.axhline(0, color=C_GRAY, lw=0.8); ax2.set_title('月度净利')

    # 子图 3：各策略净利（横向条形图）
    ax3 = fig.add_subplot(gs[1, 1])
    st_pnl = trades_df.groupby('signal_type')['net_pnl'].sum().sort_values()
    ax3.barh(range(len(st_pnl)), st_pnl.values,
             color=[C_GREEN if v >= 0 else C_RED for v in st_pnl], alpha=0.8)
    ax3.set_yticks(range(len(st_pnl)))
    ax3.set_yticklabels(st_pnl.index, fontsize=9)
    ax3.axvline(0, color=C_GRAY, lw=0.8); ax3.set_title('策略净利')

    # 子图 4：持仓时长分布
    ax4 = fig.add_subplot(gs[2, 0])
    hold_min = trades_df['hold_sec'] / 60
    ax4.hist(hold_min.clip(0, hold_min.quantile(0.99)),
             bins=50, color=C_DARK, alpha=0.7, edgecolor='white')
    ax4.set_title('持仓时长（分钟）'); ax4.set_xlabel('分钟')

    # 子图 5：单笔盈亏分布
    ax5 = fig.add_subplot(gs[2, 1])
    pnl_clip = trades_df['net_pnl'].clip(
        trades_df['net_pnl'].quantile(0.01),
        trades_df['net_pnl'].quantile(0.99))
    ax5.hist(pnl_clip, bins=50, color=C_DARK, alpha=0.7, edgecolor='white')
    ax5.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax5.axvline(pnl_clip.mean(), color=C_GREEN, lw=1.2, ls='--',
                label=f'均值={pnl_clip.mean():.0f}')
    ax5.set_title('单笔盈亏分布'); ax5.legend(fontsize=8)

    # 子图 6：各策略累计净利曲线
    ax6 = fig.add_subplot(gs[3, 0])
    for st_name, g in trades_df.groupby('signal_type'):
        cum = g.sort_values('close_time')['net_pnl'].cumsum()
        ax6.plot(range(len(cum)), cum.values, label=st_name, alpha=0.85)
    ax6.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax6.set_title('各策略累计净利'); ax6.legend(fontsize=7)

    # 子图 7：平仓原因净利
    ax7 = fig.add_subplot(gs[3, 1])
    reason_pnl = trades_df.groupby('close_reason')['net_pnl'].sum()
    ax7.bar(range(len(reason_pnl)), reason_pnl.values,
            color=[C_GREEN if v >= 0 else C_RED for v in reason_pnl], alpha=0.8)
    ax7.set_xticks(range(len(reason_pnl)))
    ax7.set_xticklabels(reason_pnl.index, rotation=25, fontsize=8)
    ax7.axhline(0, color=C_GRAY, lw=0.8); ax7.set_title('平仓原因净利')

    # 子图 8：Z-score 自相关图（研究模式，全宽）
    if RESEARCH_MODE and ic_records:
        acorr_df = compute_zscore_autocorr(ic_records)
        if not acorr_df.empty:
            ax8 = fig.add_subplot(gs[4, :])
            for col in acorr_df.columns:
                ax8.plot(acorr_df.index, acorr_df[col], marker='o', markersize=3,
                         label=f'{col} 参数', alpha=0.85)
            ax8.axhline(0, color='black', lw=1.0, ls='-')
            ax8.axhline(0.1, color=C_RED, lw=0.8, ls='--', alpha=0.6)
            ax8.axhline(-0.1, color=C_GREEN, lw=0.8, ls='--', alpha=0.6)
            ax8.set_xlabel('Lag（触发间隔数，≈分钟）')
            ax8.set_ylabel('自相关系数')
            ax8.set_title('Z-score 时序自相关\n'
                          '（> 0 = 动量，均值回归策略失效；'
                          '< 0 = 均值回归，策略有效区间）')
            ax8.legend(fontsize=9)
            ax8.grid(alpha=0.3)

    fig.suptitle(
        f'Backtest 6.1.4 — KF-SSVI 修正版 [{FREQ_MODE}]  |  {RUN_TS}\n'
        f'净利={total:,.0f}  胜率={wr:.1%}  Sharpe={sharpe:.3f}  '
        f'MaxDD={max_dd:,.0f}  年化={ann_r:.2f}%',
        fontsize=11, y=1.01)

    chart_path = _out('chart.png')
    fig.savefig(chart_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {chart_path.name}')
    print(f'\n[完成] 所有输出保存于 {OUT_DIR}')


# ══════════════════════════════════════════════════════════════════════════
#  §13  入口点
# ══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    run_backtest()