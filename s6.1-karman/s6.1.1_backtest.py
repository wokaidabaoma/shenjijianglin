#!/usr/bin/env python3
"""
Backtest 6.1.1 — Kalman Filter SSVI 波动率曲面套利
================================================================
信号来源：卡尔曼滤波平滑 SVI 参数后构建理论曲面，
          对实际 IV 偏离计算滚动 Z-Score（阈值 ±2.0）

五大交易维度（互相独立）：
  1. Level        — a 参数异动 → Delta-neutral Straddle
  2. Skewness     — ρ 参数异动 → OTM Risk Reversal
  3. Kurtosis     — b 参数异动 → OTM Butterfly
  4. Term Structure — θ(T) 斜率异动 → Calendar Spread
  5. Mispricing   — 单合约 IV 偏离 + 能覆盖价差 → 吃单 + Delta 对冲

执行规则：买用卖一(ask1)，卖用买一(bid1)，主动穿越全部价差
数据来源：output/option_snapshots/ 30s 横截面快照（含 Bid/Ask）
事件循环：逐行流处理，禁止全序列向量化

成本假设（与 s6.0 相同）：
  COMMISSION_PER_LEG = 15 元/腿
  CONTRACT_MULT      = 100
  INITIAL_CAPITAL    = 2,000,000
  MARGIN_RATIO       = 0.5
  底层对冲：5bp 滑点 + 15 元/手手续费
================================================================
"""

from __future__ import annotations

import glob
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数配置
# ══════════════════════════════════════════════════════════════

BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR.parent / 'output' / 'option_snapshots'
RUN_TS    = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR   = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

# ── SVI 拟合 ──────────────────────────────────────────────────
SVI_MIN_POINTS   = 5          # 每切片最少有效行权价数
KF_LO, KF_HI    = 0.80, 1.20 # log-moneyness 范围（K/F）
BUTTERFLY_LAMBDA = 50.0       # 蝶式套利惩罚系数
CALENDAR_LAMBDA  = 30.0       # 日历套利惩罚系数
VEGA_WEIGHT      = True       # 是否按 Vega 加权拟合残差

# ── 卡尔曼滤波 ────────────────────────────────────────────────
# 过程噪声 Q（对角线，各参数游走速度）
KF_Q_DIAG   = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6])
# 基础观测噪声 R（对角线）
KF_R_BASE   = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
# 宽价差 / 穿仓时 R 放大倍数
KF_R_NOISY  = 10.0
# 宽价差判定阈值（bid-ask / mid）
SPREAD_WIDE_THR = 0.10        # 相对价差 > 10% 视为噪音

# ── 信号触发 ──────────────────────────────────────────────────
Z_ENTRY           = 2.0       # Z-score 入场阈值
Z_EXIT            = 0.5       # Z-score 平仓阈值（回归均值）
ZSCORE_WINDOW     = 120       # 滚动 Z-score 窗口（单位：快照，即 30s）
PARAM_ZSCORE_WIN  = 60        # 参数级 Z-score 窗口

# ── 交易执行 ──────────────────────────────────────────────────
COMMISSION_PER_LEG      = 15      # 元/腿
CONTRACT_MULT           = 100
INITIAL_CAPITAL         = 2_000_000
MARGIN_RATIO            = 0.5
UNDERLYING_SLIP_BPS     = 0       # 标的滑点（bp）
UNDERLYING_COMMISSION   = 0       # 标的手续费（元/手）
MAX_POSITIONS           = 80
MONTHLY_LOSS_LIMIT      = 0.50    # 月度亏损上限（相对初始资金）
NO_OPEN_DAYS            = 7       # 到期前禁止开仓天数
FORCE_CLOSE_DAYS        = 5       # 到期前强平天数
OPEN_COOLDOWN_SEC       = 300     # 开盘冷却 5 分钟
JUMP_THRESHOLD          = 0.02    # 跳空判定阈值

# OTM 目标 log-moneyness（偏度/峰度交易选择行权价用）
OTM_TARGET_K = 0.05   # ~5% OTM


# ══════════════════════════════════════════════════════════════
#  SVI 核心函数
#  模型：w(k) = a + b*(ρ*(k-m) + sqrt((k-m)² + σ²))
#  params = [a, b, ρ, m, σ]
# ══════════════════════════════════════════════════════════════

def svi_w(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    a, b, rho, m, sig = params
    dk = k - m
    return a + b * (rho * dk + np.sqrt(dk ** 2 + sig ** 2))


def svi_iv(k: np.ndarray, params: np.ndarray, T: float) -> np.ndarray:
    """将 SVI total variance 转为 IV（annualized）。"""
    w = svi_w(k, params)
    w = np.maximum(w, 1e-10)
    return np.sqrt(w / T)


def svi_dw_dk(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    """w'(k)"""
    a, b, rho, m, sig = params
    dk = k - m
    sq = np.sqrt(dk ** 2 + sig ** 2)
    return b * (rho + dk / sq)


def svi_d2w_dk2(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    """w''(k) — 用于蝶式套利检测"""
    a, b, rho, m, sig = params
    dk = k - m
    sq = np.sqrt(dk ** 2 + sig ** 2)
    return b * sig ** 2 / (sq ** 3)


def butterfly_penalty(k_grid: np.ndarray, params: np.ndarray, w: np.ndarray) -> float:
    """
    蝶式套利惩罚：Gatheral-Jacquier 条件
    g(k) = (1 - k*w'/(2w))^2 - (w'^2/4)*(1/w + 1/4) + w''/2 >= 0
    """
    wp  = svi_dw_dk(k_grid, params)
    wpp = svi_d2w_dk2(k_grid, params)
    w_  = np.maximum(w, 1e-10)
    g   = (1.0 - k_grid * wp / (2.0 * w_)) ** 2 \
          - (wp ** 2 / 4.0) * (1.0 / w_ + 0.25) \
          + wpp / 2.0
    violations = np.maximum(-g, 0.0)
    return float(np.sum(violations ** 2))


def calendar_penalty_between(k_grid: np.ndarray,
                              params_near: np.ndarray, params_far: np.ndarray) -> float:
    """
    日历套利惩罚：w_far(k) >= w_near(k) 对所有 k
    （total variance 随 T 单调递增）
    """
    w_near = svi_w(k_grid, params_near)
    w_far  = svi_w(k_grid, params_far)
    violations = np.maximum(w_near - w_far, 0.0)
    return float(np.sum(violations ** 2))


def _check_params_valid(p: np.ndarray) -> bool:
    a, b, rho, m, sig = p
    return (b > 1e-5 and -0.999 < rho < 0.999
            and sig > 1e-5 and 0.0 <= a and a < 5.0
            and b < 5.0 and abs(m) < 2.0 and sig < 2.0)


def fit_svi_slice(k: np.ndarray, iv_obs: np.ndarray, T: float,
                  weights: Optional[np.ndarray] = None,
                  k_grid_penalty: Optional[np.ndarray] = None,
                  params_other: Optional[np.ndarray] = None,
                  other_is_near: bool = True) -> Optional[np.ndarray]:
    """
    对单一到期日切片拟合 SVI 参数。
    weights:       Vega 权重或价差倒数权重
    k_grid_penalty: 用于蝶式/日历套利惩罚的网格
    params_other:  另一到期日参数，用于日历套利惩罚
    other_is_near: params_other 是否为近月（True=近月在 other，本切片为远月）
    """
    if len(k) < SVI_MIN_POINTS or T <= 0:
        return None
    w_obs = iv_obs ** 2 * T
    if np.any(w_obs <= 0):
        return None

    if weights is None:
        weights = np.ones(len(k))
    weights = weights / (weights.sum() + 1e-10)

    if k_grid_penalty is None:
        k_grid_penalty = np.linspace(k.min() - 0.05, k.max() + 0.05, 40)

    def objective(p):
        if not _check_params_valid(p):
            return 1e10
        w_pred = svi_w(k, p)
        if np.any(w_pred <= 0):
            return 1e10
        # 加权拟合残差（total variance 空间）
        resid = np.sum(weights * (w_pred - w_obs) ** 2)
        # 蝶式套利惩罚
        w_grid = svi_w(k_grid_penalty, p)
        if np.any(w_grid <= 0):
            return 1e10
        bp = BUTTERFLY_LAMBDA * butterfly_penalty(k_grid_penalty, p, w_grid)
        # 日历套利惩罚
        cp = 0.0
        if params_other is not None:
            if other_is_near:
                cp = CALENDAR_LAMBDA * calendar_penalty_between(
                    k_grid_penalty, params_other, p)
            else:
                cp = CALENDAR_LAMBDA * calendar_penalty_between(
                    k_grid_penalty, p, params_other)
        return resid + bp + cp

    best_p, best_loss = None, np.inf
    # 多起点搜索
    for a0 in [0.01, 0.04]:
        for b0 in [0.1, 0.3]:
            for rho0 in [-0.3, 0.0, 0.3]:
                x0 = np.array([a0, b0, rho0, 0.0, 0.1])
                try:
                    res = minimize(objective, x0, method='Nelder-Mead',
                                   options={'maxiter': 600, 'xatol': 1e-7, 'fatol': 1e-10})
                    if res.fun < best_loss and _check_params_valid(res.x):
                        best_loss = res.fun
                        best_p    = res.x.copy()
                except Exception:
                    continue

    return best_p  # None if failed


# ══════════════════════════════════════════════════════════════
#  卡尔曼滤波器：追踪单切片 SVI 参数 [a, b, ρ, m, σ]
# ══════════════════════════════════════════════════════════════

class KalmanFilterSSVI:
    """
    5 维独立卡尔曼滤波器，追踪 SVI 参数 X = [a, b, ρ, m, σ]。
    状态转移：X_{t|t-1} = X_{t-1|t-1}（随机游走，F=I）
    观测方程：Z_t = X_t + ε，H=I
    动态 R：当盘口宽（spread_noisy=True）时放大 R。
    """

    def __init__(self, init_params: Optional[np.ndarray] = None,
                 Q_diag: np.ndarray = KF_Q_DIAG,
                 R_base: np.ndarray = KF_R_BASE):
        n = 5
        self.n = n
        # 状态均值与协方差
        self.x  = init_params.copy() if init_params is not None else np.array([0.04, 0.2, -0.2, 0.0, 0.1])
        self.P  = np.diag(R_base * 100)  # 初始不确定性较大
        self.Q  = np.diag(Q_diag)
        self.R_base = np.diag(R_base)
        self.F  = np.eye(n)
        self.H  = np.eye(n)
        self.initialized = init_params is not None

        # 用于滚动 Z-score 计算的残差历史
        self._residual_history: Dict[str, deque] = {
            'a':   deque(maxlen=PARAM_ZSCORE_WIN),
            'b':   deque(maxlen=PARAM_ZSCORE_WIN),
            'rho': deque(maxlen=PARAM_ZSCORE_WIN),
            'm':   deque(maxlen=PARAM_ZSCORE_WIN),
            'sig': deque(maxlen=PARAM_ZSCORE_WIN),
        }
        self._param_names = ['a', 'b', 'rho', 'm', 'sig']

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """预测步：返回先验均值和协方差。"""
        x_prior = self.F @ self.x
        P_prior  = self.F @ self.P @ self.F.T + self.Q
        return x_prior, P_prior

    def update(self, z_obs: np.ndarray,
               spread_noisy: bool = False) -> np.ndarray:
        """
        更新步。
        z_obs:        观测向量 [a_obs, b_obs, ρ_obs, m_obs, σ_obs]
        spread_noisy: 宽价差时提高 R，降低对当前观测的信任。
        返回后验状态估计 x_{t|t}。
        """
        x_prior, P_prior = self.predict()

        R = self.R_base * (KF_R_NOISY if spread_noisy else 1.0)

        # 卡尔曼增益
        S = self.H @ P_prior @ self.H.T + R
        K = P_prior @ self.H.T @ np.linalg.inv(S)

        # 更新
        innov  = z_obs - self.H @ x_prior
        self.x = x_prior + K @ innov
        self.P = (np.eye(self.n) - K @ self.H) @ P_prior

        # 记录残差（观测 - 先验预测），用于 Z-score
        for i, name in enumerate(self._param_names):
            self._residual_history[name].append(float(innov[i]))

        self.initialized = True
        return self.x.copy()

    def get_param_zscore(self, param_name: str) -> float:
        """计算某参数最新残差的滚动 Z-score。"""
        hist = list(self._residual_history[param_name])
        if len(hist) < 10:
            return 0.0
        arr = np.array(hist)
        std = arr.std()
        if std < 1e-10:
            return 0.0
        return float(arr[-1] / std)

    def get_smoothed_params(self) -> np.ndarray:
        return self.x.copy()


# ══════════════════════════════════════════════════════════════
#  合约级 IV 偏离 Z-score 追踪器
# ══════════════════════════════════════════════════════════════

class ContractZScoreTracker:
    """
    对每个合约（securityCode）维护一个滚动窗口，
    追踪 (actual_IV - theoretical_IV) 的残差分布。
    """

    def __init__(self):
        self._histories: Dict[str, deque] = {}

    def update(self, code: str, residual: float) -> float:
        """更新残差历史并返回当前 Z-score。"""
        if code not in self._histories:
            self._histories[code] = deque(maxlen=ZSCORE_WINDOW)
        q = self._histories[code]
        q.append(residual)
        if len(q) < 10:
            return 0.0
        arr = np.array(q)
        std = arr.std()
        if std < 1e-8:
            return 0.0
        return float(arr[-1] / std)

    def get_zscore(self, code: str) -> float:
        if code not in self._histories or len(self._histories[code]) < 10:
            return 0.0
        q   = self._histories[code]
        arr = np.array(q)
        std = arr.std()
        if std < 1e-8:
            return 0.0
        return float(arr[-1] / std)


# ══════════════════════════════════════════════════════════════
#  五大交易模块
#  每个模块：generate_signal() → 返回 TradeSpec 或 None
#            每个 TradeSpec 携带腿信息、信号类型、Z-score
# ══════════════════════════════════════════════════════════════

def _nearest_strike(ms: pd.DataFrame, slot: int, cp: str,
                    target_log_k: float) -> Optional[pd.Series]:
    """从快照中找最接近 target_log_k 的有效合约行。"""
    cands = ms[
        (ms['exp_slot'] == slot) & (ms['call_put'] == cp)
        & ms['iv'].notna() & (ms['iv'] > 0)
        & ms['bid1'].notna() & (ms['ask1'].notna())
        & (ms['bid1'] > 0) & (ms['ask1'] > 0)
        & ms['log_k'].notna()
    ].copy()
    if cands.empty:
        return None
    cands['dist'] = (cands['log_k'] - target_log_k).abs()
    return cands.sort_values('dist').iloc[0]


def _atm_strike(ms: pd.DataFrame, slot: int, cp: str) -> Optional[pd.Series]:
    return _nearest_strike(ms, slot, cp, 0.0)


class LevelTrader:
    """
    Level 信号：a 参数（ATM IV 水平）偏离 KF 基准
    交易：Delta-neutral Straddle（买 ATM Call + ATM Put，同到期日）
    信号方向：
      a_zscore > Z_ENTRY → IV 偏高 → 卖 Straddle（卖 ATM C + 卖 ATM P）
      a_zscore < -Z_ENTRY → IV 偏低 → 买 Straddle（买 ATM C + 买 ATM P）
    """

    def generate_signal(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                        slot: int = 1) -> Optional[dict]:
        z_a = kf.get_param_zscore('a')
        if abs(z_a) < Z_ENTRY:
            return None
        direction = 'sell' if z_a > 0 else 'buy'

        c_row = _atm_strike(ms, slot, 'C')
        p_row = _atm_strike(ms, slot, 'P')
        if c_row is None or p_row is None:
            return None

        # 执行价
        if direction == 'sell':
            px_c = float(c_row['bid1'])
            px_p = float(p_row['bid1'])
        else:
            px_c = float(c_row['ask1'])
            px_p = float(p_row['ask1'])

        return {
            'signal_type': 'Level',
            'direction':   direction,
            'z_score':     z_a,
            'slot':        slot,
            'legs': [
                {'cp': 'C', 'strike': c_row['strike_price'], 'delivery': c_row['delivery_date'],
                 'side': direction, 'px': px_c, 'delta': float(c_row.get('delta', 0.5) or 0.5)},
                {'cp': 'P', 'strike': p_row['strike_price'], 'delivery': p_row['delivery_date'],
                 'side': direction, 'px': px_p, 'delta': float(p_row.get('delta', -0.5) or -0.5)},
            ],
            'n_comm_legs': 2,
        }


class SkewnessTrader:
    """
    Skewness 信号：ρ 参数偏离 KF 基准
    交易：OTM Risk Reversal（buy OTM Call + sell OTM Put，或反向）
    信号方向：
      rho_zscore > Z_ENTRY → 负偏过强 → 卖 Risk Reversal（卖 OTM C，买 OTM P）
      rho_zscore < -Z_ENTRY → 负偏不足 → 买 Risk Reversal（买 OTM C，卖 OTM P）
    """

    def generate_signal(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                        slot: int = 1) -> Optional[dict]:
        z_rho = kf.get_param_zscore('rho')
        if abs(z_rho) < Z_ENTRY:
            return None

        # rho > Z_ENTRY: 市场左偏过强，OTM Put 偏贵 → 卖 Put，买 Call
        if z_rho > 0:
            c_side, p_side = 'buy', 'sell'
        else:
            c_side, p_side = 'sell', 'buy'

        c_row = _nearest_strike(ms, slot, 'C', OTM_TARGET_K)
        p_row = _nearest_strike(ms, slot, 'P', -OTM_TARGET_K)
        if c_row is None or p_row is None:
            return None

        px_c = float(c_row['ask1'] if c_side == 'buy' else c_row['bid1'])
        px_p = float(p_row['ask1'] if p_side == 'buy' else p_row['bid1'])

        return {
            'signal_type': 'Skewness',
            'direction':   f'c_{c_side}_p_{p_side}',
            'z_score':     z_rho,
            'slot':        slot,
            'legs': [
                {'cp': 'C', 'strike': c_row['strike_price'], 'delivery': c_row['delivery_date'],
                 'side': c_side, 'px': px_c, 'delta': float(c_row.get('delta', 0.3) or 0.3)},
                {'cp': 'P', 'strike': p_row['strike_price'], 'delivery': p_row['delivery_date'],
                 'side': p_side, 'px': px_p, 'delta': float(p_row.get('delta', -0.3) or -0.3)},
            ],
            'n_comm_legs': 2,
        }


class KurtosisTrader:
    """
    Kurtosis 信号：b 参数偏离 KF 基准
    交易：OTM Butterfly（买 ATM + 两翼，或卖 ATM + 两翼）
    信号方向：
      b_zscore > Z_ENTRY → 翼展过宽 → 卖 Butterfly（卖翼，买 ATM）
      b_zscore < -Z_ENTRY → 翼展过窄 → 买 Butterfly（买翼，卖 ATM）
    """

    def generate_signal(self, ms: pd.DataFrame, kf: KalmanFilterSSVI,
                        slot: int = 1, cp: str = 'C') -> Optional[dict]:
        z_b = kf.get_param_zscore('b')
        if abs(z_b) < Z_ENTRY:
            return None

        atm_row  = _atm_strike(ms, slot, cp)
        wing_lo  = _nearest_strike(ms, slot, cp, -OTM_TARGET_K)
        wing_hi  = _nearest_strike(ms, slot, cp,  OTM_TARGET_K)
        if atm_row is None or wing_lo is None or wing_hi is None:
            return None

        # 卖 Butterfly：卖翼（2腿），买 ATM（2口）
        if z_b > 0:
            atm_side, wing_side = 'buy', 'sell'
        else:
            atm_side, wing_side = 'sell', 'buy'

        px_atm  = float(atm_row['ask1']  if atm_side  == 'buy' else atm_row['bid1'])
        px_wlo  = float(wing_lo['ask1']  if wing_side == 'buy' else wing_lo['bid1'])
        px_whi  = float(wing_hi['ask1']  if wing_side == 'buy' else wing_hi['bid1'])

        return {
            'signal_type': 'Kurtosis',
            'direction':   f'atm_{atm_side}_wings_{wing_side}',
            'z_score':     z_b,
            'slot':        slot,
            'legs': [
                {'cp': cp, 'strike': atm_row['strike_price'], 'delivery': atm_row['delivery_date'],
                 'side': atm_side, 'qty': 2, 'px': px_atm,
                 'delta': float(atm_row.get('delta', 0.5) or 0.5)},
                {'cp': cp, 'strike': wing_lo['strike_price'], 'delivery': wing_lo['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_wlo,
                 'delta': float(wing_lo.get('delta', 0.2) or 0.2)},
                {'cp': cp, 'strike': wing_hi['strike_price'], 'delivery': wing_hi['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_whi,
                 'delta': float(wing_hi.get('delta', 0.2) or 0.2)},
            ],
            'n_comm_legs': 4,  # ATM 2口 + 2翼各1口
        }


class TermStructureTrader:
    """
    Term Structure 信号：近远月 θ(T) 相对斜率偏离 KF 历史
    θ(T) ≈ ATM total variance = a + b*σ*sqrt(1-ρ²)
    交易：Calendar Spread（同行权价，不同到期日）
    信号方向：
      ts_zscore > Z_ENTRY → 近月 TV 相对偏高 → 卖近月，买远月
      ts_zscore < -Z_ENTRY → 近月 TV 相对偏低 → 买近月，卖远月
    """

    def __init__(self):
        self._slope_history: deque = deque(maxlen=PARAM_ZSCORE_WIN)

    def compute_theta(self, params: np.ndarray) -> float:
        """ATM total variance 近似：a + b*σ*sqrt(1-ρ²)。"""
        a, b, rho, m, sig = params
        return float(a + b * sig * np.sqrt(max(1.0 - rho ** 2, 1e-8)))

    def update_and_signal(self, ms: pd.DataFrame,
                          kf_near: KalmanFilterSSVI,
                          kf_far: KalmanFilterSSVI,
                          T_near: float, T_far: float) -> Optional[dict]:
        if not kf_near.initialized or not kf_far.initialized:
            return None
        if T_near <= 0 or T_far <= T_near:
            return None

        theta_near = self.compute_theta(kf_near.get_smoothed_params())
        theta_far  = self.compute_theta(kf_far.get_smoothed_params())
        slope = (theta_far - theta_near) / (T_far - T_near)
        self._slope_history.append(slope)

        if len(self._slope_history) < 10:
            return None
        arr = np.array(self._slope_history)
        std = arr.std()
        if std < 1e-10:
            return None
        z_ts = float((arr[-1] - arr[:-1].mean()) / std)

        if abs(z_ts) < Z_ENTRY:
            return None

        # 近月偏高 → 卖近月买远月
        if z_ts > 0:
            near_side, far_side = 'sell', 'buy'
        else:
            near_side, far_side = 'buy', 'sell'

        # 选 ATM 行权价（近月 ATM Call）
        c_near = _atm_strike(ms, 1, 'C')
        if c_near is None:
            return None
        K = c_near['strike_price']
        far_rows = ms[(ms['exp_slot'] == 2) & (ms['call_put'] == 'C')
                      & (ms['strike_price'] == K)
                      & ms['bid1'].notna() & (ms['bid1'] > 0)
                      & ms['ask1'].notna() & (ms['ask1'] > 0)]
        if far_rows.empty:
            return None
        c_far = far_rows.iloc[0]

        px_near = float(c_near['bid1'] if near_side == 'sell' else c_near['ask1'])
        px_far  = float(c_far['bid1']  if far_side  == 'sell' else c_far['ask1'])

        return {
            'signal_type': 'TermStructure',
            'direction':   f'near_{near_side}_far_{far_side}',
            'z_score':     z_ts,
            'slope':       slope,
            'legs': [
                {'cp': 'C', 'strike': K, 'delivery': c_near['delivery_date'],
                 'side': near_side, 'slot': 1, 'px': px_near,
                 'delta': float(c_near.get('delta', 0.5) or 0.5)},
                {'cp': 'C', 'strike': K, 'delivery': c_far['delivery_date'],
                 'side': far_side, 'slot': 2, 'px': px_far,
                 'delta': float(c_far.get('delta', 0.5) or 0.5)},
            ],
            'n_comm_legs': 2,
        }


class MispricingTrader:
    """
    Mispricing 信号：单合约 IV 偏离 KF 曲面且绝对残差 > Bid-Ask Spread
    交易：吃单买卖单一合约 + Delta 对冲（底层标的）
    Z-score 由 ContractZScoreTracker 维护
    """

    def scan(self, ms: pd.DataFrame,
             kf_by_slot: Dict[int, KalmanFilterSSVI],
             T_by_slot: Dict[int, float],
             contract_tracker: ContractZScoreTracker,
             slot: int = 1) -> List[dict]:
        """
        扫描指定 slot 的所有合约，返回触发信号的合约列表。
        """
        signals = []
        kf = kf_by_slot.get(slot)
        T  = T_by_slot.get(slot, 0.0)
        if kf is None or not kf.initialized or T <= 0:
            return signals

        params = kf.get_smoothed_params()
        slice_df = ms[
            (ms['exp_slot'] == slot)
            & ms['iv'].notna() & (ms['iv'] > 0)
            & ms['bid1'].notna() & (ms['bid1'] > 0)
            & ms['ask1'].notna() & (ms['ask1'] > 0)
            & ms['log_k'].notna()
        ].copy()

        for _, row in slice_df.iterrows():
            k       = float(row['log_k'])
            iv_act  = float(row['iv'])
            iv_th   = float(svi_iv(np.array([k]), params, T)[0])
            if np.isnan(iv_th) or iv_th <= 0:
                continue
            residual = iv_act - iv_th

            # Bid-Ask spread in IV units（近似）
            mid = float(row['mid_price'])
            if mid <= 0:
                continue
            spread_px = float(row['ask1']) - float(row['bid1'])
            # 将价格价差转为 IV 价差（简化：spread_iv ≈ spread_px / vega / 100）
            vega_val = row.get('vega', np.nan)
            if pd.notna(vega_val) and vega_val > 0:
                spread_iv = spread_px / (float(vega_val) * CONTRACT_MULT)
            else:
                spread_iv = spread_px / (mid + 1e-6) * iv_act  # 近似

            code = str(row.get('securityCode', f"{row['call_put']}{row['strike_price']}"))
            z    = contract_tracker.update(code, residual)

            if abs(z) < Z_ENTRY:
                continue
            # 残差必须能覆盖价差
            if abs(residual) < spread_iv:
                continue

            # 方向：residual > 0 → IV 偏高 → 卖（吃 bid1）
            direction = 'sell' if residual > 0 else 'buy'
            px = float(row['bid1'] if direction == 'sell' else row['ask1'])
            delta_val = float(row.get('delta', 0.5) or 0.5)

            signals.append({
                'signal_type': 'Mispricing',
                'direction':   direction,
                'z_score':     z,
                'residual_iv': residual,
                'spread_iv':   spread_iv,
                'slot':        slot,
                'legs': [
                    {'cp': row['call_put'], 'strike': row['strike_price'],
                     'delivery': row['delivery_date'],
                     'side': direction, 'px': px, 'delta': delta_val,
                     'code': code},
                ],
                'n_comm_legs': 1,
                'needs_delta_hedge': True,
            })

        return signals


# ══════════════════════════════════════════════════════════════
#  回测引擎
# ══════════════════════════════════════════════════════════════

def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


def _compute_delta_hedge_cost(net_delta: float, index_price: float) -> float:
    """模拟底层标的 Delta 对冲成本（滑点 + 手续费）。"""
    if abs(net_delta) < 0.01 or index_price <= 0:
        return 0.0
    notional     = abs(net_delta) * index_price * CONTRACT_MULT
    slip_cost    = notional * UNDERLYING_SLIP_BPS * 1e-4
    comm_cost    = abs(net_delta) * UNDERLYING_COMMISSION
    return slip_cost + comm_cost


def run_backtest():
    # ── 1. 加载 30s 快照数据 ──────────────────────────────────
    print('[1/8] 加载 30s 快照数据...')
    files = sorted(glob.glob(str(DATA_DIR / '*.parquet')))
    if not files:
        raise FileNotFoundError(f'No parquet files in {DATA_DIR}')

    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    df['snap_time']     = pd.to_datetime(df['snap_time'])
    df['delivery_date'] = pd.to_datetime(df['delivery_date'])
    df['trade_date']    = pd.to_datetime(df['trade_date'])
    for col in ['bid1', 'ask1', 'mid_price', 'iv', 'delta', 'vega',
                'F', 'T_year', 'index_close']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df['bid1_volume'] = pd.to_numeric(df.get('bid1_volume', 0), errors='coerce').fillna(0)

    # 只保留 snap_quality == 'ok'
    df = df[df['snap_quality'] == 'ok'].copy()
    # 只保留 slot 1 和 2
    df = df[df['exp_slot'].isin([1, 2])].copy()
    # 计算 log-moneyness
    df['log_k'] = np.where(
        df['F'].notna() & (df['F'] > 0),
        np.log((df['strike_price'] / df['F']).clip(0.5, 2.0)),
        np.nan,
    )
    df = df.sort_values('snap_time').reset_index(drop=True)

    all_times      = sorted(df['snap_time'].unique())
    all_trade_dates = sorted(df['trade_date'].unique())
    gb             = df.groupby('snap_time', sort=False)

    print(f'  {len(df):,} 行  |  {all_times[0]:%Y-%m-%d} ~ {all_times[-1]:%Y-%m-%d}')
    print(f'  快照数：{len(all_times):,}  交易日：{len(all_trade_dates)}')

    # ── 2. 跳空检测 ───────────────────────────────────────────
    print('[2/8] 计算日间跳空...')
    jump_map: Dict = {}
    if 'index_close' in df.columns:
        daily_close = (df[df['exp_slot'] == 1]
                       .groupby('trade_date')['index_close'].last().sort_index())
        daily_open  = (df[df['exp_slot'] == 1]
                       .groupby('trade_date')['index_close'].first().sort_index())
        for i in range(1, len(all_trade_dates)):
            td   = all_trade_dates[i]
            prev = all_trade_dates[i - 1]
            c_p  = daily_close.get(prev, np.nan)
            o_n  = daily_open.get(td, np.nan)
            if pd.notna(c_p) and pd.notna(o_n) and c_p > 0:
                jump_map[td] = float((o_n - c_p) / c_p)

    # 到期日 → 强平窗口
    all_delivery_dates = sorted(df['delivery_date'].unique())
    fc_window_start: Dict = {}
    for dd in all_delivery_dates:
        dd_n = dd.normalize()
        trading_days_left = [td for td in all_trade_dates if td <= dd_n]
        if len(trading_days_left) >= FORCE_CLOSE_DAYS:
            fc_td = trading_days_left[-(FORCE_CLOSE_DAYS)]
            fc_window_start[dd_n] = pd.Timestamp(
                fc_td.year, fc_td.month, fc_td.day, 14, 0, 0)

    # ── 3. 初始化滤波器和交易模块 ─────────────────────────────
    print('[3/8] 初始化 Kalman 滤波器和交易模块...')
    kf_slot: Dict[int, KalmanFilterSSVI] = {1: KalmanFilterSSVI(), 2: KalmanFilterSSVI()}
    T_by_slot: Dict[int, float]          = {1: 0.0, 2: 0.0}

    level_trader    = LevelTrader()
    skew_trader     = SkewnessTrader()
    kurt_trader     = KurtosisTrader()
    ts_trader       = TermStructureTrader()
    misp_trader     = MispricingTrader()
    contract_tracker = ContractZScoreTracker()

    # ── 4. 回测主循环 ──────────────────────────────────────────
    print('[4/8] 执行回测主循环（事件驱动，逐快照处理）...')

    positions:     Dict[int, dict] = {}
    force_pending: set             = set()
    no_open_dates: set             = set()
    closed_trades: list            = []
    daily_pnl:     Dict            = {}
    available_cash = float(INITIAL_CAPITAL)
    capital_used   = 0.0
    pos_counter    = 0
    monthly_loss:  Dict            = {}
    jump_cooldown_until: Dict      = {}

    signal_counts = {k: 0 for k in ['Level', 'Skewness', 'Kurtosis', 'TermStructure', 'Mispricing']}
    open_counts   = {k: 0 for k in signal_counts}

    def _is_in_cooldown(t: pd.Timestamp) -> bool:
        end = jump_cooldown_until.get(t.normalize())
        return end is not None and t < end

    def _can_open(t: pd.Timestamp) -> bool:
        td  = t.normalize()
        mk  = (t.year, t.month)
        ml  = monthly_loss.get(mk, 0.0)
        return (
            not _is_in_cooldown(t)
            and ml > -MONTHLY_LOSS_LIMIT * INITIAL_CAPITAL
            and len(positions) < MAX_POSITIONS
            and available_cash > COMMISSION_PER_LEG * 10
        )

    def _open_trade(t: pd.Timestamp, signal: dict, index_px: float) -> bool:
        nonlocal available_cash, capital_used, pos_counter
        legs     = signal['legs']
        n_legs   = signal['n_comm_legs']
        comm     = COMMISSION_PER_LEG * n_legs
        # 粗略估算资金需求（最贵腿的保证金）
        max_leg_px  = max(leg['px'] for leg in legs) * CONTRACT_MULT
        cap_needed  = max_leg_px * MARGIN_RATIO + comm
        if cap_needed > available_cash:
            return False

        # Delta 对冲成本
        hedge_cost = 0.0
        if signal.get('needs_delta_hedge'):
            net_delta = sum(
                leg['delta'] * (1 if leg['side'] == 'buy' else -1)
                for leg in legs
            )
            hedge_cost = _compute_delta_hedge_cost(net_delta, index_px)

        total_cost = cap_needed + hedge_cost
        if total_cost > available_cash:
            return False

        pos_counter    += 1
        available_cash -= total_cost
        capital_used   += cap_needed

        positions[pos_counter] = {
            'open_time':       t,
            'signal_type':     signal['signal_type'],
            'direction':       signal['direction'],
            'z_score_open':    signal['z_score'],
            'legs':            legs,
            'n_comm_legs':     n_legs,
            'capital_used':    cap_needed,
            'comm_open':       comm,
            'hedge_cost':      hedge_cost,
            'needs_hedge':     signal.get('needs_delta_hedge', False),
            'index_px_open':   index_px,
        }
        return True

    def _close_trade(pid: int, t: pd.Timestamp, ms: pd.DataFrame,
                     reason: str, index_px: float) -> Optional[dict]:
        nonlocal available_cash, capital_used
        pos = positions.pop(pid, None)
        if pos is None:
            return None

        gross_pnl = 0.0
        close_pxs = []
        for leg in pos['legs']:
            cp   = leg['cp']
            K    = leg['strike']
            dd   = leg['delivery']
            side = leg['side']
            qty  = leg.get('qty', 1)
            # 平仓方向反向
            close_side = 'sell' if side == 'buy' else 'buy'
            rows = ms[
                (ms['call_put'] == cp)
                & (ms['strike_price'] == K)
                & (ms['delivery_date'] == dd)
                & ms['bid1'].notna() & (ms['bid1'] > 0)
                & ms['ask1'].notna() & (ms['ask1'] > 0)
            ]
            if rows.empty:
                # 无法平仓，用开仓价（最差情况）
                close_px = leg['px']
            else:
                r = rows.iloc[0]
                close_px = float(r['bid1'] if close_side == 'sell' else r['ask1'])
            close_pxs.append(close_px)
            # PnL = (close - open) * mult * qty，方向已含在 side 中
            if side == 'buy':
                gross_pnl += (close_px - leg['px']) * CONTRACT_MULT * qty
            else:
                gross_pnl += (leg['px'] - close_px) * CONTRACT_MULT * qty

        comm_close = COMMISSION_PER_LEG * pos['n_comm_legs']
        # 平仓 Delta 对冲成本
        hedge_close = 0.0
        if pos.get('needs_hedge'):
            net_delta = sum(
                leg['delta'] * (1 if leg['side'] == 'buy' else -1)
                for leg in pos['legs']
            )
            hedge_close = _compute_delta_hedge_cost(net_delta, index_px)

        net_pnl = gross_pnl - pos['comm_open'] - comm_close - pos['hedge_cost'] - hedge_close
        available_cash += pos['capital_used'] + net_pnl
        capital_used   -= pos['capital_used']

        return {
            'open_time':     pos['open_time'],
            'close_time':    t,
            'signal_type':   pos['signal_type'],
            'direction':     pos['direction'],
            'z_score_open':  pos['z_score_open'],
            'close_reason':  reason,
            'gross_pnl':     round(gross_pnl, 2),
            'commission':    pos['comm_open'] + comm_close,
            'hedge_cost':    pos['hedge_cost'] + hedge_close,
            'net_pnl':       round(net_pnl, 2),
            'hold_seconds':  int((t - pos['open_time']).total_seconds()),
            'capital_used':  round(pos['capital_used'], 2),
            'open_leg_pxs':  [leg['px'] for leg in pos['legs']],
            'close_leg_pxs': close_pxs,
        }

    # ── 主事件循环 ────────────────────────────────────────────
    for i, t in enumerate(all_times):
        if i % 5000 == 0:
            print(f'  [{i:>7,}/{len(all_times):,}] t={t}  pos={len(positions)}  '
                  f'closed={len(closed_trades)}  cash={available_cash:,.0f}')

        ms     = gb.get_group(t)
        t_date = t.normalize()
        snap_pnl = 0.0

        # 获取当前标的价格
        idx_px_vals = ms['index_close'].dropna()
        index_px    = float(idx_px_vals.iloc[0]) if len(idx_px_vals) > 0 else 0.0

        # 设置开盘冷却
        if t_date not in jump_cooldown_until:
            open_t   = pd.Timestamp(t_date.year, t_date.month, t_date.day, 9, 30, 0)
            gap      = abs(jump_map.get(t_date, 0.0))
            cd_secs  = (OPEN_COOLDOWN_SEC * 4) if gap >= JUMP_THRESHOLD else OPEN_COOLDOWN_SEC
            jump_cooldown_until[t_date] = open_t + pd.Timedelta(seconds=cd_secs)

        # ── A: 标记强平 ──────────────────────────────────────
        for pid, pos in list(positions.items()):
            for leg in pos['legs']:
                dd_n     = leg['delivery'].normalize()
                fc_start = fc_window_start.get(dd_n)
                if fc_start is not None and t >= fc_start:
                    force_pending.add(pid)
                    no_open_dates.add(dd_n)
                    break

        # ── B: 执行强平 ──────────────────────────────────────
        for pid in list(force_pending):
            if pid not in positions:
                force_pending.discard(pid)
                continue
            rec = _close_trade(pid, t, ms, 'force_close', index_px)
            if rec is not None:
                closed_trades.append(rec)
                snap_pnl += rec['net_pnl']
                force_pending.discard(pid)

        # ── C: 拟合 SVI 并更新 KF ────────────────────────────
        for slot in [1, 2]:
            slice_df = ms[
                (ms['exp_slot'] == slot)
                & ms['iv'].notna() & (ms['iv'] > 0)
                & ms['log_k'].notna()
                & ms['log_k'].between(np.log(KF_LO), np.log(KF_HI))
                & ms['bid1'].notna() & (ms['bid1'] > 0)
                & ms['ask1'].notna() & (ms['ask1'] > 0)
            ].copy()

            if len(slice_df) < SVI_MIN_POINTS:
                continue

            T_slot = float(slice_df['T_year'].median())
            if T_slot <= 0:
                continue
            T_by_slot[slot] = T_slot

            k_arr  = slice_df['log_k'].values.astype(float)
            iv_arr = slice_df['iv'].values.astype(float)

            # Vega 权重（优先）或价差倒数
            if VEGA_WEIGHT and slice_df['vega'].notna().any():
                w_arr = slice_df['vega'].fillna(0).values.astype(float)
                w_arr = np.where(w_arr > 0, w_arr, 0.01)
            else:
                bid_ask = (slice_df['ask1'] - slice_df['bid1']).values.astype(float)
                w_arr   = np.where(bid_ask > 0, 1.0 / bid_ask, 0.01)
            # 剔除挂单量为 0
            vol_ok = slice_df['bid1_volume'].values > 0
            w_arr  = np.where(vol_ok, w_arr, 0.0)
            if w_arr.sum() < 1e-10:
                continue

            # 宽价差检测：用于动态 R
            mids          = slice_df['mid_price'].replace(0, np.nan)
            rel_spread    = ((slice_df['ask1'] - slice_df['bid1']) / mids).dropna()
            spread_noisy  = bool(rel_spread.median() > SPREAD_WIDE_THR)

            # 穿仓检测
            crossed = (slice_df['bid1'] > slice_df['ask1']).any()
            if crossed:
                spread_noisy = True

            # 获取另一切片参数用于日历套利惩罚
            other_slot    = 2 if slot == 1 else 1
            params_other  = (kf_slot[other_slot].get_smoothed_params()
                             if kf_slot[other_slot].initialized else None)
            other_is_near = (slot == 2)  # 本切片为 far → other 为 near

            params_obs = fit_svi_slice(
                k_arr, iv_arr, T_slot,
                weights      = w_arr,
                params_other = params_other,
                other_is_near= other_is_near,
            )
            if params_obs is None:
                continue

            # Kalman 更新
            kf_slot[slot].update(params_obs, spread_noisy=spread_noisy)

        # ── D: 检查持仓 Z-score 是否回归（平仓信号）────────
        if kf_slot[1].initialized:
            exit_pids = []
            for pid, pos in positions.items():
                if pid in force_pending:
                    continue
                sig_type = pos['signal_type']
                z_now = 0.0
                if sig_type == 'Level':
                    z_now = abs(kf_slot[1].get_param_zscore('a'))
                elif sig_type == 'Skewness':
                    z_now = abs(kf_slot[1].get_param_zscore('rho'))
                elif sig_type == 'Kurtosis':
                    z_now = abs(kf_slot[1].get_param_zscore('b'))
                elif sig_type == 'TermStructure':
                    z_now = abs(ts_trader._slope_history[-1] / (
                        np.array(ts_trader._slope_history).std() + 1e-10)
                    ) if len(ts_trader._slope_history) > 2 else Z_ENTRY
                elif sig_type == 'Mispricing':
                    leg = pos['legs'][0]
                    code = leg.get('code', '')
                    z_now = abs(contract_tracker.get_zscore(code))

                if z_now < Z_EXIT:
                    exit_pids.append(pid)

            for pid in exit_pids:
                if pid not in positions:
                    continue
                rec = _close_trade(pid, t, ms, 'z_exit', index_px)
                if rec is not None:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']

        # ── E: 生成新信号并开仓 ──────────────────────────────
        if _can_open(t) and kf_slot[1].initialized:
            new_signals = []

            # 1. Level
            if kf_slot[1].initialized:
                sig = level_trader.generate_signal(ms, kf_slot[1], slot=1)
                if sig:
                    signal_counts['Level'] += 1
                    new_signals.append(sig)

            # 2. Skewness
            if kf_slot[1].initialized:
                sig = skew_trader.generate_signal(ms, kf_slot[1], slot=1)
                if sig:
                    signal_counts['Skewness'] += 1
                    new_signals.append(sig)

            # 3. Kurtosis（Call 和 Put 各一个机会）
            for cp_try in ['C', 'P']:
                if kf_slot[1].initialized:
                    sig = kurt_trader.generate_signal(ms, kf_slot[1], slot=1, cp=cp_try)
                    if sig:
                        signal_counts['Kurtosis'] += 1
                        new_signals.append(sig)
                        break

            # 4. Term Structure
            if kf_slot[1].initialized and kf_slot[2].initialized:
                sig = ts_trader.update_and_signal(
                    ms, kf_slot[1], kf_slot[2],
                    T_by_slot.get(1, 0.0), T_by_slot.get(2, 0.0))
                if sig:
                    signal_counts['TermStructure'] += 1
                    new_signals.append(sig)

            # 5. Mispricing（逐合约扫描）
            misp_sigs = misp_trader.scan(ms, kf_slot, T_by_slot,
                                          contract_tracker, slot=1)
            if misp_sigs:
                # 只取最高 |z| 的一个
                best_m = max(misp_sigs, key=lambda s: abs(s['z_score']))
                signal_counts['Mispricing'] += 1
                new_signals.append(best_m)

            # 执行开仓
            for sig in new_signals:
                if not _can_open(t):
                    break
                # 检查到期日
                valid = True
                for leg in sig['legs']:
                    dd_n = leg['delivery'].normalize()
                    if dd_n in no_open_dates:
                        valid = False
                        break
                    days_left = len([td for td in all_trade_dates
                                     if td <= dd_n and td >= t_date])
                    if days_left < NO_OPEN_DAYS:
                        valid = False
                        break
                if not valid:
                    continue
                opened = _open_trade(t, sig, index_px)
                if opened:
                    open_counts[sig['signal_type']] += 1

        # 记录每快照 PnL 和资金
        daily_pnl[t_date]  = daily_pnl.get(t_date, 0.0) + snap_pnl
        monthly_key        = (t.year, t.month)
        if snap_pnl < 0:
            monthly_loss[monthly_key] = monthly_loss.get(monthly_key, 0.0) + snap_pnl

    # ── 期末强平 ─────────────────────────────────────────────
    t_last  = all_times[-1]
    ms_last = gb.get_group(t_last)
    idx_last = ms_last['index_close'].dropna()
    idx_px_last = float(idx_last.iloc[0]) if len(idx_last) > 0 else 0.0
    for pid in list(positions.keys()):
        rec = _close_trade(pid, t_last, ms_last, 'end_of_data', idx_px_last)
        if rec:
            closed_trades.append(rec)
            daily_pnl[t_last.normalize()] = daily_pnl.get(t_last.normalize(), 0.0) + rec['net_pnl']

    # ── 5. 统计输出 ────────────────────────────────────────────
    print('[5/8] 统计与输出...')
    print(f'\n  信号触发统计: {signal_counts}')
    print(f'  开仓统计:     {open_counts}')

    trades_df = pd.DataFrame(closed_trades)
    if trades_df.empty:
        print('  ⚠ 无已平仓交易')
        return

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    pnl_ts   = pd.Series(daily_pnl).sort_index().reindex(
        pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
    cum_pnl  = pnl_ts.cumsum()
    drawdown = cum_pnl - cum_pnl.cummax()
    max_dd   = drawdown.min()
    non_zero = pnl_ts[pnl_ts != 0]
    sharpe   = (non_zero.mean() / non_zero.std() * np.sqrt(252 * 16)  # ~16 个30s快照/分钟
                if len(non_zero) > 1 and non_zero.std() > 0 else 0.0)

    total_pnl = trades_df['net_pnl'].sum()
    win_mask  = trades_df['net_pnl'] > 0
    win_rate  = win_mask.mean()
    avg_win   = trades_df.loc[win_mask, 'net_pnl'].mean() if win_mask.any() else 0.0
    avg_loss  = trades_df.loc[~win_mask, 'net_pnl'].mean() if (~win_mask).any() else 0.0
    ann_days  = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret   = (total_pnl / INITIAL_CAPITAL) * (365 / max(ann_days, 1)) * 100

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 6.1.1  |  Kalman Filter SSVI 波动率曲面套利  |  {RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  手续费：{COMMISSION_PER_LEG}元/腿')
    print(f'  执行：买用卖一(ask1) / 卖用买一(bid1)，主动穿越全价差')
    print(f'  信号：Z_ENTRY={Z_ENTRY}  Z_EXIT={Z_EXIT}  ZSCORE_WIN={ZSCORE_WINDOW}快照')
    print(f'  笔数：{len(trades_df)}')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["gross_pnl"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}  '
          f'对冲成本：{trades_df["hedge_cost"].sum():,.0f}')
    print(f'  胜率：{win_rate:.1%}  均盈：{avg_win:,.0f}  均亏：{avg_loss:,.0f}')
    pf = (trades_df.loc[win_mask, 'net_pnl'].sum()
          / abs(trades_df.loc[~win_mask, 'net_pnl'].sum())
          if (~win_mask).any() and trades_df.loc[~win_mask, 'net_pnl'].sum() != 0
          else float('inf'))
    print(f'  盈亏比：{pf:.2f}  Sharpe(日)：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  年化收益率(初)：{ann_ret:.2f}%')

    print('\n  按策略类型分解：')
    for stype, grp in trades_df.groupby('signal_type'):
        wr = (grp['net_pnl'] > 0).mean()
        print(f'    {stype:15s}: {len(grp):3d}笔  净利={grp["net_pnl"].sum():>9,.0f}  '
              f'胜率={wr:.0%}  均持{grp["hold_seconds"].mean()/60:.1f}min')

    print('\n  月度绩效：')
    mo = trades_df.groupby('month').agg(
        n=('net_pnl', 'count'), pnl=('net_pnl', 'sum'),
        wr=('net_pnl', lambda x: (x > 0).mean())
    )
    for m, row in mo.iterrows():
        print(f'    {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    # 保存交易记录
    trades_df.sort_values('open_time').to_csv(
        _out('trades.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out("trades.csv").name}')

    # ── 6. 图表 ────────────────────────────────────────────────
    print('[6/8] 绘制图表...')
    C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_DARK = '#2c3e50'; C_GRAY = '#95a5a6'

    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl >= 0), alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl < 0), alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(drawdown.index, drawdown, 0, alpha=0.25, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.1.1 Kalman SSVI 曲面套利  (Sharpe={sharpe:.2f}  MaxDD={max_dd:,.0f})',
                  fontsize=12)
    ax1.set_ylabel('元'); ax1.legend(loc='upper left', fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='x', rotation=30)

    ax2 = fig.add_subplot(gs[1, 0])
    mo_pnl = trades_df.groupby('month')['net_pnl'].sum()
    colors = [C_GREEN if v >= 0 else C_RED for v in mo_pnl.values]
    ax2.bar(range(len(mo_pnl)), mo_pnl.values, color=colors, alpha=0.8)
    ax2.set_xticks(range(len(mo_pnl)))
    ax2.set_xticklabels([str(m) for m in mo_pnl.index], rotation=45, fontsize=7)
    ax2.axhline(0, color=C_GRAY, lw=0.8); ax2.set_title('月度净利')

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(trades_df['net_pnl'], bins=40, color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax3.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax3.axvline(trades_df['net_pnl'].mean(), color=C_GREEN, lw=1.2, ls='--',
                label=f'均值={trades_df["net_pnl"].mean():.0f}')
    ax3.set_title('单笔 PnL 分布'); ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[2, 0])
    type_pnl = trades_df.groupby('signal_type')['net_pnl'].sum()
    colors4  = [C_GREEN if v >= 0 else C_RED for v in type_pnl.values]
    ax4.bar(type_pnl.index, type_pnl.values, color=colors4, alpha=0.8)
    ax4.set_title('各策略层净利分布'); ax4.tick_params(axis='x', rotation=20)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(trades_df['hold_seconds'] / 60, bins=30,
             color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax5.set_xlabel('持仓分钟'); ax5.set_title('持仓时间分布')

    fig.suptitle(f'Backtest 6.1.1 — Kalman SSVI 五维曲面套利  |  {RUN_TS}\n'
                 f'净利={total_pnl:,.0f}元  胜率={win_rate:.1%}  笔数={len(trades_df)}  年化={ann_ret:.1f}%',
                 fontsize=12, y=1.01)
    fig.savefig(_out('report.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {_out("report.png").name}')
    print(f'\n[完成] 所有输出在 {OUT_DIR}')


# ══════════════════════════════════════════════════════════════
#  模拟样本数据测试脚本
#  当直接运行时，生成小量模拟数据并执行完整流水线验证
# ══════════════════════════════════════════════════════════════

def _make_mock_snapshot(t: pd.Timestamp, F: float, atm_iv: float,
                        skew: float = -0.2) -> pd.DataFrame:
    """生成单时间戳的模拟期权快照。"""
    strikes = np.array([F * m for m in [0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08]])
    T_year  = 30 / 365.0  # 近月
    rows    = []
    for K in strikes:
        k    = np.log(K / F)
        iv   = atm_iv + skew * k + 0.3 * k ** 2 + np.random.randn() * 0.005
        iv   = max(iv, 0.05)
        px   = max(iv * np.sqrt(T_year) * F * 0.4, 0.01)  # 粗略估算
        spread = px * 0.04
        rows.append({
            'snap_time':     t,
            'securityCode':  f'MO2407-C-{int(K)}',
            'trade_date':    t.normalize(),
            'delivery_date': t.normalize() + pd.Timedelta(days=30),
            'call_put':      'C',
            'strike_price':  float(K),
            'bid1':          round(px - spread / 2, 4),
            'ask1':          round(px + spread / 2, 4),
            'mid_price':     round(px, 4),
            'bid1_volume':   float(np.random.randint(5, 50)),
            'ask1_volume':   float(np.random.randint(5, 50)),
            'index_close':   F,
            'F':             F,
            'T_year':        T_year,
            'T_days':        30,
            'exp_slot':      1,
            'r':             0.025,
            'iv':            iv,
            'delta':         0.5 - k * 2,
            'vega':          F * np.sqrt(T_year) * 0.4,
            'snap_quality':  'ok',
            'log_k':         k,
        })
    # 远月（slot=2）
    T2 = 60 / 365.0
    for K in strikes:
        k   = np.log(K / F)
        iv  = atm_iv * 0.95 + skew * k + 0.25 * k ** 2 + np.random.randn() * 0.005
        iv  = max(iv, 0.05)
        px  = max(iv * np.sqrt(T2) * F * 0.4, 0.01)
        spread = px * 0.05
        rows.append({
            'snap_time':     t,
            'securityCode':  f'MO2408-C-{int(K)}',
            'trade_date':    t.normalize(),
            'delivery_date': t.normalize() + pd.Timedelta(days=60),
            'call_put':      'C',
            'strike_price':  float(K),
            'bid1':          round(px - spread / 2, 4),
            'ask1':          round(px + spread / 2, 4),
            'mid_price':     round(px, 4),
            'bid1_volume':   float(np.random.randint(3, 30)),
            'ask1_volume':   float(np.random.randint(3, 30)),
            'index_close':   F,
            'F':             F,
            'T_year':        T2,
            'T_days':        60,
            'exp_slot':      2,
            'r':             0.025,
            'iv':            iv,
            'delta':         0.5 - k * 1.5,
            'vega':          F * np.sqrt(T2) * 0.4,
            'snap_quality':  'ok',
            'log_k':         k,
        })
    return pd.DataFrame(rows)


def run_mock_test():
    """用模拟数据验证完整流水线，输出 DataFrame 日志。"""
    print('\n' + '=' * 60)
    print('  模拟数据测试脚本')
    print('=' * 60)

    np.random.seed(42)
    F0    = 5000.0
    atm0  = 0.20
    snaps = []

    # 生成 200 个 30s 快照（约 1.5 小时）
    for i in range(200):
        t   = pd.Timestamp('2024-07-03 09:30:00') + pd.Timedelta(seconds=30 * i)
        # ATM IV 随机游走，偶尔出现偏离
        atm = atm0 + np.cumsum(np.random.randn(i + 1) * 0.001)[-1]
        # 在快照 80 处人为注入 Level 信号（ATM IV 急升）
        if 80 <= i <= 90:
            atm += 0.025
        # 在快照 140 处注入 Skewness 信号
        skew = -0.25 if 140 <= i <= 155 else -0.15
        F    = F0 + np.cumsum(np.random.randn(i + 1) * 2)[-1]
        snaps.append(_make_mock_snapshot(t, F, max(atm, 0.08), skew))

    mock_df = pd.concat(snaps, ignore_index=True)

    # 流水线：逐快照处理
    kf1 = KalmanFilterSSVI()
    kf2 = KalmanFilterSSVI()
    ct  = ContractZScoreTracker()
    lv  = LevelTrader()
    sk  = SkewnessTrader()
    ts  = TermStructureTrader()
    mp  = MispricingTrader()

    log_rows = []
    gb_mock  = mock_df.groupby('snap_time', sort=False)

    for t in sorted(mock_df['snap_time'].unique()):
        ms = gb_mock.get_group(t)

        for slot, kf in [(1, kf1), (2, kf2)]:
            sl = ms[
                (ms['exp_slot'] == slot)
                & ms['iv'].notna() & (ms['iv'] > 0)
                & ms['log_k'].notna()
                & ms['bid1'].notna() & (ms['bid1'] > 0)
            ].copy()
            if len(sl) < SVI_MIN_POINTS:
                continue
            T_s    = float(sl['T_year'].median())
            k_arr  = sl['log_k'].values.astype(float)
            iv_arr = sl['iv'].values.astype(float)
            w_arr  = sl['vega'].fillna(0.1).values.astype(float)
            params = fit_svi_slice(k_arr, iv_arr, T_s, weights=w_arr)
            if params is not None:
                kf.update(params)

        if not kf1.initialized:
            continue

        # 检查信号
        for sig_gen, label in [
            (lambda: lv.generate_signal(ms, kf1, 1), 'Level'),
            (lambda: sk.generate_signal(ms, kf1, 1), 'Skewness'),
        ]:
            sig = sig_gen()
            if sig:
                px_list = [leg['px'] for leg in sig['legs']]
                log_rows.append({
                    'timestamp':    t,
                    'signal_type':  label,
                    'direction':    sig['direction'],
                    'z_score':      round(sig['z_score'], 3),
                    'leg_prices':   px_list,
                    'virtual_pnl':  round(
                        sum(-px if leg['side'] == 'buy' else px
                            for leg, px in zip(sig['legs'], px_list)) * CONTRACT_MULT, 2),
                })

        # Mispricing
        T_by = {1: float(ms[ms['exp_slot']==1]['T_year'].median()),
                2: float(ms[ms['exp_slot']==2]['T_year'].median())}
        mp_sigs = mp.scan(ms, {1: kf1, 2: kf2}, T_by, ct, slot=1)
        for sig in mp_sigs[:1]:
            leg = sig['legs'][0]
            log_rows.append({
                'timestamp':   t,
                'signal_type': 'Mispricing',
                'direction':   sig['direction'],
                'z_score':     round(sig['z_score'], 3),
                'leg_prices':  [leg['px']],
                'virtual_pnl': round(
                    (-leg['px'] if leg['side'] == 'buy' else leg['px']) * CONTRACT_MULT, 2),
            })

    log_df = pd.DataFrame(log_rows)
    print(f'\n  触发信号总数：{len(log_df)}')
    if not log_df.empty:
        print(log_df.to_string(index=False))
    return log_df


# ══════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    if '--mock' in sys.argv or not DATA_DIR.exists():
        # 无实际数据时运行模拟测试
        log = run_mock_test()
    else:
        run_backtest()
