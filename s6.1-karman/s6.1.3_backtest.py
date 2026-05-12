#!/usr/bin/env python3
"""
Backtest 6.1.4 — KF-SSVI 波动率曲面套利（Bug修正版）
================================================================
在 6.1.3 基础上修复六项错误：

[Fix-A] Bug2 修复：平仓查找使用未过滤的全量快照（ms_full）
  - 原问题：ms 经 moneyness 过滤，合约移出区间后平仓记录开仓价，
    亏损隐形，回测虚假乐观。
  - 修正：维护 gb_day_full（不含 moneyness 过滤）供 _close_trade 使用。

[Fix-B] Bug3 修复：SVI 拟合区间扩大到 [0.90, 1.10]
  - 原问题：只用 [0.95,1.05] 拟合导致 SVI 5 参数识别性崩溃，
    尤其 m/rho/sig 在极窄区间无法区分。
  - 修正：拟合用 FIT_MONEYNESS_LO/HI=[0.90,1.10]；
          交易执行仍限定 TRADE_MONEYNESS_LO/HI=[0.95,1.05]。

[Fix-C] Bug4 修复：TermStructure 开仓方向反转
  - 原问题：z_ts>0（远月theta偏高）时应卖远买近，代码却卖近买远。
  - 修正：z_ts>0 → near_side='buy', far_side='sell'（卖贵的远月）。

[Fix-D] Bug5 修复：Kurtosis 翅膀与 ATM 重合时返回 None
  - 原问题：strike 间距粗糙时三腿可能是同一合约，退化为单腿 qty=4。
  - 修正：检查 atm/wlo/whi 行权价两两不同，否则放弃。

[Fix-E] Bug1 缓解：Mispricing 增加组合净 Delta 暴露上限
  - 原问题：单腿 Mispricing delta≈±0.3~0.5，大量同向信号堆积成方向押注。
  - 修正：统计全组合净 delta，超过 NET_DELTA_CAP 时禁止新 Mispricing 开仓。

[Fix-F] TermStructure 斜率 Z-score 计算修正
  - 原问题：std 包含当前点，均值却排除当前点，统计不一致。
  - 修正：均值和 std 均用 arr[:-1]（历史）计算，当前点只用于计算偏差。

保留 6.1.3 的所有其他修正：
  - 直接使用预计算 iv/delta/vega；delta NaN 直接跳过；
  - 只交易 K/F∈[0.95,1.05]；去掉 AR1 过滤；
  - 组合 spread 整体止损；去掉期权 delta 对冲腿。
================================================================
"""

from __future__ import annotations

import pickle
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import norm as sp_norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  全局配置
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'output' / 'option_snapshots'
RUN_TS   = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR  = BASE_DIR / f'run614_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

# ── 模式切换 ──────────────────────────────────────────────────
RESEARCH_MODE = True
FREQ_MODE     = '1min'   # '1min' 或 '5min'

# ── 采样与拟合 ────────────────────────────────────────────────
T_MAX_SEC       = 60 if FREQ_MODE == '1min' else 300
DELTA_F_TRIGGER = 0.0015
SVI_MIN_POINTS  = 5
EPSILON_SKIP    = 1e-4

# [Fix-B] 拟合区间 vs 交易区间分离
FIT_MONEYNESS_LO   = 0.90   # SVI 拟合用更宽的区间，保证参数可识别
FIT_MONEYNESS_HI   = 1.10
TRADE_MONEYNESS_LO = 0.95   # 交易执行只选流动性好的近平值合约
TRADE_MONEYNESS_HI = 1.05

BUTTERFLY_LAMBDA = 40.0
CALENDAR_LAMBDA  = 25.0
SPREAD_WIDE_THR  = 0.10

# ── 卡尔曼滤波 ────────────────────────────────────────────────
KF_Q_DIAG_BASE    = np.array([1e-5, 1e-6, 5e-6, 1e-6, 1e-6])
KF_Q_5MIN_SCALE   = 5.0
KF_Q_JUMP_SCALE   = 5.0
KF_R_BASE_DIAG    = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
KF_R_NOISY        = 10.0
ADAPTIVE_Q_CONSEC = 3
KF_STATE_FILE     = OUT_DIR / 'kf_state.pkl'

# ── 信号 ──────────────────────────────────────────────────────
Z_BASE       = 2.0
Z_EXIT       = 0.1       # 从0.3调高，给均值回归更多时间？？？
PARAM_WIN    = 30
TS_SLOPE_WIN = 20
MISP_Z_WIN   = 60
VIX_RANK_WIN = 60
OTM_TARGET_K = 0.05

# ── 执行 ──────────────────────────────────────────────────────
COMMISSION_PER_LEG    = 15
CONTRACT_MULT         = 100
INITIAL_CAPITAL       = 2_000_000
MARGIN_RATIO          = 0.5
MAX_POSITIONS         = 40
N_MAX_PER_CONTRACT    = 3 if not RESEARCH_MODE else int(1e9)
MONTHLY_LOSS_LIMIT    = 0.15
NO_OPEN_DAYS          = 6
FORCE_CLOSE_DAYS      = 5
SPREAD_STOP_LOSS_FRAC = 0.05

# [Fix-E] 组合净 Delta 上限（Mispricing 单腿堆积的方向性限制）
NET_DELTA_CAP = 5.0   # 全组合净 delta 绝对值超过此值时停止新增 Mispricing

JUMP_COOLDOWN_STRONG  = 20 * 60
JUMP_COOLDOWN_WEAK    = 10 * 60
JUMP_THRESHOLD_STRONG = 0.02
JUMP_THRESHOLD_WEAK   = 0.01
MIN_T_BUTTERFLY       = 15 / 365

_KF_Q_DIAG = KF_Q_DIAG_BASE * (KF_Q_5MIN_SCALE if FREQ_MODE == '5min' else 1.0)


# ══════════════════════════════════════════════════════════════
#  BS 解析公式（仅供 SVI 理论 IV 计算使用，开仓用预计算字段）
# ══════════════════════════════════════════════════════════════

def _d1d2(F: float, K: float, T: float, r: float, sigma: float):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / sq
    return d1, d1 - sq


def bs_price(F, K, T, r, sigma, cp):
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1, d2 = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        return disc * (F * ndtr(d1) - K * ndtr(d2))
    return disc * (K * ndtr(-d2) - F * ndtr(-d1))


def bs_delta(F, K, T, r, sigma, cp):
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return float('nan')
    d1, _ = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        return float(disc * ndtr(d1))
    return float(disc * (ndtr(d1) - 1.0))


# ══════════════════════════════════════════════════════════════
#  SVI：L-BFGS-B + 解析 Jacobian
# ══════════════════════════════════════════════════════════════

def svi_w(k: np.ndarray, p: np.ndarray) -> np.ndarray:
    a, b, rho, m, sig = p
    dk = k - m
    return a + b * (rho * dk + np.sqrt(dk ** 2 + sig ** 2))


def svi_iv_arr(k: np.ndarray, p: np.ndarray, T: float) -> np.ndarray:
    w = np.maximum(svi_w(k, p), 1e-10)
    return np.sqrt(w / T)


def _svi_residual_grad(k, p, w_obs, weights):
    a, b, rho, m, sig = p
    dk  = k - m
    sq  = np.sqrt(dk ** 2 + sig ** 2)
    w_p = a + b * (rho * dk + sq)
    r   = w_p - w_obs
    f   = 2.0 * weights * r
    grad = np.array([
        np.dot(f, np.ones_like(k)),
        np.dot(f, rho * dk + sq),
        np.dot(f, b * dk),
        np.dot(f, b * (-rho - dk / sq)),
        np.dot(f, b * sig / sq),
    ])
    return float(np.dot(weights, r ** 2)), grad


def _butterfly_penalty_val(k_grid, p):
    a, b, rho, m, sig = p
    dk  = k_grid - m
    sq  = np.sqrt(dk ** 2 + sig ** 2)
    w_  = np.maximum(a + b * (rho * dk + sq), 1e-10)
    wp  = b * (rho + dk / sq)
    wpp = b * sig ** 2 / (sq ** 3)
    g   = (1.0 - k_grid * wp / (2.0 * w_)) ** 2 \
          - (wp ** 2 / 4.0) * (1.0 / w_ + 0.25) \
          + wpp / 2.0
    return float(np.sum(np.maximum(-g, 0.0) ** 2))


def _calendar_penalty_val(k_grid, p_near, p_far):
    return float(np.sum(np.maximum(svi_w(k_grid, p_near) - svi_w(k_grid, p_far), 0.0) ** 2))


def _check_valid(p):
    a, b, rho, m, sig = p
    return (b > 1e-5 and -0.999 < rho < 0.999 and sig > 1e-5
            and 0.0 <= a < 5.0 and b < 5.0 and abs(m) < 2.0 and sig < 2.0)


def fit_svi_lbfgsb(k: np.ndarray, iv_obs: np.ndarray, T: float,
                   weights=None, x0_hot=None, k_grid=None,
                   params_other=None, other_is_near=True):
    if len(k) < SVI_MIN_POINTS or T <= 0:
        return None
    w_obs = (iv_obs ** 2 * T).astype(np.float64)
    if np.any(w_obs <= 0):
        return None
    if weights is None:
        weights = np.ones(len(k), dtype=np.float64)
    else:
        weights = weights.astype(np.float64)
    weights /= weights.sum() + 1e-12
    if k_grid is None:
        k_grid = np.linspace(k.min() - 0.05, k.max() + 0.05, 30)
    bounds = [(0.0, 4.9), (1e-5, 4.9), (-0.999, 0.999), (-1.9, 1.9), (1e-5, 1.9)]

    def obj_jac(p):
        if not _check_valid(p):
            return 1e10, np.zeros(5)
        loss_main, grad_main = _svi_residual_grad(k, p, w_obs, weights)
        bp = BUTTERFLY_LAMBDA * _butterfly_penalty_val(k_grid, p)
        cp = 0.0
        if params_other is not None:
            if other_is_near:
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, params_other, p)
            else:
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, p, params_other)
        pen = bp + cp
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

    starts = []
    if x0_hot is not None and _check_valid(x0_hot):
        starts.append(x0_hot.copy())
    starts.append(np.array([0.03, 0.2, -0.2, 0.0, 0.1]))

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


# ══════════════════════════════════════════════════════════════
#  卡尔曼滤波器
# ══════════════════════════════════════════════════════════════

class KalmanFilterSSVI:
    def __init__(self, Q_diag=_KF_Q_DIAG, R_diag=KF_R_BASE_DIAG,
                 param_win=PARAM_WIN):
        n = 5
        self.n = n
        self.x = np.array([0.04, 0.20, -0.20, 0.0, 0.10])
        self.P = np.diag(R_diag * 100.0)
        self._Q_base = np.diag(Q_diag.copy())
        self.Q       = self._Q_base.copy()
        self.R_base  = np.diag(R_diag)
        self.F = np.eye(n)
        self.H = np.eye(n)
        self.initialized = False
        self._innov_history: deque = deque(maxlen=ADAPTIVE_Q_CONSEC + 2)
        self._innov_std = np.ones(n) * 0.01
        self._q_boosted = False
        self._param_names = ['a', 'b', 'rho', 'm', 'sig']
        self._residuals: Dict[str, deque] = {
            nm: deque(maxlen=param_win) for nm in self._param_names}

    def update(self, z_obs: np.ndarray, spread_noisy: bool = False) -> np.ndarray:
        x_p = self.F @ self.x
        P_p = self.F @ self.P @ self.F.T + self.Q
        R   = self.R_base * (KF_R_NOISY if spread_noisy else 1.0)
        S   = self.H @ P_p @ self.H.T + R
        K   = P_p @ self.H.T @ np.linalg.inv(S)
        innov  = z_obs - self.H @ x_p
        self.x = x_p + K @ innov
        self.P = (np.eye(self.n) - K @ self.H) @ P_p
        for i, nm in enumerate(self._param_names):
            self._residuals[nm].append(float(innov[i]))
        innov_norm = float(np.linalg.norm(innov))
        self._innov_history.append(innov_norm)
        if len(self._innov_history) >= ADAPTIVE_Q_CONSEC:
            recent = list(self._innov_history)[-ADAPTIVE_Q_CONSEC:]
            threshold = 3.0 * (self._innov_std.mean() + 1e-8)
            if all(v > threshold for v in recent):
                if not self._q_boosted:
                    self.Q = self._Q_base * KF_Q_JUMP_SCALE
                    self._q_boosted = True
            else:
                if self._q_boosted:
                    self.Q = self._Q_base.copy()
                    self._q_boosted = False
        self._innov_std = 0.95 * self._innov_std + 0.05 * np.abs(innov)
        self.initialized = True
        return self.x.copy()

    def get_param_zscore(self, param_name: str) -> float:
        hist = list(self._residuals[param_name])
        if len(hist) < 5:
            return 0.0
        arr = np.array(hist, dtype=np.float64)
        std = arr.std()
        return float(arr[-1] / std) if std > 1e-10 else 0.0

    def get_smoothed_params(self) -> np.ndarray:
        return self.x.copy()

    def to_dict(self) -> dict:
        return {
            'x': self.x.copy(), 'P': self.P.copy(),
            'Q': self.Q.copy(), '_Q_base': self._Q_base.copy(),
            '_innov_std': self._innov_std.copy(),
            '_q_boosted': self._q_boosted,
            'initialized': self.initialized,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'KalmanFilterSSVI':
        obj = cls()
        obj.x = d['x'].copy(); obj.P = d['P'].copy()
        obj.Q = d['Q'].copy(); obj._Q_base = d['_Q_base'].copy()
        obj._innov_std = d['_innov_std'].copy()
        obj._q_boosted = d['_q_boosted']
        obj.initialized = d['initialized']
        return obj


# ══════════════════════════════════════════════════════════════
#  自适应采样器
# ══════════════════════════════════════════════════════════════

class AdaptiveSampler:
    def __init__(self):
        self._last_trigger_t: Optional[pd.Timestamp] = None
        self._last_F: float = 0.0

    def check(self, t: pd.Timestamp, F: float,
              bid1_arr: np.ndarray, ask1_arr: np.ndarray) -> Tuple[bool, bool]:
        crossed = bool(np.any(bid1_arr > ask1_arr))
        if crossed:
            self._last_trigger_t = t
            self._last_F = F
            return False, True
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


# ══════════════════════════════════════════════════════════════
#  VIX 分位数追踪器
# ══════════════════════════════════════════════════════════════

class VIXPercentileTracker:
    def __init__(self, window: int = VIX_RANK_WIN):
        self._daily_atm: deque = deque(maxlen=window)

    def update_daily(self, atm_iv: float):
        self._daily_atm.append(atm_iv)

    def adaptive_z(self, current_iv: float) -> float:
        if len(self._daily_atm) < 5:
            return Z_BASE
        arr  = np.array(self._daily_atm)
        rank = float(np.mean(arr <= current_iv))
        return Z_BASE * (1.0 + 0.5 * rank)


# ══════════════════════════════════════════════════════════════
#  合约 Z-score 追踪器
# ══════════════════════════════════════════════════════════════

class ContractZScoreTracker:
    def __init__(self, window: int = MISP_Z_WIN):
        self._w = window
        self._h: Dict[str, deque] = {}

    def update(self, code: str, residual: float) -> float:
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
        q = self._h.get(code)
        if not q or len(q) < 8:
            return 0.0
        arr = np.array(q)
        std = arr.std()
        return float(arr[-1] / std) if std > 1e-8 else 0.0


# ══════════════════════════════════════════════════════════════
#  数据筛选辅助函数
#  注意：_get_valid 使用交易区间 [0.95,1.05]
#       SVI 拟合在主循环中单独使用拟合区间 [0.90,1.10]
# ══════════════════════════════════════════════════════════════

def _get_valid_trade(ms: pd.DataFrame, slot: int, cp: str) -> pd.DataFrame:
    """交易执行用：只取 K/F∈[0.95,1.05] 且 delta/iv 不为 NaN 的有效行。"""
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
    cands = _get_valid_trade(ms, slot, cp)
    if cands.empty:
        return None
    cands = cands.copy()
    cands['_d'] = (cands['log_k'] - target_k).abs()
    return cands.sort_values('_d').iloc[0]


# ══════════════════════════════════════════════════════════════
#  五大交易策略模块
# ══════════════════════════════════════════════════════════════

class LevelTrader:
    """水平面套利（a 参数）→ ATM 跨式，净 delta ≈ 0。"""

    def generate(self, ms, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_a = kf.get_param_zscore('a')
        if abs(z_a) < adaptive_z:
            return None
        direction = 'sell' if z_a > 0 else 'buy'
        c = _nearest_k_trade(ms, slot, 'C', 0.0)
        p = _nearest_k_trade(ms, slot, 'P', 0.0)
        if c is None or p is None:
            return None
        px_c = float(c['bid1'] if direction == 'sell' else c['ask1'])
        px_p = float(p['bid1'] if direction == 'sell' else p['ask1'])
        return {
            'signal_type': 'Level', 'direction': direction,
            'z_score': z_a, 'slot': slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_c, 'delta': float(c['delta']),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_p, 'delta': float(p['delta']),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }


class SkewnessTrader:
    """偏度套利（rho 参数）→ Risk Reversal，净 delta 部分对消。"""

    def generate(self, ms, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_rho = kf.get_param_zscore('rho')
        if abs(z_rho) < adaptive_z:
            return None
        c_side = 'buy'  if z_rho > 0 else 'sell'
        p_side = 'sell' if z_rho > 0 else 'buy'
        c = _nearest_k_trade(ms, slot, 'C',  OTM_TARGET_K)
        p = _nearest_k_trade(ms, slot, 'P', -OTM_TARGET_K)
        if c is None or p is None:
            return None
        px_c = float(c['ask1'] if c_side == 'buy' else c['bid1'])
        px_p = float(p['ask1'] if p_side == 'buy' else p['bid1'])
        return {
            'signal_type': 'Skewness', 'direction': f'c_{c_side}_p_{p_side}',
            'z_score': z_rho, 'slot': slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': c_side, 'qty': 1, 'px': px_c, 'delta': float(c['delta']),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': p_side, 'qty': 1, 'px': px_p, 'delta': float(p['delta']),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }


class KurtosisTrader:
    """峰度套利（b 参数）→ 蝶式，净 delta ≈ 0。[Fix-D] 翅膀重合时返回 None。"""

    def generate(self, ms, kf: KalmanFilterSSVI,
                 adaptive_z: float, slot: int = 1,
                 cp: str = 'C', T_year: float = 1.0) -> Optional[dict]:
        if FREQ_MODE == '5min' and T_year < MIN_T_BUTTERFLY:
            return None
        z_b = kf.get_param_zscore('b')
        if abs(z_b) < adaptive_z:
            return None
        atm_side  = 'buy'  if z_b > 0 else 'sell'
        wing_side = 'sell' if z_b > 0 else 'buy'
        atm = _nearest_k_trade(ms, slot, cp, 0.0)
        wlo = _nearest_k_trade(ms, slot, cp, -OTM_TARGET_K)
        whi = _nearest_k_trade(ms, slot, cp,  OTM_TARGET_K)
        if atm is None or wlo is None or whi is None:
            return None
        # [Fix-D] 检查三腿不重合（strike 两两不同）
        strikes = {float(atm['strike_price']),
                   float(wlo['strike_price']),
                   float(whi['strike_price'])}
        if len(strikes) < 3:
            return None
        px_atm = float(atm['ask1'] if atm_side  == 'buy' else atm['bid1'])
        px_wlo = float(wlo['ask1'] if wing_side == 'buy' else wlo['bid1'])
        px_whi = float(whi['ask1'] if wing_side == 'buy' else whi['bid1'])
        return {
            'signal_type': 'Kurtosis', 'direction': f'atm_{atm_side}_w_{wing_side}',
            'z_score': z_b, 'slot': slot,
            'legs': [
                {'cp': cp, 'strike': atm['strike_price'], 'delivery': atm['delivery_date'],
                 'side': atm_side, 'qty': 2, 'px': px_atm, 'delta': float(atm['delta']),
                 'code': str(atm.get('securityCode', ''))},
                {'cp': cp, 'strike': wlo['strike_price'], 'delivery': wlo['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_wlo, 'delta': float(wlo['delta']),
                 'code': str(wlo.get('securityCode', ''))},
                {'cp': cp, 'strike': whi['strike_price'], 'delivery': whi['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_whi, 'delta': float(whi['delta']),
                 'code': str(whi.get('securityCode', ''))},
            ],
            'n_comm_legs': 4,
        }


class TermStructureTrader:
    """
    期限结构套利（日历价差）。净 delta ≈ 0。
    [Fix-C] 方向修正：z_ts>0（远月偏贵）→ 卖远买近。
    [Fix-F] Z-score 用 arr[:-1] 计算均值和 std，当前点不污染统计量。
    """

    def __init__(self, window: int = TS_SLOPE_WIN):
        self._slopes: deque = deque(maxlen=window)

    def _theta(self, p: np.ndarray) -> float:
        a, b, rho, m, sig = p
        return float(a + b * sig * np.sqrt(max(1.0 - rho ** 2, 1e-8)))

    def update_and_signal(self, ms, kf1: KalmanFilterSSVI, kf2: KalmanFilterSSVI,
                          T1: float, T2: float,
                          adaptive_z: float) -> Optional[dict]:
        if not kf1.initialized or not kf2.initialized:
            return None
        if T1 <= 0 or T2 <= T1:
            return None
        slope = (self._theta(kf2.get_smoothed_params()) -
                 self._theta(kf1.get_smoothed_params())) / (T2 - T1)
        self._slopes.append(slope)
        if len(self._slopes) < 5:
            return None
        arr = np.array(self._slopes)
        # [Fix-F] 历史统计量不包含当前点
        hist = arr[:-1]
        hist_std = hist.std()
        if hist_std < 1e-10:
            return None
        z_ts = float((arr[-1] - hist.mean()) / hist_std)
        if abs(z_ts) < adaptive_z:
            return None

        # [Fix-C] 方向修正：z_ts>0 → 远月偏贵 → 卖远买近
        near_side = 'buy'  if z_ts > 0 else 'sell'
        far_side  = 'sell' if z_ts > 0 else 'buy'

        c1 = _nearest_k_trade(ms, 1, 'C', 0.0)
        if c1 is None:
            return None
        K = c1['strike_price']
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
            'direction': f'near_{near_side}_far_{far_side}',
            'z_score': z_ts, 'slope': slope,
            'legs': [
                {'cp': 'C', 'strike': K, 'delivery': c1['delivery_date'],
                 'side': near_side, 'qty': 1, 'px': px1, 'slot': 1,
                 'delta': float(c1['delta']),
                 'code': str(c1.get('securityCode', ''))},
                {'cp': 'C', 'strike': K, 'delivery': c2['delivery_date'],
                 'side': far_side,  'qty': 1, 'px': px2, 'slot': 2,
                 'delta': float(c2['delta']),
                 'code': str(c2.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }

    def current_zscore(self) -> float:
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
    单点 Mispricing 套利。
    [Fix-E] 开仓前检查组合净 delta 是否超过 NET_DELTA_CAP，防止方向押注积累。
    """

    def __init__(self, contract_tracker: ContractZScoreTracker):
        self._ct = contract_tracker
        self._open_count: Dict[str, int] = {}

    def notify_open(self, code: str):
        self._open_count[code] = self._open_count.get(code, 0) + 1

    def notify_close(self, code: str):
        self._open_count[code] = max(0, self._open_count.get(code, 0) - 1)

    def scan(self, ms, kf_by_slot: Dict[int, KalmanFilterSSVI],
             T_by_slot: Dict[int, float],
             adaptive_z: float, slot: int = 1,
             current_net_delta: float = 0.0) -> List[dict]:
        kf = kf_by_slot.get(slot)
        T  = T_by_slot.get(slot, 0.0)
        if kf is None or not kf.initialized or T <= 0:
            return []
        params = kf.get_smoothed_params()
        signals = []

        cands = pd.concat(
            [_get_valid_trade(ms, slot, 'C'),
             _get_valid_trade(ms, slot, 'P')],
            ignore_index=True)
        if cands.empty:
            return []

        for _, row in cands.iterrows():
            k      = float(row['log_k'])
            iv_act = float(row['iv'])
            iv_th  = float(svi_iv_arr(np.array([k]), params, T)[0])
            if np.isnan(iv_th) or iv_th <= 0:
                continue
            residual = iv_act - iv_th
            code     = str(row.get('securityCode',
                                    f"{row['call_put']}{int(row['strike_price'])}"))

            z = self._ct.update(code, residual)
            if abs(z) < adaptive_z:
                continue

            mid = (float(row['bid1']) + float(row['ask1'])) / 2.0
            if mid <= 0:
                continue
            vega_v = float(row.get('vega') or 0.0) if pd.notna(row.get('vega')) else 0.0
            if vega_v > 0:
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / (vega_v * CONTRACT_MULT)
            else:
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / mid * iv_act
            if abs(residual) < spread_iv:
                continue

            if self._open_count.get(code, 0) >= N_MAX_PER_CONTRACT:
                continue

            direction = 'sell' if residual > 0 else 'buy'
            leg_delta = float(row['delta'])

            # [Fix-E] 净 delta 暴露上限检查
            sign = 1 if direction == 'buy' else -1
            if abs(current_net_delta + sign * leg_delta) > NET_DELTA_CAP:
                continue

            px = float(row['bid1'] if direction == 'sell' else row['ask1'])
            signals.append({
                'signal_type': 'Mispricing', 'direction': direction,
                'z_score': z, 'residual_iv': residual, 'slot': slot,
                'legs': [
                    {'cp': row['call_put'], 'strike': row['strike_price'],
                     'delivery': row['delivery_date'],
                     'side': direction, 'qty': 1, 'px': px,
                     'delta': leg_delta, 'code': code},
                ],
                'n_comm_legs': 1,
            })
        signals.sort(key=lambda s: abs(s['z_score']), reverse=True)
        return signals[:3]


# ══════════════════════════════════════════════════════════════
#  回测引擎
# ══════════════════════════════════════════════════════════════

def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


def _cap_needed(legs: list) -> float:
    total_px = sum(leg['px'] * leg.get('qty', 1) for leg in legs)
    return (total_px * CONTRACT_MULT * MARGIN_RATIO
            + COMMISSION_PER_LEG * sum(leg.get('qty', 1) for leg in legs))


def _notional(legs: list) -> float:
    return sum(leg['px'] * leg.get('qty', 1) for leg in legs) * CONTRACT_MULT


def _spread_mtm_pnl(pos: dict, ms_full: pd.DataFrame) -> float:
    """
    [Fix-A] 使用 ms_full（未经 moneyness 过滤）计算浮动 PnL。
    当合约移出 [0.95,1.05] 时仍能取到正确市价，不再用开仓价替代。
    """
    total_pnl = 0.0
    for leg in pos['legs']:
        rows = ms_full[
            (ms_full['call_put'] == leg['cp'])
            & (ms_full['strike_price'] == leg['strike'])
            & (ms_full['delivery_date'] == leg['delivery'])
            & ms_full['bid1'].notna() & (ms_full['bid1'] > 0)
            & ms_full['ask1'].notna() & (ms_full['ask1'] > 0)
        ]
        if rows.empty:
            continue
        r      = rows.iloc[0]
        mid_px = (float(r['bid1']) + float(r['ask1'])) / 2.0
        if leg['side'] == 'buy':
            total_pnl += (mid_px - leg['px']) * CONTRACT_MULT * leg.get('qty', 1)
        else:
            total_pnl += (leg['px'] - mid_px) * CONTRACT_MULT * leg.get('qty', 1)
    return total_pnl


def _compute_net_delta(positions: Dict[int, dict]) -> float:
    """计算全组合净 delta（有符号）。"""
    net = 0.0
    for pos in positions.values():
        for leg in pos['legs']:
            sign = 1 if leg['side'] == 'buy' else -1
            net += sign * leg.get('delta', 0.0) * leg.get('qty', 1)
    return net


def run_backtest():
    # ── 1. 枚举交易日 ────────────────────────────────────────
    print('[1/9] 枚举交易日...')
    files_by_date: Dict[pd.Timestamp, Path] = {}
    for f in sorted(DATA_DIR.glob('*.parquet')):
        try:
            dt = pd.Timestamp(f.stem)
            files_by_date[dt] = f
        except Exception:
            continue
    all_trade_dates = sorted(files_by_date.keys())
    if not all_trade_dates:
        raise FileNotFoundError(f'No parquet files in {DATA_DIR}')
    print(f'  交易日：{len(all_trade_dates)}  '
          f'{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')

    # ── 2. 预计算跳空幅度 ─────────────────────────────────────
    print('[2/9] 预计算跳空...')
    jump_map: Dict[pd.Timestamp, float] = {}
    daily_close_F: Dict[pd.Timestamp, float] = {}
    daily_open_F:  Dict[pd.Timestamp, float] = {}
    for td, fp in files_by_date.items():
        try:
            tmp = pd.read_parquet(fp, columns=['snap_time', 'F', 'exp_slot', 'snap_quality'])
            tmp = tmp[(tmp['snap_quality'] == 'ok') & (tmp['exp_slot'] == 1)]
            tmp['snap_time'] = pd.to_datetime(tmp['snap_time'])
            tmp = tmp.sort_values('snap_time')
            if not tmp.empty and tmp['F'].notna().any():
                daily_open_F[td]  = float(tmp['F'].dropna().iloc[0])
                daily_close_F[td] = float(tmp['F'].dropna().iloc[-1])
        except Exception:
            pass
    for i in range(1, len(all_trade_dates)):
        td, prev = all_trade_dates[i], all_trade_dates[i - 1]
        c_p = daily_close_F.get(prev, np.nan)
        o_n = daily_open_F.get(td, np.nan)
        if pd.notna(c_p) and pd.notna(o_n) and c_p > 0:
            jump_map[td] = float((o_n - c_p) / c_p)

    # ── 3. 预计算强平窗口 ─────────────────────────────────────
    print('[3/9] 预计算强平窗口...')
    all_delivery_dates: set = set()
    for fp in files_by_date.values():
        try:
            tmp = pd.read_parquet(fp, columns=['delivery_date'])
            all_delivery_dates.update(
                pd.to_datetime(tmp['delivery_date']).dt.normalize().unique())
        except Exception:
            pass
    fc_window_start: Dict[pd.Timestamp, pd.Timestamp] = {}
    for dd_n in all_delivery_dates:
        tds_before = [td for td in all_trade_dates if td <= dd_n]
        if len(tds_before) >= FORCE_CLOSE_DAYS:
            fc_td = tds_before[-FORCE_CLOSE_DAYS]
            fc_window_start[dd_n] = pd.Timestamp(
                fc_td.year, fc_td.month, fc_td.day, 14, 0, 0)

    # ── 4. 初始化状态 ─────────────────────────────────────────
    print('[4/9] 初始化...')
    kf: Dict[int, KalmanFilterSSVI] = {1: KalmanFilterSSVI(), 2: KalmanFilterSSVI()}
    T_by_slot: Dict[int, float] = {1: 0.0, 2: 0.0}

    sampler   = AdaptiveSampler()
    vix_track = VIXPercentileTracker()
    ct        = ContractZScoreTracker()

    lv = LevelTrader()
    sk = SkewnessTrader()
    ku = KurtosisTrader()
    ts = TermStructureTrader()
    mp = MispricingTrader(ct)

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
    ic_records: list = [] if RESEARCH_MODE else None

    def _is_cooldown(t: pd.Timestamp) -> bool:
        e = jump_cooldown_until.get(t.normalize())
        return e is not None and t < e

    def _can_open(t: pd.Timestamp) -> bool:
        mk = (t.year, t.month)
        return (not _is_cooldown(t)
                and monthly_loss.get(mk, 0.0) > -MONTHLY_LOSS_LIMIT * INITIAL_CAPITAL
                and len(positions) < MAX_POSITIONS
                and available_cash > COMMISSION_PER_LEG * 10)

    def _open_trade(t: pd.Timestamp, signal: dict) -> bool:
        nonlocal available_cash, capital_used, pos_counter
        legs = signal['legs']
        cap  = _cap_needed(legs)
        if cap > available_cash:
            return False
        pos_counter    += 1
        available_cash -= cap
        capital_used   += cap
        if signal['signal_type'] == 'Mispricing':
            for leg in legs:
                mp.notify_open(leg.get('code', ''))
        positions[pos_counter] = {
            'open_time':   t,
            'signal_type': signal['signal_type'],
            'direction':   signal['direction'],
            'z_open':      signal['z_score'],
            'legs':        legs,
            'n_comm_legs': signal['n_comm_legs'],
            'cap':         cap,
            'notional':    _notional(legs),
        }
        return True

    def _close_trade(pid: int, t: pd.Timestamp,
                     ms_full: pd.DataFrame, reason: str) -> Optional[dict]:
        """
        [Fix-A] 平仓使用 ms_full（无 moneyness 过滤），
        避免合约因标的移动超出区间导致找不到价格、亏损隐形的问题。
        """
        nonlocal available_cash, capital_used
        pos = positions.pop(pid, None)
        if pos is None:
            return None
        gross = 0.0
        close_pxs = []
        for leg in pos['legs']:
            rows = ms_full[
                (ms_full['call_put'] == leg['cp'])
                & (ms_full['strike_price'] == leg['strike'])
                & (ms_full['delivery_date'] == leg['delivery'])
                & ms_full['bid1'].notna() & (ms_full['bid1'] > 0)
                & ms_full['ask1'].notna() & (ms_full['ask1'] > 0)
            ]
            if rows.empty:
                # 真正找不到（已到期或数据缺失），用开仓价估算
                cpx = leg['px']
            else:
                r   = rows.iloc[0]
                cpx = float(r['bid1'] if leg['side'] == 'buy' else r['ask1'])
            close_pxs.append(cpx)
            pnl_leg = (cpx - leg['px']) if leg['side'] == 'buy' else (leg['px'] - cpx)
            gross  += pnl_leg * CONTRACT_MULT * leg.get('qty', 1)

        comm = COMMISSION_PER_LEG * pos['n_comm_legs'] * 2
        net  = gross - comm
        available_cash += pos['cap'] + net
        capital_used   -= pos['cap']
        if pos['signal_type'] == 'Mispricing':
            for leg in pos['legs']:
                mp.notify_close(leg.get('code', ''))
        return {
            'open_time':    pos['open_time'],
            'close_time':   t,
            'signal_type':  pos['signal_type'],
            'direction':    pos['direction'],
            'z_open':       pos['z_open'],
            'close_reason': reason,
            'gross_pnl':    round(gross, 2),
            'commission':   comm,
            'net_pnl':      round(net, 2),
            'hold_sec':     int((t - pos['open_time']).total_seconds()),
            'cap':          round(pos['cap'], 2),
            'notional':     round(pos['notional'], 2),
            'open_pxs':     [leg['px'] for leg in pos['legs']],
            'close_pxs':    close_pxs,
        }

    # ── 5. 主循环（逐日流式） ─────────────────────────────────
    print('[5/9] 执行回测主循环...')
    total_snaps = 0

    for day_idx, td in enumerate(all_trade_dates):
        fp = files_by_date[td]
        try:
            raw_day = pd.read_parquet(fp)
        except Exception as e:
            print(f'  ⚠ 读取失败 {fp.name}: {e}')
            continue

        # ── 公共预处理（所有用途的基础过滤）────────────────────
        base_mask = (
            (raw_day['snap_quality'] == 'ok')
            & raw_day['exp_slot'].isin([1, 2])
            & raw_day['bid1'].notna() & (raw_day['bid1'] > 0)
            & raw_day['ask1'].notna() & (raw_day['ask1'] > 0)
            & raw_day['F'].notna() & (raw_day['F'] > 0)
            & raw_day['T_year'].notna() & (raw_day['T_year'] > 0)
            & raw_day['iv'].notna() & (raw_day['iv'] > 0)
            & raw_day['delta'].notna()
        )
        day_base = raw_day[base_mask].copy()
        if day_base.empty:
            continue

        day_base['snap_time']     = pd.to_datetime(day_base['snap_time'])
        day_base['delivery_date'] = pd.to_datetime(day_base['delivery_date'])
        day_base['log_k'] = np.log(
            (day_base['strike_price'] / day_base['F']).clip(0.5, 2.0)).astype(np.float32)
        day_base['moneyness'] = (day_base['strike_price'] / day_base['F']).astype(np.float32)

        # [Fix-A] ms_full：用于平仓查找（无 moneyness 限制）
        # [Fix-B] ms_trade：用于信号生成（交易区间 [0.95,1.05]）
        # SVI 拟合区间 [0.90,1.10] 在循环内单独过滤

        # 跳空冷却
        if td not in jump_cooldown_until:
            gap = abs(jump_map.get(td, 0.0))
            cd  = (JUMP_COOLDOWN_STRONG if gap >= JUMP_THRESHOLD_STRONG
                   else JUMP_COOLDOWN_WEAK  if gap >= JUMP_THRESHOLD_WEAK
                   else 300)
            jump_cooldown_until[td] = (
                pd.Timestamp(td.year, td.month, td.day, 9, 30, 0)
                + pd.Timedelta(seconds=cd))

        # VIX 分位数日更新
        atm_rows = day_base[day_base['log_k'].abs() < 0.01]
        if not atm_rows.empty:
            vix_track.update_daily(float(atm_rows['iv'].median()))

        # 快照列表（交易用：加交易区间过滤）
        day_trade = day_base[
            (day_base['moneyness'] >= TRADE_MONEYNESS_LO)
            & (day_base['moneyness'] <= TRADE_MONEYNESS_HI)
        ]

        all_snaps = sorted(day_base['snap_time'].unique())
        if FREQ_MODE == '5min':
            step = max(1, T_MAX_SEC // 30)
            all_snaps = all_snaps[step - 1::step]

        gb_full  = day_base.groupby('snap_time', sort=False)
        gb_trade = day_trade.groupby('snap_time', sort=False)
        total_snaps += len(all_snaps)

        for snap_t in all_snaps:
            if snap_t not in gb_full.groups:
                continue

            # ms_full：无 moneyness 过滤，供平仓、组合 MTM 使用
            ms_full = gb_full.get_group(snap_t)
            # ms：交易区间过滤，供信号生成使用
            ms = gb_trade.get_group(snap_t) if snap_t in gb_trade.groups else pd.DataFrame()

            snap_pnl = 0.0
            F_vals   = ms_full['F'].dropna()
            F_now    = float(F_vals.median()) if len(F_vals) > 0 else 0.0

            # ── A: 标记强平 ──────────────────────────────────
            for pid, pos in list(positions.items()):
                for leg in pos['legs']:
                    dd_n     = pd.Timestamp(leg['delivery']).normalize()
                    fc_start = fc_window_start.get(dd_n)
                    if fc_start is not None and snap_t >= fc_start:
                        force_pending.add(pid)
                        no_open_dates.add(dd_n)
                        break

            # ── B: 执行强平 ──────────────────────────────────
            for pid in list(force_pending):
                if pid not in positions:
                    force_pending.discard(pid)
                    continue
                rec = _close_trade(pid, snap_t, ms_full, 'force_close')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']
                    force_pending.discard(pid)

            # ── C: 组合止损（[Fix-A] 使用 ms_full）──────────
            sl_pids = []
            for pid, pos in positions.items():
                if pid in force_pending:
                    continue
                spread_pnl = _spread_mtm_pnl(pos, ms_full)
                if spread_pnl < -SPREAD_STOP_LOSS_FRAC * pos['notional']:
                    sl_pids.append(pid)
            for pid in sl_pids:
                if pid not in positions:
                    continue
                rec = _close_trade(pid, snap_t, ms_full, 'spread_stop_loss')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']

            # ── D: 自适应采样 + SVI 拟合 + KF 更新 ──────────
            b1_all = ms_full['bid1'].fillna(0).values
            a1_all = ms_full['ask1'].fillna(0).values
            triggered, spread_noisy = sampler.check(snap_t, F_now, b1_all, a1_all)

            if triggered:
                for slot in [1, 2]:
                    # [Fix-B] SVI 拟合用更宽的 moneyness 区间 [0.90,1.10]
                    sl_df = day_base[
                        (day_base['snap_time'] == snap_t)
                        & (day_base['exp_slot'] == slot)
                        & day_base['iv'].notna() & (day_base['iv'] > 0)
                        & day_base['log_k'].notna()
                        & (day_base['moneyness'] >= FIT_MONEYNESS_LO)
                        & (day_base['moneyness'] <= FIT_MONEYNESS_HI)
                        & day_base.get('bid1_volume', pd.Series(1, index=day_base.index)).notna()
                    ].copy()
                    # fallback：如 bid1_volume 列不存在，用全部过滤行
                    if 'bid1_volume' in day_base.columns:
                        sl_df = sl_df[sl_df['bid1_volume'] > 0]
                    if len(sl_df) < SVI_MIN_POINTS:
                        continue
                    T_s = float(sl_df['T_year'].median())
                    if T_s <= 0:
                        continue
                    T_by_slot[slot] = T_s

                    k_arr  = sl_df['log_k'].values.astype(np.float64)
                    iv_arr = sl_df['iv'].values.astype(np.float64)
                    vg_arr = (sl_df['vega'].fillna(0.0).values.astype(np.float64)
                              if 'vega' in sl_df else np.zeros(len(sl_df)))
                    w_arr  = np.where(vg_arr > 0, vg_arr, 0.01)

                    x0_hot       = kf[slot].get_smoothed_params() if kf[slot].initialized else None
                    other_slot   = 2 if slot == 1 else 1
                    params_other = (kf[other_slot].get_smoothed_params()
                                    if kf[other_slot].initialized else None)
                    other_is_near = (slot == 2)

                    p_obs = fit_svi_lbfgsb(k_arr, iv_arr, T_s, w_arr, x0_hot,
                                           None, params_other, other_is_near)
                    if p_obs is None:
                        continue
                    if kf[slot].initialized:
                        innov_norm = float(np.linalg.norm(
                            p_obs - kf[slot].get_smoothed_params()))
                        if innov_norm < EPSILON_SKIP:
                            continue
                    kf[slot].update(p_obs, spread_noisy=spread_noisy)

            # ── E: Z-score 回归平仓 ──────────────────────────
            if kf[1].initialized:
                exit_pids = []
                for pid, pos in positions.items():
                    if pid in force_pending:
                        continue
                    st = pos['signal_type']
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
                        exit_pids.append(pid)
                for pid in exit_pids:
                    if pid not in positions:
                        continue
                    rec = _close_trade(pid, snap_t, ms_full, 'z_exit')
                    if rec:
                        closed_trades.append(rec)
                        snap_pnl += rec['net_pnl']

            # ── F: 新开仓 ─────────────────────────────────────
            if triggered and _can_open(snap_t) and kf[1].initialized and not ms.empty:
                atm_iv_now = float(ms[ms['log_k'].abs() < 0.01]['iv'].median()) \
                             if (ms['log_k'].abs() < 0.01).any() else 0.2
                adap_z = vix_track.adaptive_z(atm_iv_now)

                # [Fix-E] 计算当前组合净 delta，传给 Mispricing
                net_delta_now = _compute_net_delta(positions)

                new_sigs = []
                sig = lv.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Level'] += 1; new_sigs.append(sig)
                sig = sk.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Skewness'] += 1; new_sigs.append(sig)
                for cp_try in ['C', 'P']:
                    sig = ku.generate(ms, kf[1], adap_z, slot=1,
                                      cp=cp_try, T_year=T_by_slot.get(1, 0.0))
                    if sig:
                        signal_counts['Kurtosis'] += 1; new_sigs.append(sig); break
                if kf[2].initialized:
                    sig = ts.update_and_signal(
                        ms, kf[1], kf[2],
                        T_by_slot.get(1, 0.0), T_by_slot.get(2, 0.0), adap_z)
                    if sig:
                        signal_counts['TermStructure'] += 1; new_sigs.append(sig)
                m_sigs = mp.scan(ms, kf, T_by_slot, adap_z, slot=1,
                                 current_net_delta=net_delta_now)
                if m_sigs:
                    signal_counts['Mispricing'] += 1; new_sigs.append(m_sigs[0])

                for sig in new_sigs:
                    if not _can_open(snap_t):
                        break
                    valid = True
                    for leg in sig['legs']:
                        dd_n = pd.Timestamp(leg['delivery']).normalize()
                        if dd_n in no_open_dates:
                            valid = False; break
                        tds_left = len([x for x in all_trade_dates if td <= x <= dd_n])
                        if tds_left < NO_OPEN_DAYS:
                            valid = False; break
                    if not valid:
                        continue
                    if _open_trade(snap_t, sig):
                        open_counts[sig['signal_type']] += 1

                if RESEARCH_MODE and ic_records is not None:
                    for nm in ['a', 'b', 'rho']:
                        ic_records.append({
                            'snap_time':  snap_t,
                            'param':      nm,
                            'z_score':    kf[1].get_param_zscore(nm),
                            'atm_iv':     atm_iv_now,
                            'adaptive_z': adap_z,
                        })

            daily_pnl[td] = daily_pnl.get(td, 0.0) + snap_pnl
            mk = (snap_t.year, snap_t.month)
            if snap_pnl < 0:
                monthly_loss[mk] = monthly_loss.get(mk, 0.0) + snap_pnl

        if day_idx % 20 == 0:
            print(f'  [{day_idx+1}/{len(all_trade_dates)}] {td.date()}  '
                  f'pos={len(positions)}  closed={len(closed_trades)}  '
                  f'cash={available_cash:,.0f}')

    # ── 期末清仓 ──────────────────────────────────────────────
    last_td  = all_trade_dates[-1]
    last_fp  = files_by_date[last_td]
    try:
        last_raw = pd.read_parquet(last_fp)
        last_raw = last_raw[
            (last_raw['snap_quality'] == 'ok')
            & last_raw['exp_slot'].isin([1, 2])
            & last_raw['bid1'].notna() & (last_raw['bid1'] > 0)
            & last_raw['ask1'].notna() & (last_raw['ask1'] > 0)
        ].copy()
        last_raw['snap_time']     = pd.to_datetime(last_raw['snap_time'])
        last_raw['delivery_date'] = pd.to_datetime(last_raw['delivery_date'])
        if not last_raw.empty:
            t_last   = last_raw['snap_time'].max()
            ms_last  = last_raw[last_raw['snap_time'] == t_last]
            for pid in list(positions.keys()):
                rec = _close_trade(pid, t_last, ms_last, 'end_of_data')
                if rec:
                    closed_trades.append(rec)
                    daily_pnl[last_td] = daily_pnl.get(last_td, 0.0) + rec['net_pnl']
    except Exception as e:
        print(f'  ⚠ 期末清仓失败: {e}')

    # ── 6. 统计输出 ────────────────────────────────────────────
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

    pnl_ts  = pd.Series(daily_pnl).sort_index().reindex(
        pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
    cum_pnl = pnl_ts.cumsum()
    dd      = cum_pnl - cum_pnl.cummax()
    max_dd  = dd.min()
    nz      = pnl_ts[pnl_ts != 0]
    sharpe  = (nz.mean() / nz.std() * np.sqrt(252)
               if len(nz) > 1 and nz.std() > 0 else 0.0)

    total = trades_df['net_pnl'].sum()
    wm    = trades_df['net_pnl'] > 0
    wr    = wm.mean()
    ann_d = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_r = (total / INITIAL_CAPITAL) * (365 / max(ann_d, 1)) * 100

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 6.1.4  |  KF-SSVI 修正版 [{FREQ_MODE}]  |  {RUN_TS}')
    print(sep)
    print(f'  修正：[A]平仓全量查找 [B]拟合区间0.90-1.10 [C]TS方向 '
          f'[D]蝶式重合检查 [E]净Delta上限 [F]TS统计修正')
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  模式：{"研究" if RESEARCH_MODE else "执行"}  频率：{FREQ_MODE}')
    print(f'  Z_ENTRY=自适应(基准{Z_BASE})  Z_EXIT={Z_EXIT}  '
          f'NET_DELTA_CAP={NET_DELTA_CAP}')
    print(f'  笔数：{len(trades_df)}  '
          f'(L={open_counts["Level"]} Sk={open_counts["Skewness"]} '
          f'Ku={open_counts["Kurtosis"]} TS={open_counts["TermStructure"]} '
          f'Mp={open_counts["Mispricing"]})')
    print(f'  净利：{total:,.0f}  毛利：{trades_df["gross_pnl"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{wr:.1%}  Sharpe(日)：{sharpe:.3f}  MaxDD：{max_dd:,.0f}')
    pf_denom = abs(trades_df.loc[~wm, 'net_pnl'].sum())
    pf = trades_df.loc[wm, 'net_pnl'].sum() / pf_denom if pf_denom > 0 else np.inf
    print(f'  盈亏比：{pf:.2f}  年化（初）：{ann_r:.2f}%')

    print('\n  按策略类型：')
    for st, g in trades_df.groupby('signal_type'):
        wr_s = (g['net_pnl'] > 0).mean()
        print(f'    {st:15s}: {len(g):3d}笔  净利={g["net_pnl"].sum():>9,.0f}  '
              f'胜率={wr_s:.0%}  均持={g["hold_sec"].mean()/60:.1f}min')

    print('\n  月度绩效：')
    for m, row in trades_df.groupby('month').agg(
            n=('net_pnl', 'count'), pnl=('net_pnl', 'sum'),
            wr=('net_pnl', lambda x: (x > 0).mean())).iterrows():
        print(f'    {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    print('\n  平仓原因：')
    for reason, g in trades_df.groupby('close_reason'):
        print(f'    {reason:25s}: {len(g):3d}笔 | {g["net_pnl"].sum():>9,.0f}元')

    trades_df.sort_values('open_time').to_csv(
        _out('trades.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out("trades.csv").name}')

    # ── 7. 研究模式输出 ────────────────────────────────────────
    if RESEARCH_MODE and ic_records:
        print('[7/9] 研究模式输出...')
        ic_df = pd.DataFrame(ic_records)
        ic_df.to_csv(_out('ic_log.csv'), index=False, encoding='utf-8-sig')
        print(f'  IC 记录：{len(ic_df)} 条')

    # ── 8. KF 状态持久化 ──────────────────────────────────────
    print('[8/9] 持久化 KF 状态...')
    with open(KF_STATE_FILE, 'wb') as f:
        pickle.dump({slot: kf[slot].to_dict() for slot in [1, 2]}, f)

    # ── 9. 图表 ────────────────────────────────────────────────
    print('[9/9] 绘制图表...')
    C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_DARK = '#2c3e50'; C_GRAY = '#95a5a6'

    fig = plt.figure(figsize=(18, 18))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(cum_pnl.index, cum_pnl, 0, where=(cum_pnl >= 0),
                     alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0, where=(cum_pnl < 0),
                     alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(dd.index, dd, 0, alpha=0.2, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.1.4 [{FREQ_MODE}]  Sharpe={sharpe:.2f}  '
                  f'MaxDD={max_dd:,.0f}', fontsize=12)
    ax1.set_ylabel('元'); ax1.legend(fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='x', rotation=30)

    ax2 = fig.add_subplot(gs[1, 0])
    mo_pnl = trades_df.groupby('month')['net_pnl'].sum()
    ax2.bar(range(len(mo_pnl)), mo_pnl.values,
            color=[C_GREEN if v >= 0 else C_RED for v in mo_pnl], alpha=0.8)
    ax2.set_xticks(range(len(mo_pnl)))
    ax2.set_xticklabels([str(m) for m in mo_pnl.index], rotation=45, fontsize=7)
    ax2.axhline(0, color=C_GRAY, lw=0.8); ax2.set_title('月度净利')

    ax3 = fig.add_subplot(gs[1, 1])
    st_pnl = trades_df.groupby('signal_type')['net_pnl'].sum().sort_values()
    ax3.barh(range(len(st_pnl)), st_pnl.values,
             color=[C_GREEN if v >= 0 else C_RED for v in st_pnl], alpha=0.8)
    ax3.set_yticks(range(len(st_pnl)))
    ax3.set_yticklabels(st_pnl.index, fontsize=9)
    ax3.axvline(0, color=C_GRAY, lw=0.8); ax3.set_title('策略净利')

    ax4 = fig.add_subplot(gs[2, 0])
    hold_min = trades_df['hold_sec'] / 60
    ax4.hist(hold_min.clip(0, hold_min.quantile(0.99)), bins=50,
             color=C_DARK, alpha=0.7, edgecolor='white')
    ax4.set_title('持仓时长（分钟）'); ax4.set_xlabel('分钟')

    ax5 = fig.add_subplot(gs[2, 1])
    pnl_clip = trades_df['net_pnl'].clip(
        trades_df['net_pnl'].quantile(0.01),
        trades_df['net_pnl'].quantile(0.99))
    ax5.hist(pnl_clip, bins=50, color=C_DARK, alpha=0.7, edgecolor='white')
    ax5.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax5.axvline(pnl_clip.mean(), color=C_GREEN, lw=1.2, ls='--',
                label=f'均值={pnl_clip.mean():.0f}')
    ax5.set_title('单笔盈亏分布'); ax5.legend(fontsize=8)

    ax6 = fig.add_subplot(gs[3, 0])
    for st_name, g in trades_df.groupby('signal_type'):
        cum = g.sort_values('close_time')['net_pnl'].cumsum()
        ax6.plot(range(len(cum)), cum.values, label=st_name, alpha=0.85)
    ax6.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax6.set_title('各策略累计净利'); ax6.legend(fontsize=7)

    ax7 = fig.add_subplot(gs[3, 1])
    reason_pnl = trades_df.groupby('close_reason')['net_pnl'].sum()
    ax7.bar(range(len(reason_pnl)), reason_pnl.values,
            color=[C_GREEN if v >= 0 else C_RED for v in reason_pnl], alpha=0.8)
    ax7.set_xticks(range(len(reason_pnl)))
    ax7.set_xticklabels(reason_pnl.index, rotation=25, fontsize=8)
    ax7.axhline(0, color=C_GRAY, lw=0.8); ax7.set_title('平仓原因净利')

    fig.suptitle(
        f'Backtest 6.1.4 — KF-SSVI 修正版 [{FREQ_MODE}]  |  {RUN_TS}\n'
        f'净利={total:,.0f}  胜率={wr:.1%}  Sharpe={sharpe:.3f}  '
        f'MaxDD={max_dd:,.0f}  年化={ann_r:.2f}%',
        fontsize=11, y=1.01)

    chart_path = _out('chart.png')
    fig.savefig(chart_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {chart_path.name}')
    print(f'\n[完成] 所有输出在 {OUT_DIR}')


if __name__ == '__main__':
    run_backtest()