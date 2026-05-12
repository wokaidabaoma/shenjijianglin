#!/usr/bin/env python3
"""
Backtest 6.1.2 — Kalman Filter SSVI 波动率曲面套利（低频优化版）
================================================================
对 s6.1.1 的改进：

数据层
  - 自适应采样：1min / 5min 模式，从 30s 快照中取区间末尾有效帧
  - 触发条件：时间间隔 / |ΔF/F|>0.15% / crossed market
  - BS 解析公式实时计算 iv / delta / vega（不依赖预计算字段）

SVI 拟合层
  - 优化器换 L-BFGS-B + 解析 Jacobian（替代 Nelder-Mead，显著提速）
  - 热启动：上一时刻 KF 平滑值作为初始点
  - 自适应跳过：innovation norm < ε_skip=1e-4 → 沿用 KF 预测值

KF 改进
  - 非均匀 Q = diag([1e-5, 1e-6, 5e-6, 1e-6, 1e-6])
  - 自适应 Q：连续 3 次 innovation > 3σ → Q 临时放大 5 倍
  - 5min 模式 Q 再放大 5 倍

信号层
  - 自适应 Z_ENTRY = Z_BASE × (1 + 0.5 × VIX_percentile_rank)
  - Z_EXIT = 0.3
  - 参数窗口 = 30；TermStructure 斜率窗口 = 20
  - Mispricing 新增 AR(1) β < 0.9 过滤 + N_max_per_contract 限制

执行层
  - 纯期权 Delta 对冲（替代底层标的对冲）
  - 事件触发 Greeks Rebalancing（|net_delta|>0.1 或 距上次>30min）
  - Stop-loss：单仓亏损 > 入场名义价值 5% → 强平

风控层
  - MAX_POSITIONS = 40
  - 跳空冷却：|gap|>2% → 20min；|gap|>1% → 10min
  - 保证金修正：sum(腿价格) × mult × margin_ratio + comm

工程层
  - 逐日读取 parquet（流式，避免全量 concat）
  - 可选并行拟合：ProcessPoolExecutor 并行拟合 slot1/slot2
  - float32 numpy array 预处理（节省内存）
  - KF 状态日间持久化（pickle）

研究 / 执行模式切换（RESEARCH_MODE）
================================================================
"""

from __future__ import annotations

import os
import pickle
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from scipy.stats import norm as sp_norm
from scipy.special import ndtr  # 快速标准正态 CDF

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  全局配置
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'output' / 'option_snapshots'
RUN_TS   = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR  = BASE_DIR / f'run612_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

# ── 模式切换 ──────────────────────────────────────────────────
RESEARCH_MODE = True     # True=研究模式（无限开仓次数 / 记录 IC）
FREQ_MODE     = '1min'   # '1min' 或 '5min'
PARALLEL_FIT  = False    # 是否并行拟合 slot1 / slot2（需要 spawn 支持）

# ── 采样与拟合 ────────────────────────────────────────────────
T_MAX_SEC        = 60  if FREQ_MODE == '1min' else 300   # 最大触发间隔
DELTA_F_TRIGGER  = 0.0015   # |ΔF/F| 超过此值触发重新计算
SVI_MIN_POINTS   = 5
KF_LO, KF_HI    = 0.80, 1.20
EPSILON_SKIP     = 1e-4     # innovation norm < ε → 跳过 re-fit
BUTTERFLY_LAMBDA = 40.0     # 1min 版本适当降低（相比 6.1.1 的 50）
CALENDAR_LAMBDA  = 25.0
SPREAD_WIDE_THR  = 0.10

# ── 卡尔曼滤波 ────────────────────────────────────────────────
KF_Q_DIAG_BASE   = np.array([1e-5, 1e-6, 5e-6, 1e-6, 1e-6])   # 非均匀
KF_Q_5MIN_SCALE  = 5.0      # 5min 模式再放大
KF_Q_JUMP_SCALE  = 5.0      # 自适应跳跃时放大
KF_R_BASE_DIAG   = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
KF_R_NOISY       = 10.0
ADAPTIVE_Q_CONSEC= 3        # 连续几次超 3σ 才触发自适应 Q
KF_STATE_FILE    = OUT_DIR / 'kf_state.pkl'

# ── 信号 ──────────────────────────────────────────────────────
Z_BASE          = 2.0
Z_EXIT          = 0.3
PARAM_WIN       = 30        # 参数 Z-score 窗口（单位：触发快照数）
TS_SLOPE_WIN    = 20        # Term Structure 斜率窗口
MISP_Z_WIN      = 60        # Mispricing IV 残差窗口
AR1_BETA_MAX    = 0.9       # AR(1) β 上限（只在均值回归速度足够时开仓）
VIX_RANK_WIN    = 60        # VIX 分位数窗口（交易日数）
OTM_TARGET_K    = 0.05
MIN_T_BUTTERFLY = 15 / 365  # Butterfly 最低 T_year（5min 模式有效）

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
STOP_LOSS_FRAC        = 0.05   # 单仓亏损超过名义价值 5% → 强平

JUMP_COOLDOWN_STRONG  = 20 * 60   # |gap|>2% → 20min 冷却（秒）
JUMP_COOLDOWN_WEAK    = 10 * 60   # |gap|>1%
JUMP_THRESHOLD_STRONG = 0.02
JUMP_THRESHOLD_WEAK   = 0.01

# Delta 对冲（纯期权模式）
HEDGE_DELTA_TRIGGER   = 0.10   # |net_delta| > 此值触发对冲
HEDGE_DELTA_TARGET    = 0.05   # 对冲后目标净 delta
REBALANCE_MAX_SEC     = 1800   # 距上次 rebalancing > 30min 强制再平衡
HEDGE_SPREAD_MAX      = 0.08   # 对冲合约相对价差上限
HEDGE_IV_DEV_MAX      = 0.30   # 对冲合约 IV 偏离曲面上限（|iv_act/iv_th - 1|）
MIN_T_HEDGE           = 3 / 365

# ── 保留 R 默认值（供函数签名默认参数） ──────────────────────
_KF_Q_DIAG = KF_Q_DIAG_BASE * (KF_Q_5MIN_SCALE if FREQ_MODE == '5min' else 1.0)


# ══════════════════════════════════════════════════════════════
#  BS 解析公式（不依赖外部 iv/delta/vega 字段）
# ══════════════════════════════════════════════════════════════

def _d1d2(F: float, K: float, T: float, r: float, sigma: float):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / sq
    return d1, d1 - sq


def bs_price(F: float, K: float, T: float, r: float, sigma: float, cp: str) -> float:
    """Black-76 期权价格（期货标的）。"""
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1, d2 = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        return disc * (F * ndtr(d1) - K * ndtr(d2))
    return disc * (K * ndtr(-d2) - F * ndtr(-d1))


def bs_vega(F: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1, _ = _d1d2(F, K, T, r, sigma)
    return float(F * np.exp(-r * T) * sp_norm.pdf(d1) * np.sqrt(T))


def bs_delta(F: float, K: float, T: float, r: float, sigma: float, cp: str) -> float:
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.5 if cp == 'C' else -0.5
    d1, _ = _d1d2(F, K, T, r, sigma)
    disc = np.exp(-r * T)
    if cp == 'C':
        return float(disc * ndtr(d1))
    return float(disc * (ndtr(d1) - 1.0))


def bs_iv_newton(price: float, F: float, K: float, T: float,
                 r: float, cp: str, tol: float = 1e-7, max_iter: int = 50) -> float:
    """
    Newton-Raphson 求 BS 隐含波动率。
    对不收敛情况自动降级到二分法。
    """
    if price <= 0 or F <= 0 or K <= 0 or T <= 0:
        return float('nan')
    # 内在价值检查
    intrinsic = max(F - K, 0) * np.exp(-r * T) if cp == 'C' else max(K - F, 0) * np.exp(-r * T)
    if price <= intrinsic * (1 - 1e-5):
        return float('nan')

    sigma = 0.20  # 初始猜测
    for _ in range(max_iter):
        p_calc = bs_price(F, K, T, r, sigma, cp)
        v      = bs_vega(F, K, T, r, sigma)
        if v < 1e-10:
            break
        sigma_new = sigma - (p_calc - price) / v
        if sigma_new <= 0:
            sigma_new = sigma * 0.5
        if abs(sigma_new - sigma) < tol:
            return float(np.clip(sigma_new, 0.001, 20.0))
        sigma = sigma_new

    # 降级：二分法
    lo, hi = 1e-4, 20.0
    for _ in range(60):
        mid = (lo + hi) * 0.5
        if bs_price(F, K, T, r, mid, cp) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    result = (lo + hi) * 0.5
    return float(result) if 0 < result < 20 else float('nan')


def compute_bs_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    对截面 DataFrame 实时计算 iv / delta / vega。
    mid_price 取 (bid1+ask1)/2，直接用 bid-ask 均值计算 IV。
    结果列：iv_calc, delta_calc, vega_calc
    """
    df = df.copy()
    r_def = float(df['r'].median()) if 'r' in df.columns and df['r'].notna().any() else 0.025
    ivs, deltas, vegas = [], [], []
    for _, row in df.iterrows():
        F   = float(row['F']) if pd.notna(row.get('F')) and row['F'] > 0 else np.nan
        K   = float(row['strike_price'])
        T   = float(row['T_year']) if pd.notna(row.get('T_year')) and row['T_year'] > 0 else np.nan
        r   = float(row.get('r', r_def) or r_def)
        cp  = str(row['call_put'])
        b1  = float(row['bid1']) if pd.notna(row.get('bid1')) and row['bid1'] > 0 else np.nan
        a1  = float(row['ask1']) if pd.notna(row.get('ask1')) and row['ask1'] > 0 else np.nan

        if np.isnan(F) or np.isnan(T) or np.isnan(b1) or np.isnan(a1) or a1 <= b1:
            ivs.append(np.nan); deltas.append(np.nan); vegas.append(np.nan)
            continue

        mid = (b1 + a1) / 2.0
        iv  = bs_iv_newton(mid, F, K, T, r, cp)
        if np.isnan(iv):
            ivs.append(np.nan); deltas.append(np.nan); vegas.append(np.nan)
            continue
        ivs.append(iv)
        deltas.append(bs_delta(F, K, T, r, iv, cp))
        vegas.append(bs_vega(F, K, T, r, iv))
    df['iv_calc']    = np.array(ivs,    dtype=np.float32)
    df['delta_calc'] = np.array(deltas, dtype=np.float32)
    df['vega_calc']  = np.array(vegas,  dtype=np.float32)
    return df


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


def _svi_residual_grad(k: np.ndarray, p: np.ndarray,
                       w_obs: np.ndarray, weights: np.ndarray):
    """主残差项的解析梯度（w 空间）。"""
    a, b, rho, m, sig = p
    dk  = k - m
    sq  = np.sqrt(dk ** 2 + sig ** 2)
    w_p = a + b * (rho * dk + sq)
    r   = w_p - w_obs            # shape (n,)
    f   = 2.0 * weights * r

    grad = np.array([
        np.dot(f, np.ones_like(k)),                     # da
        np.dot(f, rho * dk + sq),                       # db
        np.dot(f, b * dk),                              # drho
        np.dot(f, b * (-rho - dk / sq)),                # dm
        np.dot(f, b * sig / sq),                        # dsig
    ])
    loss = float(np.dot(weights, r ** 2))
    return loss, grad


def _butterfly_penalty_val(k_grid: np.ndarray, p: np.ndarray) -> float:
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


def _calendar_penalty_val(k_grid: np.ndarray,
                           p_near: np.ndarray, p_far: np.ndarray) -> float:
    w_n = svi_w(k_grid, p_near)
    w_f = svi_w(k_grid, p_far)
    return float(np.sum(np.maximum(w_n - w_f, 0.0) ** 2))


def _check_valid(p: np.ndarray) -> bool:
    a, b, rho, m, sig = p
    return (b > 1e-5 and -0.999 < rho < 0.999 and sig > 1e-5
            and 0.0 <= a < 5.0 and b < 5.0 and abs(m) < 2.0 and sig < 2.0)


def fit_svi_lbfgsb(k: np.ndarray, iv_obs: np.ndarray, T: float,
                   weights: Optional[np.ndarray] = None,
                   x0_hot: Optional[np.ndarray] = None,
                   k_grid: Optional[np.ndarray] = None,
                   params_other: Optional[np.ndarray] = None,
                   other_is_near: bool = True) -> Optional[np.ndarray]:
    """
    L-BFGS-B 拟合 SVI，解析 Jacobian 用于主残差项，
    惩罚项梯度用 3 点数值微分（速度/精度均衡）。
    x0_hot: KF 平滑值热启动，若提供则仅 2 个起点（热启 + 标准起点）。
    """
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
        # 惩罚项（数值梯度，仅在违约时才非零，开销低）
        eps = 1e-6
        bp  = BUTTERFLY_LAMBDA * _butterfly_penalty_val(k_grid, p)
        cp  = 0.0
        if params_other is not None:
            if other_is_near:
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, params_other, p)
            else:
                cp = CALENDAR_LAMBDA * _calendar_penalty_val(k_grid, p, params_other)
        pen = bp + cp
        if pen > 1e-12:
            # 数值微分仅在惩罚非零时计算（节省开销）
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
    starts.append(np.array([0.03, 0.2, -0.2, 0.0, 0.1]))  # 标准起点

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
#  并行拟合 worker（仅 PARALLEL_FIT=True 时使用）
# ══════════════════════════════════════════════════════════════

def _fit_worker(args: tuple) -> tuple[int, Optional[np.ndarray]]:
    """子进程 worker，返回 (slot, params_or_None)。"""
    slot, k, iv_obs, T, weights, x0_hot, k_grid, params_other, other_is_near = args
    p = fit_svi_lbfgsb(k, iv_obs, T, weights, x0_hot, k_grid, params_other, other_is_near)
    return slot, p


# ══════════════════════════════════════════════════════════════
#  卡尔曼滤波器 v2
# ══════════════════════════════════════════════════════════════

class KalmanFilterSSVI_v2:
    """
    改进版 KF：
    - 非均匀 Q（a 游走快，b/σ 慢）
    - 自适应 Q：连续 ADAPTIVE_Q_CONSEC 次 innovation > 3σ → Q ×5
    - 5min 模式下 Q 基础值再 ×5
    - 残差历史用于参数级 Z-score
    """

    def __init__(self, Q_diag: np.ndarray = _KF_Q_DIAG,
                 R_diag: np.ndarray = KF_R_BASE_DIAG,
                 param_win: int = PARAM_WIN):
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

        # 自适应 Q 追踪
        self._innov_history: deque = deque(maxlen=ADAPTIVE_Q_CONSEC + 2)
        self._innov_std     = np.ones(n) * 0.01
        self._q_boosted     = False

        # 参数 Z-score
        self._param_names = ['a', 'b', 'rho', 'm', 'sig']
        self._residuals: Dict[str, deque] = {
            nm: deque(maxlen=param_win) for nm in self._param_names}

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        x_p = self.F @ self.x
        P_p = self.F @ self.P @ self.F.T + self.Q
        return x_p, P_p

    def update(self, z_obs: np.ndarray,
               spread_noisy: bool = False) -> np.ndarray:
        x_p, P_p = self.predict()
        R = self.R_base * (KF_R_NOISY if spread_noisy else 1.0)
        S = self.H @ P_p @ self.H.T + R
        K = P_p @ self.H.T @ np.linalg.inv(S)
        innov  = z_obs - self.H @ x_p
        self.x = x_p + K @ innov
        self.P = (np.eye(self.n) - K @ self.H) @ P_p

        # 记录残差用于 Z-score
        for i, nm in enumerate(self._param_names):
            self._residuals[nm].append(float(innov[i]))

        # 自适应 Q：检查连续大 innovation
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
        # 更新 innovation 标准差（EWMA）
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

    def innovation_norm(self) -> float:
        """最新一次 innovation 的 L2 范数（用于跳过判断）。"""
        hist = list(self._residuals['a'])
        if not hist:
            return 0.0
        # 只取最新各维度值
        return float(np.sqrt(sum(
            list(self._residuals[nm])[-1] ** 2
            for nm in self._param_names
            if self._residuals[nm]
        )))

    def to_dict(self) -> dict:
        """序列化用于日间持久化。"""
        return {
            'x':           self.x.copy(),
            'P':           self.P.copy(),
            'Q':           self.Q.copy(),
            '_Q_base':     self._Q_base.copy(),
            '_innov_std':  self._innov_std.copy(),
            '_q_boosted':  self._q_boosted,
            'initialized': self.initialized,
        }

    @classmethod
    def from_dict(cls, d: dict, Q_diag=_KF_Q_DIAG,
                  R_diag=KF_R_BASE_DIAG) -> 'KalmanFilterSSVI_v2':
        obj = cls(Q_diag=Q_diag, R_diag=R_diag)
        obj.x            = d['x'].copy()
        obj.P            = d['P'].copy()
        obj.Q            = d['Q'].copy()
        obj._Q_base      = d['_Q_base'].copy()
        obj._innov_std   = d['_innov_std'].copy()
        obj._q_boosted   = d['_q_boosted']
        obj.initialized  = d['initialized']
        return obj


# ══════════════════════════════════════════════════════════════
#  自适应采样器
# ══════════════════════════════════════════════════════════════

class AdaptiveSampler:
    """
    维护上次触发时刻和上次 F 值，判断是否触发新一轮曲面计算。
    触发条件（满足任一）：
      (a) 距上次触发 ≥ T_max_sec
      (b) |ΔF/F| > DELTA_F_TRIGGER
    返回 (triggered, spread_noisy)
    """

    def __init__(self):
        self._last_trigger_t: Optional[pd.Timestamp] = None
        self._last_F: float = 0.0

    def check(self, t: pd.Timestamp, F: float,
              bid1_arr: np.ndarray, ask1_arr: np.ndarray) -> Tuple[bool, bool]:
        crossed = bool(np.any(bid1_arr > ask1_arr))
        if crossed:
            self._last_trigger_t = t
            self._last_F = F
            return False, True   # crossed market → 跳过本次拟合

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
#  VIX 分位数追踪器（自适应 Z 阈值）
# ══════════════════════════════════════════════════════════════

class VIXPercentileTracker:
    """
    追踪 ATM IV 在过去 VIX_RANK_WIN 交易日中的分位数。
    每日更新一次（取收盘 ATM IV）。
    """

    def __init__(self, window: int = VIX_RANK_WIN):
        self._daily_atm: deque = deque(maxlen=window)

    def update_daily(self, atm_iv: float):
        self._daily_atm.append(atm_iv)

    def percentile_rank(self, current_iv: float) -> float:
        if len(self._daily_atm) < 5:
            return 0.5
        arr = np.array(self._daily_atm)
        return float(np.mean(arr <= current_iv))

    def adaptive_z(self, current_iv: float) -> float:
        rank = self.percentile_rank(current_iv)
        return Z_BASE * (1.0 + 0.5 * rank)


# ══════════════════════════════════════════════════════════════
#  AR(1) 残差过滤器（Mispricing 半衰期过滤）
# ══════════════════════════════════════════════════════════════

class AR1Filter:
    """
    对每个合约维护 AR(1) 拟合：resid_t = β * resid_{t-1} + ε
    β̂ < AR1_BETA_MAX 表示均值回归速度足够，允许开仓。
    """

    def __init__(self):
        self._histories: Dict[str, deque] = {}

    def update(self, code: str, residual: float):
        if code not in self._histories:
            self._histories[code] = deque(maxlen=60)
        self._histories[code].append(residual)

    def beta(self, code: str) -> float:
        """估计 AR(1) beta。"""
        hist = list(self._histories.get(code, []))
        if len(hist) < 10:
            return 1.0  # 不足时保守返回 1（禁止开仓）
        y  = np.array(hist[1:])
        x  = np.array(hist[:-1])
        if x.std() < 1e-10:
            return 1.0
        beta_hat = np.cov(x, y)[0, 1] / (np.var(x) + 1e-10)
        return float(np.clip(beta_hat, -1.0, 2.0))

    def allow_entry(self, code: str) -> bool:
        return self.beta(code) < AR1_BETA_MAX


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
#  辅助：从快照取最近合约行
# ══════════════════════════════════════════════════════════════

def _get_valid(ms: pd.DataFrame, slot: int, cp: str) -> pd.DataFrame:
    return ms[
        (ms['exp_slot'] == slot) & (ms['call_put'] == cp)
        & ms['iv_calc'].notna() & (ms['iv_calc'] > 0)
        & ms['bid1'].notna() & (ms['bid1'] > 0)
        & ms['ask1'].notna() & (ms['ask1'] > 0)
        & ms['log_k'].notna()
    ].copy()


def _nearest_k(ms: pd.DataFrame, slot: int, cp: str,
               target_k: float) -> Optional[pd.Series]:
    cands = _get_valid(ms, slot, cp)
    if cands.empty:
        return None
    cands['_d'] = (cands['log_k'] - target_k).abs()
    return cands.sort_values('_d').iloc[0]


# ══════════════════════════════════════════════════════════════
#  五大交易模块 v2
# ══════════════════════════════════════════════════════════════

class LevelTrader_v2:
    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI_v2,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_a = kf.get_param_zscore('a')
        if abs(z_a) < adaptive_z:
            return None
        direction = 'sell' if z_a > 0 else 'buy'
        c = _nearest_k(ms, slot, 'C', 0.0)
        p = _nearest_k(ms, slot, 'P', 0.0)
        if c is None or p is None:
            return None
        px_c = float(c['bid1'] if direction == 'sell' else c['ask1'])
        px_p = float(p['bid1'] if direction == 'sell' else p['ask1'])
        return {
            'signal_type': 'Level', 'direction': direction,
            'z_score': z_a, 'slot': slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_c,
                 'delta_calc': float(c.get('delta_calc', 0.5) or 0.5),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': direction, 'qty': 1, 'px': px_p,
                 'delta_calc': float(p.get('delta_calc', -0.5) or -0.5),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }


class SkewnessTrader_v2:
    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI_v2,
                 adaptive_z: float, slot: int = 1) -> Optional[dict]:
        z_rho = kf.get_param_zscore('rho')
        if abs(z_rho) < adaptive_z:
            return None
        c_side = 'buy'  if z_rho > 0 else 'sell'
        p_side = 'sell' if z_rho > 0 else 'buy'
        c = _nearest_k(ms, slot, 'C',  OTM_TARGET_K)
        p = _nearest_k(ms, slot, 'P', -OTM_TARGET_K)
        if c is None or p is None:
            return None
        px_c = float(c['ask1'] if c_side == 'buy' else c['bid1'])
        px_p = float(p['ask1'] if p_side == 'buy' else p['bid1'])
        return {
            'signal_type': 'Skewness', 'direction': f'c_{c_side}_p_{p_side}',
            'z_score': z_rho, 'slot': slot,
            'legs': [
                {'cp': 'C', 'strike': c['strike_price'], 'delivery': c['delivery_date'],
                 'side': c_side, 'qty': 1, 'px': px_c,
                 'delta_calc': float(c.get('delta_calc', 0.3) or 0.3),
                 'code': str(c.get('securityCode', ''))},
                {'cp': 'P', 'strike': p['strike_price'], 'delivery': p['delivery_date'],
                 'side': p_side, 'qty': 1, 'px': px_p,
                 'delta_calc': float(p.get('delta_calc', -0.3) or -0.3),
                 'code': str(p.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }


class KurtosisTrader_v2:
    def generate(self, ms: pd.DataFrame, kf: KalmanFilterSSVI_v2,
                 adaptive_z: float, slot: int = 1,
                 cp: str = 'C', T_year: float = 1.0) -> Optional[dict]:
        if FREQ_MODE == '5min' and T_year < MIN_T_BUTTERFLY:
            return None
        z_b = kf.get_param_zscore('b')
        if abs(z_b) < adaptive_z:
            return None
        atm_side  = 'buy'  if z_b > 0 else 'sell'
        wing_side = 'sell' if z_b > 0 else 'buy'
        atm  = _nearest_k(ms, slot, cp, 0.0)
        wlo  = _nearest_k(ms, slot, cp, -OTM_TARGET_K)
        whi  = _nearest_k(ms, slot, cp,  OTM_TARGET_K)
        if atm is None or wlo is None or whi is None:
            return None
        px_atm = float(atm['ask1'] if atm_side  == 'buy' else atm['bid1'])
        px_wlo = float(wlo['ask1'] if wing_side == 'buy' else wlo['bid1'])
        px_whi = float(whi['ask1'] if wing_side == 'buy' else whi['bid1'])
        return {
            'signal_type': 'Kurtosis', 'direction': f'atm_{atm_side}_w_{wing_side}',
            'z_score': z_b, 'slot': slot,
            'legs': [
                {'cp': cp, 'strike': atm['strike_price'], 'delivery': atm['delivery_date'],
                 'side': atm_side, 'qty': 2, 'px': px_atm,
                 'delta_calc': float(atm.get('delta_calc', 0.5) or 0.5),
                 'code': str(atm.get('securityCode', ''))},
                {'cp': cp, 'strike': wlo['strike_price'], 'delivery': wlo['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_wlo,
                 'delta_calc': float(wlo.get('delta_calc', 0.2) or 0.2),
                 'code': str(wlo.get('securityCode', ''))},
                {'cp': cp, 'strike': whi['strike_price'], 'delivery': whi['delivery_date'],
                 'side': wing_side, 'qty': 1, 'px': px_whi,
                 'delta_calc': float(whi.get('delta_calc', 0.2) or 0.2),
                 'code': str(whi.get('securityCode', ''))},
            ],
            'n_comm_legs': 4,  # ATM×2 + 2 wings
        }


class TermStructureTrader_v2:
    def __init__(self, window: int = TS_SLOPE_WIN):
        self._slopes: deque = deque(maxlen=window)
        self._last_slope: float = 0.0

    def _theta(self, p: np.ndarray) -> float:
        a, b, rho, m, sig = p
        return float(a + b * sig * np.sqrt(max(1.0 - rho ** 2, 1e-8)))

    def update_and_signal(self, ms: pd.DataFrame,
                          kf1: KalmanFilterSSVI_v2, kf2: KalmanFilterSSVI_v2,
                          T1: float, T2: float,
                          adaptive_z: float) -> Optional[dict]:
        if not kf1.initialized or not kf2.initialized:
            return None
        if T1 <= 0 or T2 <= T1:
            return None
        slope = (self._theta(kf2.get_smoothed_params()) -
                 self._theta(kf1.get_smoothed_params())) / (T2 - T1)
        self._slopes.append(slope)
        self._last_slope = slope
        if len(self._slopes) < 5:
            return None
        arr = np.array(self._slopes)
        std = arr.std()
        if std < 1e-10:
            return None
        z_ts = float((arr[-1] - arr[:-1].mean()) / std)
        if abs(z_ts) < adaptive_z:
            return None
        near_side = 'sell' if z_ts > 0 else 'buy'
        far_side  = 'buy'  if z_ts > 0 else 'sell'
        c1 = _nearest_k(ms, 1, 'C', 0.0)
        if c1 is None:
            return None
        K  = c1['strike_price']
        far = ms[(ms['exp_slot'] == 2) & (ms['call_put'] == 'C')
                 & (ms['strike_price'] == K)
                 & ms['bid1'].notna() & (ms['bid1'] > 0)
                 & ms['ask1'].notna() & (ms['ask1'] > 0)]
        if far.empty:
            return None
        c2  = far.iloc[0]
        px1 = float(c1['bid1'] if near_side == 'sell' else c1['ask1'])
        px2 = float(c2['bid1'] if far_side  == 'sell' else c2['ask1'])
        return {
            'signal_type': 'TermStructure',
            'direction':   f'near_{near_side}_far_{far_side}',
            'z_score':     z_ts, 'slope': slope,
            'legs': [
                {'cp': 'C', 'strike': K, 'delivery': c1['delivery_date'],
                 'side': near_side, 'qty': 1, 'px': px1, 'slot': 1,
                 'delta_calc': float(c1.get('delta_calc', 0.5) or 0.5),
                 'code': str(c1.get('securityCode', ''))},
                {'cp': 'C', 'strike': K, 'delivery': c2['delivery_date'],
                 'side': far_side, 'qty': 1, 'px': px2, 'slot': 2,
                 'delta_calc': float(c2.get('delta_calc', 0.5) or 0.5),
                 'code': str(c2.get('securityCode', ''))},
            ],
            'n_comm_legs': 2,
        }

    def current_zscore(self) -> float:
        if len(self._slopes) < 5:
            return 0.0
        arr = np.array(self._slopes)
        std = arr.std()
        if std < 1e-10:
            return 0.0
        return float((arr[-1] - arr[:-1].mean()) / std)


class MispricingTrader_v2:
    def __init__(self, contract_tracker: ContractZScoreTracker,
                 ar1_filter: AR1Filter):
        self._ct  = contract_tracker
        self._ar1 = ar1_filter
        # N_max_per_contract 计数
        self._open_count: Dict[str, int] = {}

    def notify_open(self, code: str):
        self._open_count[code] = self._open_count.get(code, 0) + 1

    def notify_close(self, code: str):
        self._open_count[code] = max(0, self._open_count.get(code, 0) - 1)

    def scan(self, ms: pd.DataFrame,
             kf_by_slot: Dict[int, KalmanFilterSSVI_v2],
             T_by_slot: Dict[int, float],
             adaptive_z: float,
             slot: int = 1) -> List[dict]:
        kf = kf_by_slot.get(slot)
        T  = T_by_slot.get(slot, 0.0)
        if kf is None or not kf.initialized or T <= 0:
            return []
        params = kf.get_smoothed_params()
        signals = []
        cands = _get_valid(ms, slot, 'C').append(
            _get_valid(ms, slot, 'P'), ignore_index=True
        ) if hasattr(pd.DataFrame, 'append') else pd.concat(
            [_get_valid(ms, slot, 'C'), _get_valid(ms, slot, 'P')], ignore_index=True)

        for _, row in cands.iterrows():
            k      = float(row['log_k'])
            iv_act = float(row['iv_calc'])
            iv_th  = float(svi_iv_arr(np.array([k]), params, T)[0])
            if np.isnan(iv_th) or iv_th <= 0:
                continue
            residual = iv_act - iv_th
            code     = str(row.get('securityCode',
                                    f"{row['call_put']}{int(row['strike_price'])}"))

            # AR(1) 半衰期过滤
            self._ar1.update(code, residual)
            if not self._ar1.allow_entry(code):
                continue

            z = self._ct.update(code, residual)
            if abs(z) < adaptive_z:
                continue

            # 残差必须覆盖 bid-ask 价差（IV 空间）
            mid = (float(row['bid1']) + float(row['ask1'])) / 2.0
            if mid <= 0:
                continue
            vega_v = float(row.get('vega_calc', np.nan) or np.nan)
            if pd.notna(vega_v) and vega_v > 0:
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / (vega_v * CONTRACT_MULT)
            else:
                spread_iv = (float(row['ask1']) - float(row['bid1'])) / mid * iv_act
            if abs(residual) < spread_iv:
                continue

            # N_max_per_contract 限制
            if self._open_count.get(code, 0) >= N_MAX_PER_CONTRACT:
                continue

            direction = 'sell' if residual > 0 else 'buy'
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
                     'delta_calc': float(row.get('delta_calc', 0.5) or 0.5),
                     'code': code},
                ],
                'n_comm_legs': 1,
            })
        signals.sort(key=lambda s: abs(s['z_score']), reverse=True)
        return signals[:3]  # 每次最多取 top 3


# ══════════════════════════════════════════════════════════════
#  纯期权 Delta 对冲器
# ══════════════════════════════════════════════════════════════

class OptionDeltaHedger:
    """
    计算全组合净 Delta，从当前快照筛选合适对冲合约，
    用最小期权数量调整 |net_delta| < HEDGE_DELTA_TARGET。
    """

    def compute_net_delta(self, positions: Dict[int, dict]) -> float:
        net = 0.0
        for pos in positions.values():
            for leg in pos['legs']:
                sign  = 1 if leg['side'] == 'buy' else -1
                net  += sign * leg.get('delta_calc', 0.5) * leg.get('qty', 1)
        return net

    def select_hedge_contract(self, ms: pd.DataFrame,
                               net_delta: float,
                               kf_by_slot: Dict[int, KalmanFilterSSVI_v2],
                               T_by_slot: Dict[int, float],
                               open_codes: set) -> Optional[pd.Series]:
        """筛选 delta 方向正确、价差最窄、IV 偏离合理的合约。"""
        need_cp = 'C' if net_delta < 0 else 'P'
        cands_list = []
        for slot in [1, 2]:
            cands_list.append(_get_valid(ms, slot, need_cp))
        if not cands_list:
            return None
        cands = pd.concat(cands_list, ignore_index=True)
        if cands.empty:
            return None

        # 过滤
        cands = cands[
            (cands['T_year'] > MIN_T_HEDGE)
            & cands['securityCode'].apply(lambda c: c not in open_codes)
        ].copy()
        if cands.empty:
            return None

        # IV 偏离过滤
        valid_rows = []
        for _, row in cands.iterrows():
            slot = int(row.get('exp_slot', 1))
            kf   = kf_by_slot.get(slot)
            T    = T_by_slot.get(slot, 0.0)
            if kf is None or not kf.initialized or T <= 0:
                continue
            k      = float(row['log_k'])
            iv_th  = float(svi_iv_arr(np.array([k]), kf.get_smoothed_params(), T)[0])
            if np.isnan(iv_th) or iv_th <= 0:
                continue
            iv_dev = abs(float(row['iv_calc']) / iv_th - 1.0)
            if iv_dev > HEDGE_IV_DEV_MAX:
                continue
            mid    = (float(row['bid1']) + float(row['ask1'])) / 2.0
            if mid <= 0:
                continue
            rel_sp = (float(row['ask1']) - float(row['bid1'])) / mid
            if rel_sp > HEDGE_SPREAD_MAX:
                continue
            valid_rows.append((rel_sp, row))

        if not valid_rows:
            return None
        valid_rows.sort(key=lambda x: x[0])
        return valid_rows[0][1]


# ══════════════════════════════════════════════════════════════
#  回测引擎
# ══════════════════════════════════════════════════════════════

def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


def _cap_needed_fix(legs: list) -> float:
    """修正版保证金：sum(腿价格) × mult × margin_ratio + comm。"""
    total_px = sum(leg['px'] * leg.get('qty', 1) for leg in legs)
    return total_px * CONTRACT_MULT * MARGIN_RATIO + COMMISSION_PER_LEG * sum(
        leg.get('qty', 1) for leg in legs)


def _notional(legs: list) -> float:
    return sum(leg['px'] * leg.get('qty', 1) for leg in legs) * CONTRACT_MULT


def run_backtest():
    # ── 1. 枚举日期 ──────────────────────────────────────────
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

    # ── 2. 跳空预计算（首日读取各日收盘/开盘价）────────────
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
            if not tmp.empty:
                daily_open_F[td]  = float(tmp['F'].dropna().iloc[0]) if tmp['F'].notna().any() else np.nan
                daily_close_F[td] = float(tmp['F'].dropna().iloc[-1]) if tmp['F'].notna().any() else np.nan
        except Exception:
            pass
    for i in range(1, len(all_trade_dates)):
        td   = all_trade_dates[i]
        prev = all_trade_dates[i - 1]
        c_p  = daily_close_F.get(prev, np.nan)
        o_n  = daily_open_F.get(td, np.nan)
        if pd.notna(c_p) and pd.notna(o_n) and c_p > 0:
            jump_map[td] = float((o_n - c_p) / c_p)

    # ── 3. 强平窗口预计算 ─────────────────────────────────
    print('[3/9] 预计算强平窗口...')
    all_delivery_dates: set = set()
    for fp in files_by_date.values():
        try:
            tmp = pd.read_parquet(fp, columns=['delivery_date'])
            all_delivery_dates.update(pd.to_datetime(tmp['delivery_date']).dt.normalize().unique())
        except Exception:
            pass

    fc_window_start: Dict[pd.Timestamp, pd.Timestamp] = {}
    for dd_n in all_delivery_dates:
        tds_before = [td for td in all_trade_dates if td <= dd_n]
        if len(tds_before) >= FORCE_CLOSE_DAYS:
            fc_td = tds_before[-FORCE_CLOSE_DAYS]
            fc_window_start[dd_n] = pd.Timestamp(
                fc_td.year, fc_td.month, fc_td.day, 14, 0, 0)

    # ── 4. 初始化状态 ─────────────────────────────────────
    print('[4/9] 初始化 Kalman 滤波器和交易模块...')
    kf: Dict[int, KalmanFilterSSVI_v2] = {1: KalmanFilterSSVI_v2(), 2: KalmanFilterSSVI_v2()}
    T_by_slot: Dict[int, float] = {1: 0.0, 2: 0.0}

    sampler   = AdaptiveSampler()
    vix_track = VIXPercentileTracker()
    ct        = ContractZScoreTracker()
    ar1       = AR1Filter()

    lv  = LevelTrader_v2()
    sk  = SkewnessTrader_v2()
    ku  = KurtosisTrader_v2()
    ts  = TermStructureTrader_v2()
    mp  = MispricingTrader_v2(ct, ar1)
    hedger = OptionDeltaHedger()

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
    last_rebalance_t: Optional[pd.Timestamp] = None
    signal_counts = {k: 0 for k in ['Level', 'Skewness', 'Kurtosis', 'TermStructure', 'Mispricing']}
    open_counts   = {k: 0 for k in signal_counts}

    # 研究模式：IC 记录
    ic_records: list = [] if RESEARCH_MODE else None

    # 并行拟合 executor
    executor = ProcessPoolExecutor(max_workers=2) if PARALLEL_FIT else None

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
        cap  = _cap_needed_fix(legs)
        if cap > available_cash:
            return False
        pos_counter    += 1
        available_cash -= cap
        capital_used   += cap
        notional = _notional(legs)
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
            'notional':    notional,
        }
        return True

    def _close_trade(pid: int, t: pd.Timestamp, ms: pd.DataFrame,
                     reason: str) -> Optional[dict]:
        nonlocal available_cash, capital_used
        pos = positions.pop(pid, None)
        if pos is None:
            return None
        gross = 0.0
        close_pxs = []
        for leg in pos['legs']:
            rows = ms[
                (ms['call_put'] == leg['cp'])
                & (ms['strike_price'] == leg['strike'])
                & (ms['delivery_date'] == leg['delivery'])
                & ms['bid1'].notna() & (ms['bid1'] > 0)
                & ms['ask1'].notna() & (ms['ask1'] > 0)
            ]
            if rows.empty:
                cpx = leg['px']
            else:
                r   = rows.iloc[0]
                # 平仓反向：开仓 buy → 平仓卖（吃 bid1）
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

    # ── 5. 主循环（逐日流式） ─────────────────────────────
    print('[5/9] 执行回测主循环（逐日流式，事件驱动）...')
    total_snaps = 0

    for day_idx, td in enumerate(all_trade_dates):
        fp = files_by_date[td]
        try:
            day_df = pd.read_parquet(fp)
        except Exception as e:
            print(f'  ⚠ 读取失败 {fp.name}: {e}')
            continue

        # 预处理：过滤 + float32 + 解析 BS 字段
        day_df = day_df[
            (day_df['snap_quality'] == 'ok')
            & day_df['exp_slot'].isin([1, 2])
            & day_df['bid1'].notna() & (day_df['bid1'] > 0)
            & day_df['ask1'].notna() & (day_df['ask1'] > 0)
            & day_df['F'].notna() & (day_df['F'] > 0)
            & day_df['T_year'].notna() & (day_df['T_year'] > 0)
        ].copy()
        if day_df.empty:
            continue

        day_df['snap_time']     = pd.to_datetime(day_df['snap_time'])
        day_df['delivery_date'] = pd.to_datetime(day_df['delivery_date'])
        day_df['log_k']         = np.log(
            (day_df['strike_price'] / day_df['F']).clip(0.5, 2.0)).astype(np.float32)

        # 使用数据中已有 iv（snap_quality=='ok' 已保证可信），避免重复牛顿法
        # 若 iv 缺失则解析计算
        if 'iv' not in day_df.columns or day_df['iv'].isna().mean() > 0.3:
            day_df = compute_bs_fields(day_df)
            day_df.rename(columns={'iv_calc': 'iv_use',
                                   'delta_calc': 'delta_calc',
                                   'vega_calc': 'vega_calc'}, inplace=True)
        else:
            day_df['iv_use']     = day_df['iv'].astype(np.float32)
            day_df['delta_calc'] = day_df['delta'].astype(np.float32) if 'delta' in day_df else np.nan
            day_df['vega_calc']  = day_df['vega'].astype(np.float32) if 'vega' in day_df else np.nan
        day_df['iv_calc'] = day_df['iv_use']  # 统一列名供后续代码使用

        # 跳空冷却
        if td not in jump_cooldown_until:
            gap = abs(jump_map.get(td, 0.0))
            cd  = (JUMP_COOLDOWN_STRONG if gap >= JUMP_THRESHOLD_STRONG
                   else JUMP_COOLDOWN_WEAK  if gap >= JUMP_THRESHOLD_WEAK
                   else 300)
            jump_cooldown_until[td] = (pd.Timestamp(td.year, td.month, td.day, 9, 30, 0)
                                       + pd.Timedelta(seconds=cd))

        # VIX 分位数日更新（取当日收盘 ATM IV）
        atm_rows = day_df[day_df['log_k'].abs() < 0.01]
        if not atm_rows.empty and 'iv_calc' in day_df:
            vix_track.update_daily(float(atm_rows['iv_calc'].median()))

        all_snaps = sorted(day_df['snap_time'].unique())
        gb_day    = day_df.groupby('snap_time', sort=False)
        total_snaps += len(all_snaps)

        for snap_t in all_snaps:
            ms      = gb_day.get_group(snap_t)
            snap_pnl = 0.0

            # 当前 F 和 index price
            F_vals  = ms['F'].dropna()
            F_now   = float(F_vals.median()) if len(F_vals) > 0 else 0.0

            # ── A: 标记强平 ──────────────────────────────
            for pid, pos in list(positions.items()):
                for leg in pos['legs']:
                    dd_n     = pd.Timestamp(leg['delivery']).normalize()
                    fc_start = fc_window_start.get(dd_n)
                    if fc_start is not None and snap_t >= fc_start:
                        force_pending.add(pid)
                        no_open_dates.add(dd_n)
                        break

            # ── B: 强平执行 ──────────────────────────────
            for pid in list(force_pending):
                if pid not in positions:
                    force_pending.discard(pid)
                    continue
                rec = _close_trade(pid, snap_t, ms, 'force_close')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']
                    force_pending.discard(pid)

            # ── C: Stop-loss 检查 ─────────────────────────
            sl_pids = []
            for pid, pos in positions.items():
                if pid in force_pending:
                    continue
                # 估算当前浮动亏损
                cur_loss = 0.0
                for leg in pos['legs']:
                    rows = ms[
                        (ms['call_put'] == leg['cp'])
                        & (ms['strike_price'] == leg['strike'])
                        & (ms['delivery_date'] == leg['delivery'])
                    ]
                    if rows.empty:
                        continue
                    r      = rows.iloc[0]
                    mid_px = (float(r['bid1']) + float(r['ask1'])) / 2.0
                    if leg['side'] == 'buy':
                        cur_loss += (mid_px - leg['px']) * CONTRACT_MULT * leg.get('qty', 1)
                    else:
                        cur_loss += (leg['px'] - mid_px) * CONTRACT_MULT * leg.get('qty', 1)
                if cur_loss < -STOP_LOSS_FRAC * pos['notional']:
                    sl_pids.append(pid)
            for pid in sl_pids:
                if pid not in positions:
                    continue
                rec = _close_trade(pid, snap_t, ms, 'stop_loss')
                if rec:
                    closed_trades.append(rec)
                    snap_pnl += rec['net_pnl']

            # ── D: 自适应采样 + KF 更新 ──────────────────
            b1_all = ms['bid1'].fillna(0).values
            a1_all = ms['ask1'].fillna(0).values
            triggered, spread_noisy = sampler.check(snap_t, F_now, b1_all, a1_all)

            if triggered:
                fit_args = {}
                for slot in [1, 2]:
                    sl_df = ms[
                        (ms['exp_slot'] == slot)
                        & ms['iv_calc'].notna() & (ms['iv_calc'] > 0)
                        & ms['log_k'].notna()
                        & (ms['log_k'] >= np.log(KF_LO)) & (ms['log_k'] <= np.log(KF_HI))
                        & ms['bid1_volume'].notna() & (ms['bid1_volume'] > 0)
                    ].copy()
                    if len(sl_df) < SVI_MIN_POINTS:
                        continue
                    T_s = float(sl_df['T_year'].median())
                    if T_s <= 0:
                        continue
                    T_by_slot[slot] = T_s
                    k_arr  = sl_df['log_k'].values.astype(np.float64)
                    iv_arr = sl_df['iv_calc'].values.astype(np.float64)
                    vg_arr = sl_df['vega_calc'].fillna(0.0).values.astype(np.float64)
                    w_arr  = np.where(vg_arr > 0, vg_arr, 0.01)
                    x0_hot = kf[slot].get_smoothed_params() if kf[slot].initialized else None
                    other_slot    = 2 if slot == 1 else 1
                    params_other  = (kf[other_slot].get_smoothed_params()
                                     if kf[other_slot].initialized else None)
                    other_is_near = (slot == 2)
                    fit_args[slot] = (slot, k_arr, iv_arr, T_s, w_arr, x0_hot,
                                      None, params_other, other_is_near)

                # 并行 or 串行拟合
                fit_results: Dict[int, Optional[np.ndarray]] = {}
                if PARALLEL_FIT and executor and len(fit_args) == 2:
                    futs = {executor.submit(_fit_worker, args): slot
                            for slot, args in fit_args.items()}
                    for fut in as_completed(futs):
                        sl, p = fut.result()
                        fit_results[sl] = p
                else:
                    for slot, args in fit_args.items():
                        _, p = _fit_worker(args)
                        fit_results[slot] = p

                for slot, p_obs in fit_results.items():
                    if p_obs is None:
                        continue
                    # 跳过判断：innovation norm < ε_skip 且 KF 已初始化
                    if kf[slot].initialized:
                        innov_norm = float(np.linalg.norm(p_obs - kf[slot].get_smoothed_params()))
                        if innov_norm < EPSILON_SKIP:
                            continue  # 沿用 KF 预测值，不更新
                    kf[slot].update(p_obs, spread_noisy=spread_noisy)

            # ── E: Z-score 回归平仓 ───────────────────────
            if kf[1].initialized:
                exit_pids = []
                for pid, pos in positions.items():
                    if pid in force_pending:
                        continue
                    st   = pos['signal_type']
                    z_ex = Z_EXIT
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
                    if z_now < z_ex:
                        exit_pids.append(pid)
                for pid in exit_pids:
                    if pid not in positions:
                        continue
                    rec = _close_trade(pid, snap_t, ms, 'z_exit')
                    if rec:
                        closed_trades.append(rec)
                        snap_pnl += rec['net_pnl']

            # ── F: Delta 对冲 / Rebalancing ───────────────
            if kf[1].initialized and positions:
                do_rebalance = False
                net_delta = hedger.compute_net_delta(positions)
                if abs(net_delta) > HEDGE_DELTA_TRIGGER:
                    do_rebalance = True
                if (last_rebalance_t is not None
                        and (snap_t - last_rebalance_t).total_seconds() > REBALANCE_MAX_SEC):
                    do_rebalance = True
                if do_rebalance and abs(net_delta) > HEDGE_DELTA_TARGET:
                    open_codes = {leg.get('code', '')
                                  for pos in positions.values()
                                  for leg in pos['legs']}
                    hedge_row = hedger.select_hedge_contract(
                        ms, net_delta, kf, T_by_slot, open_codes)
                    if hedge_row is not None:
                        # 用单口期权对冲，建立临时对冲仓位
                        h_cp    = str(hedge_row['call_put'])
                        h_delta = float(hedge_row.get('delta_calc', 0.5) or 0.5)
                        h_side  = 'buy' if (net_delta < 0 and h_delta > 0
                                            or net_delta > 0 and h_delta < 0) else 'sell'
                        h_px    = float(hedge_row['ask1'] if h_side == 'buy'
                                        else hedge_row['bid1'])
                        h_sig   = {
                            'signal_type': 'HedgeLeg',
                            'direction':   f'hedge_{h_side}',
                            'z_score':     0.0,
                            'legs': [{'cp': h_cp,
                                      'strike': hedge_row['strike_price'],
                                      'delivery': hedge_row['delivery_date'],
                                      'side': h_side, 'qty': 1, 'px': h_px,
                                      'delta_calc': h_delta,
                                      'code': str(hedge_row.get('securityCode', ''))}],
                            'n_comm_legs': 1,
                        }
                        _open_trade(snap_t, h_sig)
                        last_rebalance_t = snap_t

            # ── G: 新开仓 ─────────────────────────────────
            if triggered and _can_open(snap_t) and kf[1].initialized:
                atm_iv_now = float(
                    ms[ms['log_k'].abs() < 0.01]['iv_calc'].median()
                ) if 'iv_calc' in ms else 0.2
                adap_z = vix_track.adaptive_z(atm_iv_now)

                new_sigs = []
                # Level
                sig = lv.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Level'] += 1
                    new_sigs.append(sig)
                # Skewness
                sig = sk.generate(ms, kf[1], adap_z, slot=1)
                if sig:
                    signal_counts['Skewness'] += 1
                    new_sigs.append(sig)
                # Kurtosis
                for cp_try in ['C', 'P']:
                    sig = ku.generate(ms, kf[1], adap_z, slot=1, cp=cp_try,
                                      T_year=T_by_slot.get(1, 0.0))
                    if sig:
                        signal_counts['Kurtosis'] += 1
                        new_sigs.append(sig)
                        break
                # TermStructure
                if kf[2].initialized:
                    sig = ts.update_and_signal(ms, kf[1], kf[2],
                                               T_by_slot.get(1, 0.0),
                                               T_by_slot.get(2, 0.0),
                                               adap_z)
                    if sig:
                        signal_counts['TermStructure'] += 1
                        new_sigs.append(sig)
                # Mispricing
                m_sigs = mp.scan(ms, kf, T_by_slot, adap_z, slot=1)
                if m_sigs:
                    signal_counts['Mispricing'] += 1
                    new_sigs.append(m_sigs[0])

                for sig in new_sigs:
                    if not _can_open(snap_t):
                        break
                    valid = True
                    for leg in sig['legs']:
                        dd_n = pd.Timestamp(leg['delivery']).normalize()
                        if dd_n in no_open_dates:
                            valid = False; break
                        tds_left = len([x for x in all_trade_dates
                                        if td <= x <= dd_n])
                        if tds_left < NO_OPEN_DAYS:
                            valid = False; break
                    if not valid:
                        continue
                    if _open_trade(snap_t, sig):
                        open_counts[sig['signal_type']] += 1

                # 研究模式 IC 记录
                if RESEARCH_MODE and ic_records is not None and kf[1].initialized:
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

    # 期末清仓
    last_td  = all_trade_dates[-1]
    last_fp  = files_by_date[last_td]
    last_day = pd.read_parquet(last_fp)
    last_day = last_day[(last_day['snap_quality'] == 'ok')
                        & last_day['exp_slot'].isin([1, 2])].copy()
    if not last_day.empty:
        last_day['snap_time']     = pd.to_datetime(last_day['snap_time'])
        last_day['delivery_date'] = pd.to_datetime(last_day['delivery_date'])
        last_day['iv_calc']       = last_day.get('iv', pd.Series(dtype=float))
        ms_last = last_day[last_day['snap_time'] == last_day['snap_time'].max()]
        for pid in list(positions.keys()):
            rec = _close_trade(pid, ms_last['snap_time'].iloc[0], ms_last, 'end_of_data')
            if rec:
                closed_trades.append(rec)
                daily_pnl[last_td] = daily_pnl.get(last_td, 0.0) + rec['net_pnl']

    if executor:
        executor.shutdown(wait=False)

    # ── 6. 统计输出 ────────────────────────────────────────
    print(f'\n[6/9] 统计输出...')
    print(f'  总快照数：{total_snaps:,}  信号触发：{signal_counts}')
    print(f'  开仓统计：{open_counts}')

    trades_df = pd.DataFrame(closed_trades)
    if trades_df.empty:
        print('  ⚠ 无成交记录')
        return

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['close_date'] = trades_df['close_time'].dt.normalize()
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
    print(f' Backtest 6.1.2  |  KF-SSVI 曲面套利 低频版 [{FREQ_MODE}]  |  {RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  模式：{"研究" if RESEARCH_MODE else "执行"}  频率：{FREQ_MODE}  并行拟合：{PARALLEL_FIT}')
    print(f'  执行：买用卖一(ask1) / 卖用买一(bid1)')
    print(f'  Z_ENTRY=自适应(基准{Z_BASE})  Z_EXIT={Z_EXIT}  参数窗口={PARAM_WIN}')
    print(f'  笔数：{len(trades_df)}  '
          f'(L={open_counts["Level"]} Sk={open_counts["Skewness"]} '
          f'Ku={open_counts["Kurtosis"]} TS={open_counts["TermStructure"]} '
          f'Mp={open_counts["Mispricing"]})')
    print(f'  净利：{total:,.0f}  毛利：{trades_df["gross_pnl"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{wr:.1%}  Sharpe(日)：{sharpe:.3f}  MaxDD：{max_dd:,.0f}')
    pf = (trades_df.loc[wm, 'net_pnl'].sum()
          / abs(trades_df.loc[~wm, 'net_pnl'].sum())
          if (~wm).any() and trades_df.loc[~wm, 'net_pnl'].sum() != 0 else np.inf)
    print(f'  盈亏比：{pf:.2f}  年化（初）：{ann_r:.2f}%')

    print('\n  按策略类型：')
    for st, g in trades_df.groupby('signal_type'):
        wr_s = (g['net_pnl'] > 0).mean()
        print(f'    {st:15s}: {len(g):3d}笔  净利={g["net_pnl"].sum():>9,.0f}  '
              f'胜率={wr_s:.0%}  均持{g["hold_sec"].mean()/60:.1f}min')

    print('\n  月度绩效：')
    for m, row in trades_df.groupby('month').agg(
            n=('net_pnl', 'count'), pnl=('net_pnl', 'sum'),
            wr=('net_pnl', lambda x: (x > 0).mean())).iterrows():
        print(f'    {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    trades_df.sort_values('open_time').to_csv(
        _out('trades.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out("trades.csv").name}')

    # ── 7. 研究模式：IC 表 + AR(1) 分布 ──────────────────
    if RESEARCH_MODE and ic_records:
        print('[7/9] 研究模式输出...')
        ic_df = pd.DataFrame(ic_records)
        ic_df.to_csv(_out('ic_log.csv'), index=False, encoding='utf-8-sig')

        # 研究输出：AR(1) beta 分布
        ar1_rows = []
        for code, hist in ar1._histories.items():
            if len(hist) >= 10:
                b  = ar1.beta(code)
                hl = (-np.log(2) / np.log(abs(b) + 1e-10)
                      if 0 < abs(b) < 1.0 else np.nan)
                ar1_rows.append({'code': code, 'beta': b, 'half_life_snaps': hl})
        if ar1_rows:
            ar1_df = pd.DataFrame(ar1_rows).sort_values('beta')
            ar1_df.to_csv(_out('ar1_halflife.csv'), index=False, encoding='utf-8-sig')
            print(f'  AR(1) beta 分布：均值={ar1_df["beta"].mean():.3f}  '
                  f'中位数={ar1_df["beta"].median():.3f}  '
                  f'beta<0.9 比例={( ar1_df["beta"] < 0.9).mean():.1%}')
        print(f'  IC 记录：{len(ic_df)} 条')
    else:
        print('[7/9] 非研究模式，跳过 IC / AR(1) 输出')

    # ── 8. KF 状态持久化 ──────────────────────────────────
    print('[8/9] 持久化 KF 状态...')
    with open(KF_STATE_FILE, 'wb') as f:
        pickle.dump({slot: kf[slot].to_dict() for slot in [1, 2]}, f)
    print(f'  → {KF_STATE_FILE.name}')

    # ── 9. 图表 ────────────────────────────────────────────
    print('[9/9] 绘制图表...')
    C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_DARK = '#2c3e50'; C_GRAY = '#95a5a6'

    fig = plt.figure(figsize=(18, 16))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.48, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl >= 0), alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl < 0), alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(dd.index, dd, 0, alpha=0.2, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.1.2 [{FREQ_MODE}]  Sharpe={sharpe:.2f}  MaxDD={max_dd:,.0f}',
                  fontsize=12)
    ax1.set_ylabel('元'); ax1.legend(loc='upper left', fontsize=9)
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
    ax3.hist(trades_df['net_pnl'], bins=40, color=C_DARK, alpha=0.7, edgecolor='white')
    ax3.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax3.axvline(trades_df['net_pnl'].mean(), color=C_GREEN, lw=1.2, ls='--',
                label=f'均值={trades_df["net_pnl"].mean():.0f}')
    ax3.set_title('单笔 PnL 分布'); ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[2, 0])
    tp = trades_df.groupby('signal_type')['net_pnl'].sum()
    ax4.bar(tp.index, tp.values,
            color=[C_GREEN if v >= 0 else C_RED for v in tp], alpha=0.8)
    ax4.set_title('各策略层净利'); ax4.tick_params(axis='x', rotation=20)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(trades_df['hold_sec'] / 60, bins=30, color=C_DARK, alpha=0.7, edgecolor='white')
    ax5.set_xlabel('持仓分钟'); ax5.set_title('持仓时间分布')

    ax6 = fig.add_subplot(gs[3, 0])
    for st, g in trades_df.groupby('signal_type'):
        cum = g.sort_values('close_time')['net_pnl'].cumsum()
        ax6.plot(range(len(cum)), cum.values, label=st, alpha=0.8)
    ax6.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax6.set_title('各策略累计净利'); ax6.legend(fontsize=7)

    ax7 = fig.add_subplot(gs[3, 1])
    cr_df = trades_df.groupby('close_reason')['net_pnl'].agg(['count', 'sum'])
    ax7.bar(cr_df.index, cr_df['sum'].values,
            color=[C_GREEN if v >= 0 else C_RED for v in cr_df['sum']], alpha=0.8)
    ax7.set_title('平仓原因净利'); ax7.tick_params(axis='x', rotation=20)

    fig.suptitle(
        f'Backtest 6.1.2 — KF-SSVI 五维曲面套利 [{FREQ_MODE}]  |  {RUN_TS}\n'
        f'净利={total:,.0f}元  胜率={wr:.1%}  笔数={len(trades_df)}  年化={ann_r:.1f}%',
        fontsize=12, y=1.01)
    fig.savefig(_out('report.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {_out("report.png").name}')
    print(f'\n[完成] 所有输出在 {OUT_DIR}')


# ══════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    run_backtest()
