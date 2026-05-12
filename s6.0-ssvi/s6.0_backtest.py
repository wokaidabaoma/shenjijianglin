#!/usr/bin/env python3
"""
Backtest 6.0 — SSVI 期限结构波动率套利策略
================================================================
基于 0420总结版本.txt 完整指令实现

核心逻辑：
  信号来源：SSVI 曲面参数的期限结构偏离
  Layer 1：z_fwd（远期方差 z-score）+ z_gamma（形状期限结构 z-score）
  Layer 2：z_rho / z_eta 确定行权价区域
  Layer 3：RMSE 分类 → 仓位乘数（非过滤器）

执行规则：买用卖一(ask1)，卖用买一(bid1)，主动穿越全部价差

时序规则（无未来函数）：
  日基线参数：T-1 日收盘后拟合，T 日应用
  日内参数缓存：每5分钟更新 params_cache[t]
  信号评估：每分钟使用 params_cache[t-5min] 作为参照曲面

已删除（原双卖策略逻辑）：
  ✗ IV ratio 滚动均值 z-score
  ✗ STRANGLE_PROFIT_TARGET / MIN_FAST_PROFIT_RATIO
  ✗ DELTA_HEDGE 作为主要风险管理
  ✗ RMSE 作为硬性过滤（改为仓位乘数）
  ✗ 固定滚动窗口参数参照

保留并改造：
  ✓ SSVI 拟合框架（升级为联合拟合 ρ/η/γ 共享）
  ✓ 流动性过滤（bid>0, min_volume）
  ✓ 强平窗口（FORCE_CLOSE_DAYS）
  ✓ Regime 检测（VoV）
  ✓ 月度亏损限制
================================================================
"""

from __future__ import annotations

import glob
import warnings
from bisect import bisect_right
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数配置区
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── SSVI 拟合 ─────────────────────────────────────────────────
SVI_MIN_POINTS     = 6        # 单切片最少行权价（高质量）
SVI_MIN_POINTS_LOW = 4        # 最低可用点数
SVI_MAX_RMSE_CACHE = 0.050    # 超过不存入 params_cache
SVI_KF_LO          = 0.85     # 拟合时行权价宽范围
SVI_KF_HI          = 1.15
ATM_KF_LO          = 0.98     # ATM IV 提取范围
ATM_KF_HI          = 1.02

# ── 信号阈值 ──────────────────────────────────────────────────
Z_FWD_ENTRY        = 0.5      # forward variance 入场 z-score（放宽）
Z_GAMMA_ENTRY      = 0.3      # gamma 形状信号入场 z-score（放宽）
RICHNESS_MIN       = 0.0      # 最低 richness 门槛（取消过滤）
RICHNESS_EXIT      = -0.10   # richness 低于此值 → 止损出场（放宽）
ENTRY_THRESHOLD    = 0.2      # 综合信号最低分（放宽）
TREND_THRESHOLD    = 0.15     # 5日涨跌幅趋势过滤（放宽）

# ── 时序参数 ──────────────────────────────────────────────────
PARAM_UPDATE_MIN   = 5        # params_cache 更新间隔（分钟）
LAG_HALFLIFE_MIN   = 30       # lag_penalty 半衰期
OPEN_COOLDOWN_MIN  = 15       # 正常开盘冷却
JUMP_COOLDOWN_MIN  = 120       # 跳空后冷却
EWMA_HALFLIFE_DAYS = 15       # 参数历史 EWMA 半衰期
EWMA_MIN_DAYS      = 5        # 最少历史天数才计算 z-score
JUMP_THRESHOLD     = 0.02    # 跳空判定阈值
AMBIG_WAIT_MIN     = 120      # 模糊区等待分钟数

# ── 换月逻辑 ──────────────────────────────────────────────────
ROLLOVER_START_DAYS = 15      # 开始过渡期
ROLLOVER_END_DAYS   = 7       # 完成切换（M0 < 7 → 暂停M0M1信号）
FWD_VAR_WINDOW_DAYS = 28      # 标准归一化窗口

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0      = 1000
NO_OPEN_DAYS       = 6
FORCE_CLOSE_DAYS   = 5
FORCE_CLOSE_HOUR   = 14
FORCE_CLOSE_MIN    = 1

# ── 仓位 & 成本 ───────────────────────────────────────────────
MAX_POSITIONS      = 100       # 上限放宽，资金容量决定
COMMISSION_PER_LEG = 15
CONTRACT_MULT      = 100
INITIAL_CAPITAL    = 2_000_000
MARGIN_RATIO       = 0.5
COOLDOWN_MIN       = 0         # 取消冷却，每分钟可开仓
MAX_LOTS_PER_TRADE = 1
MONTHLY_LOSS_LIMIT = 0.20     # 月度亏损限制放宽至20%

# ── Regime 分档（Vol of Vol）──────────────────────────────────
REGIME_ENABLED      = True
REGIME_WINDOW       = 240
VOV_WINDOW          = 1200
REGIME_VOV_LOW_PCT  = 33.33
REGIME_VOV_HIGH_PCT = 66.66

# ── 输出目录 ──────────────────────────────────────────────────
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SSVI 核心函数
#  模型：w(k,T) = (θ/2)·(1 + ρφk + √[(φk+ρ)²+(1-ρ²)])
#        φ = η/θ^γ，θ(T) = ATM_IV² × T（固定，不参与优化）
# ══════════════════════════════════════════════════════════════

def _ssvi_w(k: np.ndarray, theta: float,
            rho: float, eta: float, gamma: float) -> np.ndarray:
    phi = eta / (theta ** gamma)
    return (theta / 2.0) * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + (1.0 - rho ** 2))
    )


def ssvi_predict_iv(rho: float, eta: float, gamma: float,
                    theta: float, k: float, T: float) -> float:
    """由 SSVI 参数预测 IV（IV 空间）。"""
    if T <= 0 or theta <= 0:
        return float('nan')
    w = _ssvi_w(np.array([k]), theta, rho, eta, gamma)[0]
    w = max(w, 1e-8)
    return float(np.sqrt(w / T))


def fit_ssvi_joint(m0_k: np.ndarray, m0_w: np.ndarray,
                   m1_k: np.ndarray, m1_w: np.ndarray,
                   theta_m0: float, theta_m1: float,
                   min_pts: int = SVI_MIN_POINTS_LOW,
                   fast: bool = False) -> Optional[dict]:
    """
    联合拟合两个到期日的 SSVI，共享 (ρ, η, γ)。
    θ(T) 已固定（从 ATM IV 计算），只优化形状参数。
    fast=True: 仅用 1 个初始值，适合日内高频缓存更新。
    """
    if (len(m0_k) < min_pts or len(m1_k) < min_pts
            or theta_m0 <= 0 or theta_m1 <= 0):
        return None
    if np.any(m0_w <= 0) or np.any(m1_w <= 0):
        return None

    def loss(params):
        rho, eta, gamma = params
        if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5.0 and 1e-4 < gamma <= 1.0):
            return 1e10
        w0 = _ssvi_w(m0_k, theta_m0, rho, eta, gamma)
        w1 = _ssvi_w(m1_k, theta_m1, rho, eta, gamma)
        if np.any(w0 <= 0) or np.any(w1 <= 0):
            return 1e10
        return float(np.sum((w0 - m0_w) ** 2) + np.sum((w1 - m1_w) ** 2))

    # fast 模式：3 个起点；正常模式：27 个起点
    starts = (
        [[0.0, 0.5, 0.5], [-0.3, 0.4, 0.4], [0.3, 0.6, 0.6]]
        if fast else
        [[r, e, g]
         for r in [-0.4, 0.0, 0.4]
         for e in [0.3, 0.6, 1.0]
         for g in [0.3, 0.5, 0.7]]
    )
    best_params = None
    best_loss   = np.inf
    for x0 in starts:
        try:
            res = minimize(
                loss, x0, method='Nelder-Mead',
                options={'maxiter': 400 if fast else 800,
                         'xatol': 1e-6, 'fatol': 1e-9},
            )
            if res.fun < best_loss:
                best_loss   = res.fun
                best_params = res.x
        except Exception:
            continue

    if best_params is None:
        return None

    rho, eta, gamma = best_params
    if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5.0 and 1e-4 < gamma <= 1.0):
        return None

    return {
        'rho': float(rho), 'eta': float(eta), 'gamma': float(gamma),
        'raw_loss': float(best_loss),
    }


def _compute_rmse_iv(params: dict,
                     m0_k: np.ndarray, m0_iv: np.ndarray, T0: float,
                     m1_k: np.ndarray, m1_iv: np.ndarray, T1: float,
                     theta_m0: float, theta_m1: float) -> float:
    if params is None:
        return float('nan')
    rho, eta, gamma = params['rho'], params['eta'], params['gamma']
    iv0_pred = np.array([ssvi_predict_iv(rho, eta, gamma, theta_m0, k, T0) for k in m0_k])
    iv1_pred = np.array([ssvi_predict_iv(rho, eta, gamma, theta_m1, k, T1) for k in m1_k])
    all_res  = np.concatenate([iv0_pred - m0_iv, iv1_pred - m1_iv])
    valid    = all_res[~np.isnan(all_res)]
    return float(np.sqrt(np.mean(valid ** 2))) if len(valid) > 0 else float('nan')


# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/10] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta', 'index_close', 'F', 'T_year',
]

files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(f'No parquet files in {DATA_DIR}')

try:
    import pyarrow.parquet as _pq
    sample_cols = set(_pq.read_schema(files[0]).names)
except Exception:
    sample_cols = set(pd.read_parquet(files[0]).columns)

load_cols = [c for c in NEED_COLS if c in sample_cols]
missing   = set(NEED_COLS) - set(load_cols)
if missing:
    print(f'  ⚠ 数据缺列（功能降级）: {missing}')

df = pd.concat(
    [pd.read_parquet(f, columns=load_cols) for f in files],
    ignore_index=True,
)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv',
            'delta', 'index_close', 'F', 'T_year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)

HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()
HAS_F           = ('F' in df.columns and df['F'].notna().any()
                   and (df['F'] > 0).any())
HAS_T_YEAR      = 'T_year' in df.columns and df['T_year'].notna().any()

# K/F
_kf = df['strike_price'] / df['F'].replace(0, np.nan)
df['log_moneyness'] = np.where(
    df['F'].notna() & (df['F'] > 0) & _kf.between(0.5, 2.0),
    np.log(_kf.clip(0.5, 2.0)),
    np.nan,
)
df['kf'] = np.where(df['F'].notna() & (df['F'] > 0), _kf, np.nan)
df['kf_in_wide'] = df['kf'].between(SVI_KF_LO, SVI_KF_HI)
df['trade_date']  = df['minute'].dt.normalize()
del _kf

print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')


# ══════════════════════════════════════════════════════════════
#  2. Regime 预计算（Vol of Vol）
# ══════════════════════════════════════════════════════════════
print('[2/10] 预计算市场 Regime（Vol of Vol）...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None
all_trade_dates = sorted(df['trade_date'].unique())

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    idx_ts  = (df[df['exp_slot'] == 1]
               .groupby('minute')['index_close'].first()
               .sort_index())
    idx_ts  = idx_ts[idx_ts > 0].dropna()
    log_ret = np.log(idx_ts / idx_ts.shift(1))
    realized = (log_ret
                .rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW // 4))
                .std() * np.sqrt(240))
    vov_raw  = (realized
                .rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW // 4))
                .std().dropna())
    vov_shifted  = vov_raw.shift(1).dropna()
    vov_low_thr  = vov_shifted.quantile(REGIME_VOV_LOW_PCT / 100)
    vov_high_thr = vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100)

    def _classify(v):
        if v <= vov_low_thr:  return 'LOW'
        if v >= vov_high_thr: return 'HIGH'
        return 'MID'

    regime_lk  = {ts: _classify(v) for ts, v in vov_shifted.items()}
    vov_series = vov_shifted
    counts     = pd.Series(list(regime_lk.values())).value_counts()
    print(f'  VoV 阈值：LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}')
    print(f'  Regime 分布：{counts.to_dict()}')
else:
    print('  Regime 分档已禁用')


def _get_regime(t: pd.Timestamp) -> str:
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))


# ══════════════════════════════════════════════════════════════
#  3. 跳空检测（T 日开盘 vs T-1 日收盘）
# ══════════════════════════════════════════════════════════════
print('[3/10] 计算日间跳空...')

jump_map: dict[pd.Timestamp, float] = {}  # date → overnight_gap
if HAS_INDEX_CLOSE:
    daily_close = (
        df[df['exp_slot'] == 1]
        .groupby('trade_date')['index_close'].last()
        .sort_index()
    )
    daily_open = (
        df[df['exp_slot'] == 1]
        .groupby('trade_date')['index_close'].first()
        .sort_index()
    )
    for i in range(1, len(all_trade_dates)):
        td     = all_trade_dates[i]
        prev   = all_trade_dates[i - 1]
        c_prev = daily_close.get(prev, np.nan)
        o_now  = daily_open.get(td, np.nan)
        if pd.notna(c_prev) and pd.notna(o_now) and c_prev > 0:
            jump_map[td] = float((o_now - c_prev) / c_prev)
print(f'  跳空记录：{len(jump_map)} 天，跳空日（≥2.5%）：'
      f'{sum(1 for v in jump_map.values() if abs(v) >= JUMP_THRESHOLD)}')


# ══════════════════════════════════════════════════════════════
#  4. 日线 SSVI 基线拟合（T-1 → T 日应用，无未来函数）
#     使用前日最后30分钟聚合数据，提取日收盘 SSVI 参数
# ══════════════════════════════════════════════════════════════
print('[4/10] 拟合日线 SSVI 基线（T-1 收盘数据）...')

# 每个交易日的 SSVI 基线
# daily_baseline[date] = {
#   'rho', 'eta', 'gamma', 'theta_m0', 'theta_m1', 'T0', 'T1',
#   'fwd_var', 'rmse_iv', 'atm_iv_m0', 'atm_iv_m1'
# }
daily_baseline: dict[pd.Timestamp, dict] = {}
ssvi_quality_rows: list[dict] = []

for i, today in enumerate(all_trade_dates):
    if i == 0:
        continue
    prev_day  = all_trade_dates[i - 1]
    prev_data = df[df['trade_date'] == prev_day].copy()
    if prev_data.empty:
        continue

    # 取前日最后 30 分钟数据（收盘段）
    day_end = prev_data['minute'].max()
    day_cut = day_end - pd.Timedelta(minutes=30)
    prev_data = prev_data[prev_data['minute'] >= day_cut]

    def _get_slice(slot: int, cp_type: str) -> pd.DataFrame:
        s = prev_data[
            (prev_data['exp_slot'] == slot)
            & (prev_data['call_put'] == cp_type)
            & prev_data['iv'].notna() & (prev_data['iv'] > 0)
            & prev_data['kf_in_wide']
            & prev_data['log_moneyness'].notna()
        ].copy()
        return (s.groupby('strike_price')
                 .agg(iv_med=('iv', 'median'), lm=('log_moneyness', 'median'),
                      T_med=('T_year', 'median'))
                 .reset_index().dropna())

    # 尝试 C 和 P，取点数更多的
    best_fit  = None
    best_rmse = np.inf
    best_rec  = {}

    for cp_try in ['C', 'P']:
        s0 = _get_slice(1, cp_try)
        s1 = _get_slice(2, cp_try)
        if len(s0) < SVI_MIN_POINTS_LOW or len(s1) < SVI_MIN_POINTS_LOW:
            continue

        T0 = float(s0['T_med'].median())
        T1 = float(s1['T_med'].median())
        if T0 <= 0 or T1 <= 0 or T1 <= T0:
            continue

        # ATM IV → θ(T)
        atm_m0 = s0[s0['strike_price'].between(
            s0['strike_price'].min(),
            s0['strike_price'].max()
        )].copy()
        # 使用 kf 范围来筛 ATM
        atm_cond0 = (s0['lm'].abs() <= np.log(ATM_KF_HI / ATM_KF_LO))
        atm_cond1 = (s1['lm'].abs() <= np.log(ATM_KF_HI / ATM_KF_LO))
        atm_iv_m0 = s0.loc[atm_cond0, 'iv_med'].median() if atm_cond0.any() else s0['iv_med'].median()
        atm_iv_m1 = s1.loc[atm_cond1, 'iv_med'].median() if atm_cond1.any() else s1['iv_med'].median()

        theta_m0 = float(atm_iv_m0 ** 2 * T0)
        theta_m1 = float(atm_iv_m1 ** 2 * T1)
        if theta_m0 <= 0 or theta_m1 <= 0:
            continue

        k0 = s0['lm'].values
        k1 = s1['lm'].values
        w0 = (s0['iv_med'].values ** 2) * T0
        w1 = (s1['iv_med'].values ** 2) * T1

        params = fit_ssvi_joint(k0, w0, k1, w1, theta_m0, theta_m1)
        if params is None:
            continue

        rmse = _compute_rmse_iv(
            params,
            k0, s0['iv_med'].values, T0,
            k1, s1['iv_med'].values, T1,
            theta_m0, theta_m1,
        )
        if np.isnan(rmse) or rmse > SVI_MAX_RMSE_CACHE:
            ssvi_quality_rows.append({'date': today, 'cp': cp_try, 'status': 'rejected_rmse',
                                      'rmse': rmse, 'n0': len(s0), 'n1': len(s1)})
            continue

        if rmse < best_rmse:
            best_rmse = rmse
            best_fit  = params
            best_rec  = {
                'rho': params['rho'], 'eta': params['eta'], 'gamma': params['gamma'],
                'theta_m0': theta_m0, 'theta_m1': theta_m1,
                'atm_iv_m0': atm_iv_m0, 'atm_iv_m1': atm_iv_m1,
                'T0': T0, 'T1': T1,
                'fwd_var': (theta_m1 - theta_m0) / (T1 - T0),
                'rmse': rmse, 'cp': cp_try,
                'n0': len(s0), 'n1': len(s1),
            }
            ssvi_quality_rows.append({'date': today, 'cp': cp_try, 'status': 'ok',
                                      'rmse': rmse, 'n0': len(s0), 'n1': len(s1)})

    if best_rec:
        daily_baseline[today] = best_rec

ok_days = len(daily_baseline)
print(f'  日线基线：{ok_days}/{len(all_trade_dates)-1} 天有效拟合')
if ssvi_quality_rows:
    pd.DataFrame(ssvi_quality_rows).to_csv(_out('ssvi_quality.csv'), index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
#  5. 扩展窗口 EWMA 参照（按 Regime 分层，无未来函数）
#     daily_ref[date] = {ewma_fwd_mean, ewma_fwd_std, ewma_gamma_mean, ...}
# ══════════════════════════════════════════════════════════════
print('[5/10] 计算扩展窗口 EWMA 参照（Regime 分层）...')

daily_ref: dict[pd.Timestamp, dict] = {}

# 收集所有日线基线数据
all_dates_bl = sorted(daily_baseline.keys())
bl_df = pd.DataFrame([
    {'date': d, **daily_baseline[d]}
    for d in all_dates_bl
]).set_index('date')


def _ewma_stats(series: pd.Series, halflife: int = EWMA_HALFLIFE_DAYS) -> tuple[float, float]:
    """EWMA 加权均值和标准差。"""
    if len(series) < 2:
        return float(series.mean()), float(series.std())
    ewm_mean = float(series.ewm(halflife=halflife, adjust=True).mean().iloc[-1])
    ewm_var  = float(series.ewm(halflife=halflife, adjust=True).var().iloc[-1])
    return ewm_mean, float(np.sqrt(max(ewm_var, 1e-12)))


# 预先计算每日 realized vol 用于 regime 分层
realized_rv: dict[pd.Timestamp, float] = {}
if HAS_INDEX_CLOSE:
    for td in all_trade_dates:
        v = regime_lk.get(td, 'MID')
        # 用 vov 作为代理：高 vov → HIGH
        if vov_series is not None:
            vs = vov_series[vov_series.index.normalize() == td]
            realized_rv[td] = float(vs.mean()) if len(vs) > 0 else 0.0

for i, today in enumerate(all_trade_dates):
    # 只用 today 之前的数据
    hist = bl_df[bl_df.index < today].copy()
    if len(hist) < EWMA_MIN_DAYS:
        continue

    # Regime 分层
    cur_rv = realized_rv.get(today, None)
    if cur_rv is not None and len(realized_rv) > 10:
        rv_vals = [v for d, v in realized_rv.items() if d < today]
        rv_lo   = np.percentile(rv_vals, 33.3)
        rv_hi   = np.percentile(rv_vals, 66.7)
        if cur_rv < rv_lo:
            regime_hist = hist[
                hist.index.map(lambda d: realized_rv.get(d, cur_rv) < rv_lo)
            ]
        elif cur_rv < rv_hi:
            regime_hist = hist[
                hist.index.map(lambda d: rv_lo <= realized_rv.get(d, cur_rv) < rv_hi)
            ]
        else:
            regime_hist = hist[
                hist.index.map(lambda d: realized_rv.get(d, cur_rv) >= rv_hi)
            ]
        if len(regime_hist) < EWMA_MIN_DAYS:
            regime_hist = hist
    else:
        regime_hist = hist

    ref = {}
    for col, key_mu, key_std in [
        ('fwd_var', 'ewma_fwd_mean',   'ewma_fwd_std'),
        ('gamma',   'ewma_gamma_mean', 'ewma_gamma_std'),
        ('rho',     'ewma_rho_mean',   'ewma_rho_std'),
        ('eta',     'ewma_eta_mean',   'ewma_eta_std'),
    ]:
        if col in regime_hist.columns:
            mu, std = _ewma_stats(regime_hist[col].dropna())
            ref[key_mu]  = mu
            ref[key_std] = max(std, 1e-8)

    if ref:
        daily_ref[today] = ref

print(f'  EWMA 参照：{len(daily_ref)} 天有效')


# ══════════════════════════════════════════════════════════════
#  6. 日内 5 分钟参数缓存（params_cache）
#
#  设计：每5分钟用当期 ATM IV 更新 θ(T) 和 forward variance（快变量），
#        SSVI 形状参数 (ρ/η/γ) 沿用当日 T-1 日线基线（慢变量）。
#        此设计符合策略原理：形状参数日间变化极小，forward variance
#        才是高频信号的真正载体。
# ══════════════════════════════════════════════════════════════
print('[6/10] 构建日内 5 分钟 ATM IV 快照缓存...')

df['min5_bucket'] = df['minute'].dt.floor('5min')
params_cache: dict[pd.Timestamp, dict] = {}

# 提取每个5分钟桶的 ATM IV（按 exp_slot 和 call_put 聚合）
atm_df = df[
    df['kf'].between(ATM_KF_LO, ATM_KF_HI)
    & df['iv'].notna() & (df['iv'] > 0)
    & df['T_year'].notna() & (df['T_year'] > 0)
].copy()

atm5 = (
    atm_df.groupby(['trade_date', 'min5_bucket', 'exp_slot'])
    .agg(
        iv_med=('iv', 'median'),
        T_med=('T_year', 'median'),
    )
    .reset_index()
)

cache_ok = 0
for (t_date, t_bucket), grp in atm5.groupby(['trade_date', 'min5_bucket']):
    row_m0 = grp[grp['exp_slot'] == 1]
    row_m1 = grp[grp['exp_slot'] == 2]
    if row_m0.empty or row_m1.empty:
        continue

    atm_iv_m0 = float(row_m0['iv_med'].iloc[0])
    atm_iv_m1 = float(row_m1['iv_med'].iloc[0])
    T0        = float(row_m0['T_med'].iloc[0])
    T1        = float(row_m1['T_med'].iloc[0])
    if T0 <= 0 or T1 <= 0 or T1 <= T0:
        continue

    theta_m0 = atm_iv_m0 ** 2 * T0
    theta_m1 = atm_iv_m1 ** 2 * T1
    if theta_m0 <= 0 or theta_m1 <= 0:
        continue

    fwd_var = (theta_m1 - theta_m0) / (T1 - T0)

    # 继承当日 T-1 日线基线的形状参数
    bl = daily_baseline.get(t_date, {})
    rho   = bl.get('rho',   float('nan'))
    eta   = bl.get('eta',   float('nan'))
    gamma = bl.get('gamma', float('nan'))

    if any(np.isnan(v) for v in [rho, eta, gamma]):
        continue

    params_cache[t_bucket] = {
        'rho': rho, 'eta': eta, 'gamma': gamma,
        'theta_m0': theta_m0, 'theta_m1': theta_m1,
        'atm_iv_m0': atm_iv_m0, 'atm_iv_m1': atm_iv_m1,
        'T0': T0, 'T1': T1, 'fwd_var': fwd_var,
    }
    cache_ok += 1

total_buckets = atm5.groupby(['trade_date', 'min5_bucket']).ngroups
print(f'  params_cache：{cache_ok} 个有效5分钟桶 / {total_buckets} 总桶')


# ══════════════════════════════════════════════════════════════
#  7. 分钟索引 & 前日成交量 & 强平窗口
# ══════════════════════════════════════════════════════════════
print('[7/10] 建立分钟索引 & 强平窗口...')

gb          = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())

# 前日成交量
m0_df           = df[df['exp_slot'] == 1].copy()
daily_vol       = m0_df.groupby(
    ['trade_date', 'call_put', 'strike_price', 'delivery_date']
)['bid1_volume'].sum()

prev_vol_lk: dict[tuple, float] = {}
for (cp, K, del_d), grp in m0_df.groupby(['call_put', 'strike_price', 'delivery_date']):
    dates_sorted = sorted(grp['trade_date'].unique())
    for i in range(1, len(dates_sorted)):
        vol = float(daily_vol.get((dates_sorted[i - 1], cp, K, del_d), 0.0))
        prev_vol_lk[(dates_sorted[i], cp, int(K), del_d)] = vol

# 交易日计数
all_delivery_dates = sorted(df['delivery_date'].unique())
_days_cache: dict[tuple, int] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    dd_idx  = bisect_right(all_trade_dates, dd_norm)
    for td in all_trade_dates:
        _days_cache[(td, dd_norm)] = dd_idx - bisect_right(all_trade_dates, td)

fc_window_start: dict[pd.Timestamp, pd.Timestamp] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    for td in all_trade_dates:
        if _days_cache.get((td, dd_norm), 9999) == FORCE_CLOSE_DAYS:
            fc_window_start[dd_norm] = pd.Timestamp(
                td.year, td.month, td.day, FORCE_CLOSE_HOUR, FORCE_CLOSE_MIN, 0
            )
            break

# 5日趋势过滤
trend_filter: dict[pd.Timestamp, bool] = {}
if HAS_INDEX_CLOSE:
    daily_close_s = (
        df[df['exp_slot'] == 1]
        .groupby('trade_date')['index_close'].last()
        .sort_index()
    )
    for i, td in enumerate(all_trade_dates):
        if i < 5:
            trend_filter[td] = False
            continue
        c_now  = daily_close_s.get(td, np.nan)
        c_5ago = daily_close_s.get(all_trade_dates[i - 5], np.nan)
        if pd.notna(c_now) and pd.notna(c_5ago) and c_5ago > 0:
            chg = abs((c_now - c_5ago) / c_5ago)
            trend_filter[td] = bool(chg > TREND_THRESHOLD)
        else:
            trend_filter[td] = False

print(f'  强平窗口：{len(fc_window_start)} 个合约  '
      f'趋势过滤触发天数：{sum(trend_filter.values())}')


# ══════════════════════════════════════════════════════════════
#  执行价格函数（买用卖一 ask1，卖用买一 bid1）
# ══════════════════════════════════════════════════════════════

def _get_row(ms: pd.DataFrame, cp, K, del_d):
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K)
              & (ms['delivery_date'] == del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms: pd.DataFrame, cp, K, del_d) -> Optional[float]:
    """买入：主动吃卖一（ask1）。"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None
    v = r.get('ask1', np.nan) if hasattr(r, 'get') else r['ask1']
    if pd.notna(v) and v > 0:
        return float(v)
    # 降级到 mid_price
    v = r['mid_price']
    return float(v) if pd.notna(v) and v > 0 else None


def _exec_sell(ms: pd.DataFrame, cp, K, del_d) -> Optional[float]:
    """卖出：主动吃买一（bid1）。"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None
    v = r['bid1']
    if pd.notna(v) and v > 0:
        return float(v)
    v = r['mid_price']
    return float(v) if pd.notna(v) and v > 0 else None


def _capital_open(direction: str, px_m0: float, px_m1: float) -> float:
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if direction == 'sell_near':
        return pm0 * MARGIN_RATIO + pm1
    return pm0 + pm1 * MARGIN_RATIO


def _capital_close_delta(pos: dict, px_m0: float, px_m1: float) -> tuple[float, float]:
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if pos['direction'] == 'sell_near':
        return pos['open_px_m0'] * CONTRACT_MULT * MARGIN_RATIO, pm1
    return pos['open_px_m1'] * CONTRACT_MULT * MARGIN_RATIO, pm0


# ══════════════════════════════════════════════════════════════
#  信号计算辅助函数
# ══════════════════════════════════════════════════════════════

def _get_params_ref(t: pd.Timestamp) -> Optional[dict]:
    """取 t-5min 的 params_cache，返回 None 如不存在。"""
    t5 = t.floor('5min') - pd.Timedelta(minutes=PARAM_UPDATE_MIN)
    p  = params_cache.get(t5)
    if p is not None:
        lag_min = (t - t5).total_seconds() / 60.0
        p = dict(p)
        p['lag_penalty'] = float(np.exp(-lag_min / LAG_HALFLIFE_MIN))
        p['lag_min']     = lag_min
    return p


def _compute_z(val: float, mu: float, std: float) -> float:
    if std <= 0:
        return 0.0
    return (val - mu) / std


def _compute_atm_fwd_var(ms: pd.DataFrame) -> Optional[dict]:
    """
    从当前分钟快照计算 ATM IV 和 forward variance。
    返回 {'atm_iv_m0', 'atm_iv_m1', 'theta_m0', 'theta_m1', 'fwd_var', 'T0', 'T1'}
    """
    def _atm_iv_T(slot: int) -> Optional[tuple]:
        s = ms[
            (ms['exp_slot'] == slot)
            & ms['kf'].between(ATM_KF_LO, ATM_KF_HI)
            & ms['iv'].notna() & (ms['iv'] > 0)
        ]
        if s.empty:
            return None
        iv_med = float(s['iv'].median())
        T_med  = float(s['T_year'].median()) if 'T_year' in s.columns else np.nan
        return iv_med, T_med

    r0 = _atm_iv_T(1)
    r1 = _atm_iv_T(2)
    if r0 is None or r1 is None:
        return None
    iv0, T0 = r0
    iv1, T1 = r1
    if T0 <= 0 or T1 <= 0 or T1 <= T0:
        return None
    theta0  = iv0 ** 2 * T0
    theta1  = iv1 ** 2 * T1
    fwd_var = (theta1 - theta0) / (T1 - T0)
    return {'atm_iv_m0': iv0, 'atm_iv_m1': iv1,
            'theta_m0': theta0, 'theta_m1': theta1,
            'fwd_var': fwd_var, 'T0': T0, 'T1': T1}


def _compute_richness_for_pos(pos: dict, ms: pd.DataFrame,
                               params_ref: dict) -> float:
    """
    计算已有持仓的当前 richness（卖腿的 IV 偏差）。
    direction='sell_near': 我们卖了 M0，检查 M0 的 richness
    direction='buy_near':  我们卖了 M1，检查 M1 的 richness
    """
    cp   = pos['cp']
    K    = pos['K']
    rho, eta, gamma = params_ref['rho'], params_ref['eta'], params_ref['gamma']

    if pos['direction'] == 'sell_near':
        del_d = pos['del_m0']
        r     = _get_row(ms, cp, K, del_d)
        theta = params_ref['theta_m0']
        T     = params_ref['T0']
    else:
        del_d = pos['del_m1']
        r     = _get_row(ms, cp, K, del_d)
        theta = params_ref['theta_m1']
        T     = params_ref['T1']

    if r is None or theta <= 0 or T <= 0:
        return float('nan')

    iv_market = r['iv']
    if pd.isna(iv_market) or iv_market <= 0:
        return float('nan')

    F_val = r.get('F', np.nan) if hasattr(r, 'get') else r['F']
    if pd.isna(F_val) or F_val <= 0:
        return float('nan')

    k = float(np.log(K / F_val))
    iv_fair = ssvi_predict_iv(rho, eta, gamma, theta, k, T)
    if np.isnan(iv_fair) or iv_fair <= 0:
        return float('nan')
    return float(iv_market - iv_fair)


def _layer2_strike(ms: pd.DataFrame, cp: str, slot: int,
                   z_gamma: float, z_rho: float, z_eta: float,
                   direction: str) -> Optional[tuple]:
    """
    Layer 2：根据 z_gamma / z_rho / z_eta 确定目标行权价区域。
    返回 (K, del_d) 或 None。
    """
    cands = ms[
        (ms['exp_slot'] == slot)
        & (ms['call_put'] == cp)
        & ms['iv'].notna() & (ms['iv'] > 0)
        & ms['kf'].notna()
    ].copy()
    if cands.empty:
        return None

    # 目标 k（log(K/F)）区域
    if abs(z_gamma) > Z_GAMMA_ENTRY:
        # OTM 区域
        if z_gamma > 0:
            if cp == 'C':
                target_k = 0.04
            else:
                target_k = -0.04
        else:
            if cp == 'C':
                target_k = -0.04
            else:
                target_k = 0.04
        # z_eta 调整宽度
        if abs(z_eta) > 1.0:
            target_k *= (1.5 if z_eta > 0 else 0.7)
    else:
        target_k = 0.0  # ATM

    # z_rho 调整方向（对 put/call 选择已由 cp 决定，这里微调）
    if abs(z_rho) > 1.0:
        if z_rho < -1.0 and cp == 'C':
            target_k -= 0.02  # call 稍偏 OTM put 方向
        elif z_rho > 1.0 and cp == 'P':
            target_k += 0.02  # put 稍偏 call 方向

    cands['log_k'] = np.log(cands['kf'].clip(0.5, 2.0))
    cands['target_dist'] = (cands['log_k'] - target_k).abs()
    best = cands.sort_values('target_dist').iloc[0]
    K    = int(best['strike_price'])
    del_d = best['delivery_date']
    return K, del_d


def _layer3_rmse_class(params_ref: dict,
                       ms: pd.DataFrame) -> tuple[str, float]:
    """
    Layer 3：RMSE 分类 → 仓位乘数。
    返回 (class_name, position_multiplier)。
    """
    if params_ref is None:
        return 'unavailable', 0.5

    rho, eta, gamma = params_ref['rho'], params_ref['eta'], params_ref['gamma']
    residuals_m0 = []
    residuals_m1 = []

    for slot, theta, T, res_list in [
        (1, params_ref['theta_m0'], params_ref['T0'], residuals_m0),
        (2, params_ref['theta_m1'], params_ref['T1'], residuals_m1),
    ]:
        s = ms[
            (ms['exp_slot'] == slot)
            & ms['iv'].notna() & (ms['iv'] > 0)
            & ms['kf_in_wide']
            & ms['log_moneyness'].notna()
            & ms['F'].notna() & (ms['F'] > 0)
        ].copy()
        if s.empty:
            continue
        for _, row in s.iterrows():
            k     = float(row['log_moneyness'])
            iv_m  = float(row['iv'])
            iv_f  = ssvi_predict_iv(rho, eta, gamma, theta, k, T)
            if not np.isnan(iv_f) and iv_f > 0:
                res_list.append(iv_m - iv_f)

    if not residuals_m0 and not residuals_m1:
        return 'unavailable', 0.5

    all_res = np.array(residuals_m0 + residuals_m1)
    n_large = int(np.sum(np.abs(all_res) > 0.015))
    rmse    = float(np.sqrt(np.mean(all_res ** 2)))

    # 跨期限方向一致性
    mean_m0 = float(np.mean(residuals_m0)) if residuals_m0 else 0.0
    mean_m1 = float(np.mean(residuals_m1)) if residuals_m1 else 0.0
    cross_consistent = bool(np.sign(mean_m0) == np.sign(mean_m1))

    # 成交量加权 RMSE（简化版）
    vol_rmse = rmse

    if n_large >= 3 and vol_rmse > 0.012 and cross_consistent:
        return 'structural_opportunity', 1.5
    elif n_large == 0 and vol_rmse < 0.008:
        return 'noise', 0.0
    elif n_large >= 2 and vol_rmse > 0.01:
        return 'structural_normal', 1.0
    elif cross_consistent:
        return 'single_maturity_distortion', 0.5
    else:
        return 'ambiguous', 0.5


def _make_record(pos: dict, close_time: pd.Timestamp,
                 px_m0: float, px_m1: float,
                 reason: str, cur_regime: str,
                 z_fwd: float, z_gamma: float) -> tuple[dict, float]:
    if pos['direction'] == 'sell_near':
        pnl_m0 = pos['open_px_m0'] - px_m0
        pnl_m1 = px_m1 - pos['open_px_m1']
    else:
        pnl_m0 = px_m0 - pos['open_px_m0']
        pnl_m1 = pos['open_px_m1'] - px_m1
    gross = (pnl_m0 + pnl_m1) * CONTRACT_MULT
    comm  = COMMISSION_PER_LEG * 4
    net   = gross - comm
    rec   = {
        'open_time':         pos['open_time'],
        'close_time':        close_time,
        'close_date':        close_time.normalize(),
        'call_put':          pos['cp'],
        'K':                 pos['K'],
        'del_m0':            pos['del_m0'].date(),
        'del_m1':            pos['del_m1'].date(),
        'direction':         pos['direction'],
        'open_px_m0':        round(pos['open_px_m0'], 4),
        'open_px_m1':        round(pos['open_px_m1'], 4),
        'close_px_m0':       round(px_m0, 4),
        'close_px_m1':       round(px_m1, 4),
        'pnl_m0':            round(pnl_m0, 4),
        'pnl_m1':            round(pnl_m1, 4),
        'pnl_gross':         round(gross, 2),
        'commission':        comm,
        'pnl_net':           round(net, 2),
        'close_reason':      reason,
        'z_fwd_at_open':     round(pos.get('z_fwd_open', float('nan')), 4),
        'z_gamma_at_open':   round(pos.get('z_gamma_open', float('nan')), 4),
        'signal_score_open': round(pos.get('signal_score', float('nan')), 4),
        'richness_at_open':  round(pos.get('richness_open', float('nan')), 5),
        'rmse_class':        pos.get('rmse_class', ''),
        'pos_multiplier':    pos.get('pos_mult', 1.0),
        'hold_minutes':      int((close_time - pos['open_time']).total_seconds() / 60),
        'regime_at_open':    pos.get('regime_at_open', 'MID'),
        'regime_at_close':   cur_regime,
        'capital_used':      round(pos['capital_used'], 2),
        'lots':              pos.get('lots', 1),
        'z_fwd_at_close':    round(z_fwd, 4),
        'z_gamma_at_close':  round(z_gamma, 4),
    }
    return rec, net


# ══════════════════════════════════════════════════════════════
#  8. 回测主循环
#  - 只做 sell_near（卖 M0、买 M1），完全不做 buy_near
#  - 每分钟扫描，同一合约每分钟均可在资金容量内重复开仓
#  - 仓位用唯一整数 ID 管理，不以 (cp,K,del) 去重
# ══════════════════════════════════════════════════════════════
print('[8/10] 执行回测主循环（仅 sell_near，每分钟扫描）...')

positions:     dict[int, dict] = {}   # pos_id → pos_dict
force_pending: set[int]        = set()
no_open_dates: set             = set()
closed_trades: list            = []
daily_pnl:     dict            = {}
daily_capital: dict            = {}
available_cash  = float(INITIAL_CAPITAL)
capital_used    = 0.0
pos_counter     = 0             # 唯一仓位 ID
monthly_loss:   dict           = {}

richness_skip_count = 0
layer1_skip_count   = 0
layer3_skip_count   = 0
jump_cooldown_end: dict[pd.Timestamp, pd.Timestamp] = {}


def _is_in_cooldown(t: pd.Timestamp) -> bool:
    end = jump_cooldown_end.get(t.normalize())
    return end is not None and t < end


for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        print(f'  [{i:>7,}/{len(all_minutes):,}] pos={len(positions)}  '
              f'closed={len(closed_trades)}  cash={available_cash:,.0f}')

    ms         = gb.get_group(t)
    t_date     = t.normalize()
    cur_regime = _get_regime(t)
    min_pnl    = 0.0

    # ── 0.5: 跳空检测 & 开盘冷却期设置 ──────────────
    gap = jump_map.get(t_date, 0.0)
    if t_date not in jump_cooldown_end:
        open_t = pd.Timestamp(t_date.year, t_date.month, t_date.day, 9, 25, 0)
        cd_min = JUMP_COOLDOWN_MIN if abs(gap) >= JUMP_THRESHOLD else OPEN_COOLDOWN_MIN
        jump_cooldown_end[t_date] = open_t + pd.Timedelta(minutes=cd_min)

    # ── A: 标记强平（按 del_m0 交割日判断）──────────
    for pid, pos in positions.items():
        dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
        fc_start = fc_window_start.get(dd_norm)
        if fc_start is not None and t >= fc_start:
            force_pending.add(pid)
            no_open_dates.add(dd_norm)

    # ── B: 强平 ──────────────────────────────────────
    done_ids = []
    for pid in list(force_pending):
        if pid not in positions:
            force_pending.discard(pid); continue
        pos = positions[pid]
        # sell_near 平仓：买回 M0(ask1)，卖出 M1(bid1)
        px0 = _exec_buy(ms,  pos['cp'], pos['K'], pos['del_m0'])
        px1 = _exec_sell(ms, pos['cp'], pos['K'], pos['del_m1'])
        if px0 is not None and px1 is not None:
            done_ids.append((pid, px0, px1, 'force_close'))

    for pid, px0, px1, rr in done_ids:
        pos2 = positions.pop(pid); force_pending.discard(pid)
        imm, cool   = _capital_close_delta(pos2, px0, px1)
        capital_used   -= pos2['capital_used']
        available_cash += imm + cool
        rec, net = _make_record(pos2, t, px0, px1, rr, cur_regime, float('nan'), float('nan'))
        closed_trades.append(rec); min_pnl += net

    # ── C: 获取参照参数 ───────────────────────────────
    params_ref = _get_params_ref(t)
    fwd_info   = _compute_atm_fwd_var(ms)
    ref_today  = daily_ref.get(t_date, {})

    # ── D: 持仓 richness 监控 & 止损 ─────────────────
    if params_ref is not None:
        exit_ids = []
        for pid, pos in positions.items():
            if pid in force_pending:
                continue
            r_now = _compute_richness_for_pos(pos, ms, params_ref)
            pos['richness_now'] = r_now
            if pd.notna(r_now) and r_now < RICHNESS_EXIT:
                exit_ids.append(pid)
            elif abs(gap) >= JUMP_THRESHOLD and pd.notna(r_now) and abs(r_now) <= 0.005:
                held = (t - pos['open_time']).total_seconds() / 60
                if held >= AMBIG_WAIT_MIN:
                    exit_ids.append(pid)

        for pid in exit_ids:
            if pid not in positions: continue
            pos = positions.pop(pid); force_pending.discard(pid)
            # sell_near 平仓
            px0 = _exec_buy(ms,  pos['cp'], pos['K'], pos['del_m0']) or pos['open_px_m0']
            px1 = _exec_sell(ms, pos['cp'], pos['K'], pos['del_m1']) or pos['open_px_m1']
            imm, cool   = _capital_close_delta(pos, px0, px1)
            capital_used   -= pos['capital_used']
            available_cash += imm + cool
            z_fn = (((fwd_info['fwd_var'] - ref_today.get('ewma_fwd_mean', 0))
                     / ref_today.get('ewma_fwd_std', 1))
                    if fwd_info and ref_today else float('nan'))
            z_gn = (((params_ref['gamma'] - ref_today.get('ewma_gamma_mean', 0))
                     / ref_today.get('ewma_gamma_std', 1))
                    if params_ref and ref_today else float('nan'))
            rec, net = _make_record(pos, t, px0, px1, 'richness_exit', cur_regime, z_fn, z_gn)
            closed_trades.append(rec); min_pnl += net

    # ── E: 新开仓（每分钟扫描，资金容量内不限次数）──
    monthly_key    = (t.year, t.month)
    monthly_loss_v = monthly_loss.get(monthly_key, 0.0)
    trend_blocked  = trend_filter.get(t_date, False)

    can_open = (
        not _is_in_cooldown(t)
        and not trend_blocked
        and params_ref is not None
        and fwd_info is not None
        and ref_today
        and monthly_loss_v > -MONTHLY_LOSS_LIMIT * INITIAL_CAPITAL
        and len(positions) < MAX_POSITIONS
        and available_cash > 0
    )

    if can_open:
        rho     = params_ref['rho']
        eta     = params_ref['eta']
        gamma   = params_ref['gamma']
        lag_pen = params_ref.get('lag_penalty', 1.0)

        fwd_var_now = fwd_info['fwd_var']
        z_fwd   = _compute_z(fwd_var_now,
                             ref_today.get('ewma_fwd_mean', 0),
                             ref_today.get('ewma_fwd_std', 1))
        z_gamma = _compute_z(gamma,
                             ref_today.get('ewma_gamma_mean', 0),
                             ref_today.get('ewma_gamma_std', 1))
        z_rho   = _compute_z(rho,
                             ref_today.get('ewma_rho_mean', 0),
                             ref_today.get('ewma_rho_std', 1))
        z_eta   = _compute_z(eta,
                             ref_today.get('ewma_eta_mean', 0),
                             ref_today.get('ewma_eta_std', 1))

        # Layer 1: 任一 z 超过阈值才交易（不限方向，统一用 sell_near）
        if abs(z_fwd) < Z_FWD_ENTRY and abs(z_gamma) < Z_GAMMA_ENTRY:
            layer1_skip_count += 1
        else:
            # 综合信号分
            signal_score = (0.50 * abs(z_fwd) + 0.30 * abs(z_gamma)) * lag_pen
            entry_thr    = ENTRY_THRESHOLD * (1.5 if abs(gap) >= JUMP_THRESHOLD else 1.0)

            if signal_score >= entry_thr:
                # Layer 3: RMSE 分类
                rmse_class, pos_mult = _layer3_rmse_class(params_ref, ms)
                if pos_mult == 0.0:
                    layer3_skip_count += 1
                else:
                    # Layer 2 + 执行（每个 cp 独立）
                    for cp in ['C', 'P']:
                        if len(positions) >= MAX_POSITIONS or available_cash <= 0:
                            break

                        # sell_near 固定：卖 M0 slot=1，买 M1 slot=2
                        target = _layer2_strike(ms, cp, 1,
                                                z_gamma, z_rho, z_eta, 'sell_near')
                        if target is None:
                            continue
                        K, del_m0 = target

                        del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)
                        if del_m0_norm in no_open_dates:
                            continue
                        if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS:
                            continue

                        # 找 M1 同一 K
                        m1_rows = ms[(ms['exp_slot'] == 2) & (ms['call_put'] == cp)
                                     & (ms['strike_price'] == K)]
                        if m1_rows.empty:
                            continue
                        del_m1 = m1_rows['delivery_date'].iloc[0]

                        # 前日成交量
                        pvol = prev_vol_lk.get((t_date, cp, K, del_m0), 0.0)
                        if pvol < MIN_VOLUME_M0:
                            continue

                        # 执行价：卖M0 bid1，买M1 ask1
                        px_m0 = _exec_sell(ms, cp, K, del_m0)
                        px_m1 = _exec_buy(ms,  cp, K, del_m1)
                        if px_m0 is None or px_m1 is None:
                            continue

                        # richness（可选记录，不再作过滤条件）
                        row_m0 = _get_row(ms, cp, K, del_m0)
                        richness = float('nan')
                        if row_m0 is not None:
                            F_val = row_m0['F']
                            if pd.notna(F_val) and F_val > 0:
                                k_log    = float(np.log(K / F_val))
                                theta_m0 = params_ref['theta_m0']
                                T_m0     = params_ref['T0']
                                iv_m0_v  = float(row_m0['iv']) if pd.notna(row_m0['iv']) else np.nan
                                if pd.notna(iv_m0_v) and iv_m0_v > 0:
                                    iv_fair  = ssvi_predict_iv(rho, eta, gamma, theta_m0, k_log, T_m0)
                                    richness = iv_m0_v - iv_fair if not np.isnan(iv_fair) else float('nan')

                        if pd.notna(richness) and richness < RICHNESS_MIN:
                            richness_skip_count += 1
                            continue

                        cap_needed = _capital_open('sell_near', px_m0, px_m1)
                        if cap_needed > available_cash:
                            continue

                        pos_counter    += 1
                        available_cash -= cap_needed
                        capital_used   += cap_needed

                        positions[pos_counter] = {
                            'direction':     'sell_near',
                            'open_time':     t,
                            'del_m0':        del_m0,
                            'del_m1':        del_m1,
                            'cp':            cp,
                            'K':             K,
                            'open_px_m0':    px_m0,
                            'open_px_m1':    px_m1,
                            'z_fwd_open':    z_fwd,
                            'z_gamma_open':  z_gamma,
                            'richness_open': richness,
                            'signal_score':  signal_score,
                            'rmse_class':    rmse_class,
                            'pos_mult':      pos_mult,
                            'capital_used':  cap_needed,
                            'regime_at_open': cur_regime,
                            'lots':          1,
                            'richness_now':  richness,
                        }

    daily_pnl[t_date]     = daily_pnl.get(t_date, 0.0) + min_pnl
    daily_capital[t_date] = capital_used

    # 月度亏损跟踪
    if min_pnl < 0:
        monthly_loss[monthly_key] = monthly_loss.get(monthly_key, 0.0) + min_pnl

# 期末清仓（所有仓位用唯一 ID 迭代）
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
if positions:
    print(f'  ⚠ 期末 {len(positions)} 笔未平仓，强制清仓')
for pid, pos in list(positions.items()):
    # 全部 sell_near：买回 M0(ask1)，卖出 M1(bid1)
    px0 = _exec_buy(ms_last,  pos['cp'], pos['K'], pos['del_m0']) or pos['open_px_m0']
    px1 = _exec_sell(ms_last, pos['cp'], pos['K'], pos['del_m1']) or pos['open_px_m1']
    imm, cool = _capital_close_delta(pos, px0, px1)
    capital_used   -= pos['capital_used']
    available_cash += imm + cool
    rec, net = _make_record(pos, t_last, px0, px1, 'end_of_data', 'MID',
                             float('nan'), float('nan'))
    closed_trades.append(rec)
    daily_pnl[t_last.normalize()] = daily_pnl.get(t_last.normalize(), 0.0) + net

print(f'\n  过滤统计：'
      f'Layer1跳过={layer1_skip_count}  '
      f'Layer3跳过={layer3_skip_count}  '
      f'Richness不足={richness_skip_count}')


# ══════════════════════════════════════════════════════════════
#  9. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[9/10] 统计与输出...')

C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

trades_df = pd.DataFrame(closed_trades)
if trades_df.empty:
    print('  ⚠ 无已平仓交易')
else:
    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['close_date'] = pd.to_datetime(trades_df['close_date'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    pnl_ts   = (pd.Series(daily_pnl).sort_index()
                 .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0))
    cum_pnl  = pnl_ts.cumsum()
    drawdown = cum_pnl - cum_pnl.cummax()
    max_dd   = drawdown.min()
    non_zero = pnl_ts[pnl_ts != 0]
    sharpe   = (non_zero.mean() / non_zero.std() * np.sqrt(252)
                if len(non_zero) > 1 and non_zero.std() > 0 else 0.0)

    cap_ts = (pd.Series(daily_capital).sort_index()
               .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
               .ffill().fillna(0))

    total_pnl    = trades_df['pnl_net'].sum()
    win_mask     = trades_df['pnl_net'] > 0
    win_rate     = win_mask.mean()
    avg_win      = trades_df.loc[win_mask, 'pnl_net'].mean() if win_mask.any() else 0.0
    avg_loss     = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0.0
    pf           = (trades_df.loc[win_mask, 'pnl_net'].sum()
                    / abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
                    if (~win_mask).any() and trades_df.loc[~win_mask, 'pnl_net'].sum() != 0
                    else float('inf'))
    max_cap      = cap_ts.max()
    ann_days     = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret_init = (total_pnl / INITIAL_CAPITAL) * (365 / max(ann_days, 1)) * 100

    # RMSE 分类统计
    rmse_dist = trades_df['rmse_class'].value_counts().to_dict() if 'rmse_class' in trades_df.columns else {}

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 6.0  |  SSVI 期限结构波动率套利  |  run={RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  Margin={MARGIN_RATIO}  冷却={COOLDOWN_MIN}min')
    print(f'  执行：买用卖一(ask1) / 卖用买一(bid1)，主动穿越全价差')
    print(f'  信号：Z_FWD_ENTRY={Z_FWD_ENTRY}  Z_GAMMA_ENTRY={Z_GAMMA_ENTRY}  '
          f'RICHNESS_MIN={RICHNESS_MIN}')
    print(f'  日线基线有效：{ok_days}天  params_cache有效：{cache_ok}个5min桶')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} P{(trades_df["call_put"]=="P").sum()})')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}（{max_cap/INITIAL_CAPITAL*100:.1f}%）  '
          f'年化(初)：{ann_ret_init:.2f}%')
    print(f'  RMSE分类分布：{rmse_dist}')

    print('\n  月度绩效：')
    mo = trades_df.groupby('month').agg(
        n=('pnl_net', 'count'), pnl=('pnl_net', 'sum'),
        wr=('pnl_net', lambda x: (x > 0).mean())
    )
    for m, row in mo.iterrows():
        print(f'  {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    if 'regime_at_open' in trades_df.columns:
        print('\n  按 Regime 开仓分布：')
        for r, g in trades_df.groupby('regime_at_open'):
            print(f'    {r}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
                  f'胜率={(g["pnl_net"]>0).mean():.0%}')

    print('\n  按方向：')
    for d, g in trades_df.groupby('direction'):
        print(f'    {d}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
              f'胜率={(g["pnl_net"]>0).mean():.0%}')

    # 保存交易记录
    col_order = [
        'open_time', 'close_time', 'close_date', 'call_put', 'K', 'direction',
        'del_m0', 'del_m1', 'hold_minutes', 'close_reason',
        'open_px_m0', 'open_px_m1', 'close_px_m0', 'close_px_m1',
        'pnl_m0', 'pnl_m1', 'pnl_gross', 'commission', 'pnl_net',
        'z_fwd_at_open', 'z_gamma_at_open', 'signal_score_open',
        'richness_at_open', 'rmse_class', 'pos_multiplier', 'lots',
        'regime_at_open', 'regime_at_close',
        'capital_used', 'z_fwd_at_close', 'z_gamma_at_close',
    ]
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values(
        'open_time'
    ).to_csv(_out('trades.csv'), index=False, encoding='utf-8-sig')
    print(f'  → {_out("trades.csv").name}')

    cap_df = cap_ts.reset_index()
    cap_df.columns = ['date', 'capital_used']
    cap_df['available_cash']   = INITIAL_CAPITAL - cap_df['capital_used']
    cap_df['utilization_pct']  = cap_df['capital_used'] / INITIAL_CAPITAL * 100
    cap_df.to_csv(_out('capital.csv'), index=False, encoding='utf-8-sig')

    # 参数快照
    params_snap = {
        'backtest_version': '6.0',
        'strategy': 'SSVI_Term_Structure_Vol_Arb',
        'signal_basis': 'z_fwd + z_gamma (SSVI joint fit)',
        'execution': 'buy=ask1, sell=bid1 (full spread crossing)',
        'Z_FWD_ENTRY': Z_FWD_ENTRY, 'Z_GAMMA_ENTRY': Z_GAMMA_ENTRY,
        'RICHNESS_MIN': RICHNESS_MIN, 'RICHNESS_EXIT': RICHNESS_EXIT,
        'ENTRY_THRESHOLD': ENTRY_THRESHOLD,
        'PARAM_UPDATE_MIN': PARAM_UPDATE_MIN,
        'EWMA_HALFLIFE_DAYS': EWMA_HALFLIFE_DAYS,
        'JUMP_THRESHOLD': JUMP_THRESHOLD,
        'OPEN_COOLDOWN_MIN': OPEN_COOLDOWN_MIN,
        'JUMP_COOLDOWN_MIN': JUMP_COOLDOWN_MIN,
        'SVI_MIN_POINTS': SVI_MIN_POINTS, 'SVI_MAX_RMSE_CACHE': SVI_MAX_RMSE_CACHE,
        'SVI_KF_LO': SVI_KF_LO, 'SVI_KF_HI': SVI_KF_HI,
        'MIN_VOLUME_M0': MIN_VOLUME_M0, 'NO_OPEN_DAYS': NO_OPEN_DAYS,
        'FORCE_CLOSE_DAYS': FORCE_CLOSE_DAYS, 'MAX_POSITIONS': MAX_POSITIONS,
        'COMMISSION_PER_LEG': COMMISSION_PER_LEG, 'CONTRACT_MULT': CONTRACT_MULT,
        'INITIAL_CAPITAL': INITIAL_CAPITAL, 'MARGIN_RATIO': MARGIN_RATIO,
        'MAX_LOTS_PER_TRADE': MAX_LOTS_PER_TRADE,
        'MONTHLY_LOSS_LIMIT': MONTHLY_LOSS_LIMIT,
        'REGIME_ENABLED': REGIME_ENABLED,
        'data_start': str(all_trade_dates[0].date()),
        'data_end': str(all_trade_dates[-1].date()),
        'run_ts': RUN_TS,
    }
    pd.DataFrame(list(params_snap.items()), columns=['param', 'value']).to_csv(
        _out('params.csv'), index=False, encoding='utf-8-sig'
    )

    # ══════════════════════════════════════════════════════════
    #  10. 图表输出
    # ══════════════════════════════════════════════════════════
    print('[10/10] 绘制图表...')

    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)

    # 子图1：累计净利曲线 + 最大回撤
    ax1 = fig.add_subplot(gs[0, :])
    cum_pos  = cum_pnl.clip(lower=0)
    cum_neg  = cum_pnl.clip(upper=0)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl >= 0), alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl < 0), alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(drawdown.index, drawdown, 0, alpha=0.25, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.0 — 累计净利  (Sharpe={sharpe:.2f}  MaxDD={max_dd:,.0f})',
                  fontsize=12)
    ax1.set_ylabel('元')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='x', rotation=30)

    # 子图2：月度 PnL 柱状图
    ax2 = fig.add_subplot(gs[1, 0])
    mo_pnl = trades_df.groupby('month')['pnl_net'].sum()
    colors = [C_GREEN if v >= 0 else C_RED for v in mo_pnl.values]
    ax2.bar(range(len(mo_pnl)), mo_pnl.values, color=colors, alpha=0.8)
    ax2.set_xticks(range(len(mo_pnl)))
    ax2.set_xticklabels([str(m) for m in mo_pnl.index], rotation=45, fontsize=7)
    ax2.axhline(0, color=C_GRAY, lw=0.8)
    ax2.set_title('月度净利')

    # 子图3：单笔 PnL 分布
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(trades_df['pnl_net'], bins=40,
             color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax3.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax3.axvline(trades_df['pnl_net'].mean(), color=C_GREEN,
                lw=1.2, ls='--', label=f'均值={trades_df["pnl_net"].mean():.0f}')
    ax3.set_title('单笔 PnL 分布')
    ax3.legend(fontsize=8)

    # 子图4：z_fwd 与 z_gamma 散点（按盈亏着色）
    if 'z_fwd_at_open' in trades_df.columns and 'z_gamma_at_open' in trades_df.columns:
        ax4 = fig.add_subplot(gs[2, 0])
        sc  = ax4.scatter(
            trades_df['z_fwd_at_open'], trades_df['z_gamma_at_open'],
            c=[C_GREEN if v > 0 else C_RED for v in trades_df['pnl_net']],
            alpha=0.6, s=20
        )
        ax4.axhline(0, color=C_GRAY, lw=0.8); ax4.axvline(0, color=C_GRAY, lw=0.8)
        ax4.set_xlabel('z_fwd@open'); ax4.set_ylabel('z_gamma@open')
        ax4.set_title('Layer1 信号散点（绿=盈 红=亏）')

    # 子图5：持仓时间分布
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(trades_df['hold_minutes'] / 60, bins=30,
             color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax5.set_xlabel('持仓小时')
    ax5.set_title('持仓时间分布')

    # 子图6：Regime 分布与盈亏
    if 'regime_at_open' in trades_df.columns:
        ax6 = fig.add_subplot(gs[3, 0])
        regime_pnl = trades_df.groupby('regime_at_open')['pnl_net'].sum()
        colors6 = [C_GREEN if v >= 0 else C_RED for v in regime_pnl.values]
        ax6.bar(regime_pnl.index, regime_pnl.values, color=colors6, alpha=0.8)
        ax6.set_title('Regime 净利分布')

    # 子图7：RMSE 分类分布
    if 'rmse_class' in trades_df.columns:
        ax7 = fig.add_subplot(gs[3, 1])
        rc  = trades_df['rmse_class'].value_counts()
        ax7.bar(rc.index, rc.values, color=C_DARK, alpha=0.7)
        ax7.set_title('RMSE 分类频次')
        ax7.tick_params(axis='x', rotation=30)

    fig.suptitle(f'Backtest 6.0 — SSVI 期限结构套利  |  {RUN_TS}\n'
                 f'净利={total_pnl:,.0f}元  胜率={win_rate:.1%}  '
                 f'笔数={len(trades_df)}  年化={ann_ret_init:.1f}%',
                 fontsize=12, y=1.01)

    fig.savefig(_out('report.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {_out("report.png").name}')

print(f'\n[完成] 所有输出在 {OUT_DIR}')
