#!/usr/bin/env python3
"""
Backtest 4.0 — IV Ratio 均值回归 + SSVI 曲面动态辅助判断
================================================================
在 S3.1 全部逻辑基础上，新增 SSVI 曲面动态拟合模块：

  【新增①】每日 SVI 曲面拟合（前日数据 → 当日应用，无未来函数）
    - 对前一交易日所有期权数据，按 (到期日, 期权类型) 分别拟合 SVI Raw 参数
    - SVI Raw:  w(k) = a + b * (rho*(k-m) + sqrt((k-m)² + sigma²))
      k = log(K / ATM)，w = iv² * T（总方差）
    - 最小点数 SSVI_MIN_POINTS，RMSE 超 SSVI_MAX_RMSE 则视为拟合失败
    - 输出 ssvi_quality.csv 记录每日拟合质量

  【新增②】SSVI 残差判向
    - 开仓时对近远月分别计算 iv_residual = iv_market - iv_svi_fitted
    - buy_near  确认：近月残差 < 0（近被低估）且 远月残差 > 0（远被高估）
    - sell_near 确认：近月残差 > 0（近被高估）且 远月残差 < 0（远被低估）
    - 对齐评分 align_score = (dir_residual_far - dir_residual_near) / 2

  【新增③】双信号融合（SSVI_MODE 控制）
    'confirm'（默认）
      → 要求 align_score > SSVI_ALIGN_THRESHOLD 才允许开仓
      → SSVI 不可用时 fallback 到纯 IV Ratio（与 3.1 相同）
    'boost'
      → eff_z = z_raw × (1 + SSVI_WEIGHT × tanh(align_score))
      → 对齐时放大 z，反向时压缩 z
    'filter'
      → 与 'confirm' 相同，但不支持 fallback（SSVI 不可用时直接跳过）

  【保留 S3.1 全部功能】
    - 资金管理、冷却队列、流动性惩罚、MAX_POSITIONS
    - 多σ并行扫描、Delta 差值过滤、Theta 持仓时限
    - Regime 分档（Vol of Vol）、输出目录时间戳管理
    - 全部参数化，调参无需修改代码逻辑

  【新增交易字段】
    ssvi_residual_m0  近月 SVI 残差（开仓时）
    ssvi_residual_m1  远月 SVI 残差（开仓时）
    ssvi_align        SSVI 对齐评分（开仓时）
    ssvi_active       开仓时是否使用了 SSVI 过滤（bool）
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
#  ██  参数配置区  ██  所有参数集中在此，调参无需修改代码逻辑
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN          = 1200
MIN_PERIODS          = 1200
ENTRY_SIGMA_LIST     = [1.0, 1.5, 2.0]
EXIT_ZSCORE          = 0.3

# ── ATM 筛选 ──────────────────────────────────────────────────
KS_LO                = 0.95
KS_HI                = 1.05

# ── 执行价格 ──────────────────────────────────────────────────
TICK_SIZE            = 0.2
CONTRACT_MULT        = 100

# ── 流动性惩罚分档阈值 ────────────────────────────────────────
SPREAD_TIER1         = 0.005
SPREAD_TIER2         = 0.015

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0        = 1000
NO_OPEN_DAYS         = 7
FORCE_CLOSE_DAYS     = 3
FORCE_CLOSE_HOUR     = 14
FORCE_CLOSE_MIN      = 1

# ── 仓位 & 成本 ───────────────────────────────────────────────
MAX_POSITIONS        = 10
COMMISSION_PER_LEG   = 15

# ── 资金管理 ──────────────────────────────────────────────────
INITIAL_CAPITAL      = 2_000_000
MARGIN_RATIO         = 0.5
COOLDOWN_MIN         = 30

# ── ① Delta 差值过滤 ──────────────────────────────────────────
DELTA_DIFF_MAX       = 0.1

# ── ② Theta 持仓时限 ──────────────────────────────────────────
THETA_MAX_HOLD_DIR     = 'buy_near'
THETA_MAX_HOLD_MINUTES = 7200

# ── ③ 市场 Regime 分档（Vol of Vol）─────────────────────────
REGIME_ENABLED        = True
REGIME_WINDOW         = 240
VOV_WINDOW            = 1200
REGIME_VOV_LOW_PCT    = 33.3
REGIME_VOV_HIGH_PCT   = 66.6

REGIME_LOW = {
    'sigma_mult':      0.8,# 低波动：正常门槛
    'win_mult':        1.0,# 低波动：用更长窗口（稳定估计）
    'open_allowed':    True,
    'direction_block': None,
}
REGIME_MID = {
    'sigma_mult':      1.0,
    'win_mult':        1.0,
    'open_allowed':    True,
    'direction_block': None,
}
REGIME_HIGH = {
    'sigma_mult':      1.0,
    'win_mult':        0.3,
    'open_allowed':    True,
    'direction_block': None,
}

# ── ④ SSVI 曲面辅助判断（新增）──────────────────────────────
# SSVI_MODE:
#   'confirm' → SSVI 方向确认才开仓，不可用时 fallback 到纯 IV Ratio
#   'boost'   → SSVI 对齐度调整有效 z，eff_z=z*(1+SSVI_WEIGHT*tanh(align))
#   'filter'  → 同 confirm，但 SSVI 不可用时直接跳过（不 fallback）
SSVI_ENABLED         = True
SSVI_MODE            = 'confirm'      # 'confirm' | 'boost' | 'filter'
SSVI_MIN_POINTS      = 6             # 单 slice 最少行权价个数
SSVI_MAX_RMSE        = 0.05          # SVI 拟合 RMSE 上限（IV 单位），超过视为失败
SSVI_ALIGN_THRESHOLD = 0.0           # 对齐评分阈值（confirm/filter 模式）
SSVI_WEIGHT          = 0.5           # boost 模式调整权重
SSVI_WIDE_LO         = 0.88          # SVI 拟合时使用更宽的行权价范围
SSVI_WIDE_HI         = 1.12

# ══════════════════════════════════════════════════════════════
#  输出目录（自动时间戳）
# ══════════════════════════════════════════════════════════════
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SVI 核心函数
# ══════════════════════════════════════════════════════════════

def _svi_w(k: np.ndarray, a: float, b: float, rho: float,
           m: float, sigma: float) -> np.ndarray:
    """SVI Raw 总方差函数: w(k) = a + b*(rho*(k-m) + sqrt((k-m)²+sigma²))"""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_svi_slice(k_arr: np.ndarray, w_arr: np.ndarray) -> Optional[dict]:
    """
    对单一到期切片拟合 SVI Raw 参数。

    Parameters
    ----------
    k_arr : log-moneyness 数组  log(K / ATM)
    w_arr : 总方差数组          iv² * T

    Returns
    -------
    dict 含 a, b, rho, m, sigma, rmse_iv  或  None（拟合失败）
    """
    if len(k_arr) < 4 or np.any(w_arr <= 0):
        return None

    w_bar = np.mean(w_arr)
    best_result = None
    best_loss   = np.inf

    for rho0 in [-0.4, 0.0, 0.4]:
        for m0 in [-0.03, 0.0, 0.03]:
            x0 = [w_bar * 0.6, 0.15, rho0, m0, 0.12]
            try:
                res = minimize(
                    lambda p: np.sum((_svi_w(k_arr, *p) - w_arr) ** 2),
                    x0,
                    method='L-BFGS-B',
                    bounds=[
                        (1e-6, 2.0),       # a
                        (1e-6, 2.0),       # b
                        (-0.999, 0.999),   # rho
                        (-0.5,   0.5),     # m
                        (1e-4,   1.0),     # sigma
                    ],
                    options={'ftol': 1e-10, 'maxiter': 600},
                )
            except Exception:
                continue

            if not res.success:
                continue
            a, b, rho, m, sigma = res.x
            # 无套利约束：a + b*sigma*sqrt(1-rho²) ≥ 0
            if a + b * sigma * np.sqrt(1 - rho ** 2) < -1e-6:
                continue
            if res.fun < best_loss:
                best_loss   = res.fun
                best_result = {'a': a, 'b': b, 'rho': rho, 'm': m, 'sigma': sigma}

    if best_result is None:
        return None

    # 以 IV 单位计算 RMSE（用于质量控制）
    # RMSE_iv = sqrt( mean( (iv_fitted - iv_market)² ) )
    # 这里用总方差反推 IV 存在 T 依赖，保留 w-space RMSE 同时记录
    best_result['rmse_w'] = float(np.sqrt(best_loss / len(k_arr)))
    return best_result


def svi_predict_iv(params: dict, k: float, T: float) -> float:
    """
    由 SVI 参数预测 IV。

    Parameters
    ----------
    params : fit_svi_slice 返回的 dict
    k      : log-moneyness
    T      : 到期时间（年）

    Returns
    -------
    float IV，或 nan（参数无效）
    """
    if params is None or T <= 0:
        return float('nan')
    w = _svi_w(np.array([k]), params['a'], params['b'],
                params['rho'], params['m'], params['sigma'])[0]
    w = max(w, 1e-8)
    return float(np.sqrt(w / T))


# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/9] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta',
    'index_close',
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
missing    = set(NEED_COLS) - set(load_cols)
if missing:
    print(f'  ⚠ 数据缺列（功能降级）: {missing}')

df = pd.concat(
    [pd.read_parquet(f, columns=load_cols) for f in files],
    ignore_index=True,
)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv',
            'moneyness', 'delta', 'index_close']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA       = 'delta'       in df.columns and df['delta'].notna().any()
HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()

# ══════════════════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号序列（与 S3.1 完全相同）
# ══════════════════════════════════════════════════════════════
print(f'[2/9] 构建 IV Ratio 信号序列（shift(1) + {ROLLING_WIN}min 基础窗口）...')

atm = df[
    df['moneyness'].between(KS_LO, KS_HI)
    & df['iv'].notna() & (df['iv'] > 0)
].copy()

iv_grp = (
    atm.groupby(['minute', 'call_put', 'exp_slot'])['iv']
    .median().reset_index().rename(columns={'iv': 'iv_med'})
)
iv_m0 = iv_grp[iv_grp['exp_slot']==1][['minute','call_put','iv_med']].rename(columns={'iv_med':'iv_m0'})
iv_m1 = iv_grp[iv_grp['exp_slot']==2][['minute','call_put','iv_med']].rename(columns={'iv_med':'iv_m1'})
sig_df = iv_m0.merge(iv_m1, on=['minute','call_put'], how='inner')
sig_df['iv_ratio'] = sig_df['iv_m1'] / sig_df['iv_m0'].replace(0, np.nan)
sig_df  = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df  = sig_df.sort_values(['call_put','minute']).reset_index(drop=True)

for cp in ['C', 'P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    sig_df.loc[mask, 'roll_mean_base'] = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).mean()
    sig_df.loc[mask, 'roll_std_base']  = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).std()
sig_df['z_base'] = (
    (sig_df['iv_ratio'] - sig_df['roll_mean_base'])
    / sig_df['roll_std_base'].replace(0, np.nan)
)
sig_df = sig_df.dropna(subset=['z_base']).copy()

signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_ratio':       row.iv_ratio,
        'roll_mean_base': row.roll_mean_base,
        'roll_std_base':  row.roll_std_base,
        'z_base':         row.z_base,
    }
    for row in sig_df.itertuples()
}
print(f'  有效信号分钟：C {sum(1 for k in signal_lk if k[1]=="C"):,}  '
      f'P {sum(1 for k in signal_lk if k[1]=="P"):,}')


# ══════════════════════════════════════════════════════════════
#  2.5  SSVI 曲面预构建（前日数据 → 当日应用）
# ══════════════════════════════════════════════════════════════
print('[2.5/9] 预构建每日 SVI 曲面（前日 → 当日）...')

# daily_svi[date][expiry][call_put] = {'a','b','rho','m','sigma','rmse_w','n_pts','T_fit'}
daily_svi: dict[pd.Timestamp, dict] = {}
ssvi_quality_rows: list[dict] = []

if SSVI_ENABLED:
    df['trade_date']    = df['minute'].dt.normalize()
    # log_moneyness: log(K/ATM) ≈ log(moneyness), moneyness = K/S
    df['log_moneyness'] = np.where(
        df['moneyness'].between(0.5, 2.0) & df['moneyness'].notna(),
        np.log(df['moneyness'].clip(0.5, 2.0)),
        np.nan,
    )

    trade_dates_sorted = sorted(df['trade_date'].unique())

    total_fits = 0
    for i, today in enumerate(trade_dates_sorted):
        daily_svi[today] = {}
        if i == 0:
            continue  # 第一天没有前日数据

        prev_day  = trade_dates_sorted[i - 1]
        prev_data = df[
            (df['trade_date'] == prev_day)
            & df['iv'].notna()        & (df['iv'] > 0)
            & df['moneyness'].between(SSVI_WIDE_LO, SSVI_WIDE_HI)
            & df['log_moneyness'].notna()
        ].copy()

        if prev_data.empty:
            continue

        # 对每个 (to_expiry, call_put) 切片独立拟合
        for (expiry, cp), grp in prev_data.groupby(['delivery_date', 'call_put']):
            T = (expiry - prev_day).days / 365.0
            if T <= 0.003:       # 不足 1 个交易日
                continue

            # 按行权价取中位 IV（去重、消噪）
            slice_df = (
                grp.groupby('strike_price')
                .agg(iv_med=('iv', 'median'), lm=('log_moneyness', 'median'))
                .reset_index()
                .dropna()
            )
            if len(slice_df) < SSVI_MIN_POINTS:
                continue

            k_arr = slice_df['lm'].values
            w_arr = (slice_df['iv_med'].values ** 2) * T
            params = fit_svi_slice(k_arr, w_arr)

            if params is None:
                continue

            # IV-space RMSE 质量控制
            iv_fitted = np.array([
                svi_predict_iv(params, k, T) for k in k_arr
            ])
            rmse_iv = float(np.sqrt(np.mean((iv_fitted - slice_df['iv_med'].values) ** 2)))

            if rmse_iv > SSVI_MAX_RMSE:
                ssvi_quality_rows.append({
                    'date': today, 'prev_day': prev_day,
                    'expiry': expiry, 'call_put': cp,
                    'T': round(T, 4), 'n_pts': len(slice_df),
                    'rmse_iv': round(rmse_iv, 5), 'status': 'rejected_rmse',
                })
                continue

            params['T_fit']  = T
            params['rmse_iv'] = rmse_iv
            params['n_pts']   = len(slice_df)

            if expiry not in daily_svi[today]:
                daily_svi[today][expiry] = {}
            daily_svi[today][expiry][cp] = params
            total_fits += 1

            ssvi_quality_rows.append({
                'date': today, 'prev_day': prev_day,
                'expiry': expiry, 'call_put': cp,
                'T': round(T, 4), 'n_pts': len(slice_df),
                'rmse_iv': round(rmse_iv, 5), 'status': 'ok',
            })

    # 统计可用率
    available_days = sum(1 for d, v in daily_svi.items() if v)
    total_days     = len(trade_dates_sorted) - 1
    print(f'  SVI 拟合完成：{total_fits} 个切片  |  '
          f'有效日期 {available_days}/{total_days}  '
          f'（覆盖率 {available_days/max(total_days,1):.1%}）')

    # 保存质量文件
    if ssvi_quality_rows:
        pd.DataFrame(ssvi_quality_rows).to_csv(
            _out('ssvi_quality.csv'), index=False, encoding='utf-8-sig'
        )
        print(f'  → {_out("ssvi_quality.csv").name}')
else:
    print('  SSVI_ENABLED=False，跳过曲面构建')


def _get_svi_params(date: pd.Timestamp, expiry: pd.Timestamp, cp: str) -> Optional[dict]:
    """返回当日指定 (expiry, call_put) 的 SVI 参数，无则返回 None"""
    d_svi = daily_svi.get(date)
    if not d_svi:
        return None
    exp_svi = d_svi.get(expiry)
    if not exp_svi:
        return None
    return exp_svi.get(cp)


def _compute_ssvi_residual(date: pd.Timestamp, expiry: pd.Timestamp,
                            cp: str, iv_market: float, log_moneyness: float) -> float:
    """
    计算某期权相对于 SVI 曲面的残差 iv_market - iv_svi。
    返回 nan 表示曲面不可用。
    """
    params = _get_svi_params(date, expiry, cp)
    if params is None:
        return float('nan')
    T = (expiry - date).days / 365.0
    iv_svi = svi_predict_iv(params, log_moneyness, T)
    if np.isnan(iv_svi) or iv_svi <= 0:
        return float('nan')
    return float(iv_market - iv_svi)


def _ssvi_alignment(direction: str,
                    residual_near: float,
                    residual_far:  float) -> float:
    """
    计算 SSVI 方向对齐评分。正值表示 SSVI 与 IV Ratio 方向一致。

    buy_near  → 希望近月被低估（residual < 0）、远月被高估（residual > 0）
                align = (residual_far - residual_near) / 2
    sell_near → 希望近月被高估（residual > 0）、远月被低估（residual < 0）
                align = (residual_near - residual_far) / 2
    """
    if np.isnan(residual_near) or np.isnan(residual_far):
        return float('nan')
    if direction == 'buy_near':
        return float((residual_far - residual_near) / 2.0)
    else:  # sell_near
        return float((residual_near - residual_far) / 2.0)


# ══════════════════════════════════════════════════════════════
#  3. Regime 预计算（与 S3.1 完全相同）
# ══════════════════════════════════════════════════════════════
print('[3/9] 预计算市场 Regime（Vol of Vol）...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    idx_ts = (
        df[df['exp_slot']==1]
        .groupby('minute')['index_close'].first()
        .sort_index()
    )
    idx_ts   = idx_ts[idx_ts > 0].dropna()
    log_ret  = np.log(idx_ts / idx_ts.shift(1))
    realized = log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW//4)).std() * np.sqrt(240)
    vov_raw  = realized.rolling(VOV_WINDOW,  min_periods=max(10, VOV_WINDOW//4)).std().dropna()

    vov_shifted  = vov_raw.shift(1).dropna()
    vov_low_thr  = vov_shifted.quantile(REGIME_VOV_LOW_PCT  / 100)
    vov_high_thr = vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100)

    def _classify(v):
        if v <= vov_low_thr:  return 'LOW'
        if v >= vov_high_thr: return 'HIGH'
        return 'MID'

    regime_lk  = {ts: _classify(v) for ts, v in vov_shifted.items()}
    vov_series = vov_shifted

    counts = pd.Series(list(regime_lk.values())).value_counts()
    print(f'  VoV 阈值：LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}')
    print(f'  Regime 分布：{counts.to_dict()}')
else:
    print(f'  Regime 分档已禁用（ENABLED={REGIME_ENABLED}, HAS_IDX={HAS_INDEX_CLOSE}）')


def _get_regime(t: pd.Timestamp) -> str:
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))


def _regime_cfg(t: pd.Timestamp) -> dict:
    if not REGIME_ENABLED or not HAS_INDEX_CLOSE:
        return REGIME_MID
    r = _get_regime(t)
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[r]


# ══════════════════════════════════════════════════════════════
#  4. Delta 查找表
# ══════════════════════════════════════════════════════════════
print('[4/9] 构建 Delta 查找表...')
delta_lk: dict[tuple, float] = {}
if HAS_DELTA:
    for row in df[['minute','call_put','strike_price','delivery_date','delta']].itertuples(index=False):
        if pd.notna(row.delta):
            delta_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = row.delta
    print(f'  Delta 记录：{len(delta_lk):,}')
else:
    print('  无 delta 列，Delta 过滤已禁用')

# ── SSVI 补充查找：log_moneyness & iv（开仓时用）─────────────
# 预建 (minute, cp, K, expiry) → (iv, log_moneyness)
lm_lk: dict[tuple, tuple] = {}
if SSVI_ENABLED:
    valid_lm = df[df['log_moneyness'].notna() & df['iv'].notna() & (df['iv'] > 0)]
    for row in valid_lm[['minute','call_put','strike_price','delivery_date',
                          'iv','log_moneyness']].itertuples(index=False):
        lm_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = (
            float(row.iv), float(row.log_moneyness)
        )
    print(f'  log_moneyness 记录（SSVI 用）：{len(lm_lk):,}')

# ══════════════════════════════════════════════════════════════
#  5. 分钟索引 & 前日成交量
# ══════════════════════════════════════════════════════════════
print('[5/9] 建立分钟索引 & 前日成交量...')
gb          = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
print(f'  总分钟数：{len(all_minutes):,}')

m0_df           = df[df['exp_slot']==1].copy()
m0_df['t_date'] = m0_df['minute'].dt.normalize()
daily_vol       = m0_df.groupby(['t_date','call_put','strike_price','delivery_date'])['bid1_volume'].sum()
prev_vol_lk: dict[tuple, float] = {}
for (cp, K, del_d), grp in m0_df.groupby(['call_put','strike_price','delivery_date']):
    dates_sorted = sorted(grp['t_date'].unique())
    for i in range(1, len(dates_sorted)):
        vol = float(daily_vol.get((dates_sorted[i-1], cp, K, del_d), 0.0))
        prev_vol_lk[(dates_sorted[i], cp, int(K), del_d)] = vol
print(f'  成交量记录：{len(prev_vol_lk):,}')

# ══════════════════════════════════════════════════════════════
#  6. 交易日计数 & 强平窗口
# ══════════════════════════════════════════════════════════════
print('[6/9] 预计算交易日 & 强平窗口...')
all_trade_dates    = sorted(df['minute'].dt.normalize().unique())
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
print(f'  强平窗口：{len(fc_window_start)} 个到期合约')


# ══════════════════════════════════════════════════════════════
#  辅助函数（与 S3.1 相同）
# ══════════════════════════════════════════════════════════════

def _spread_ticks(r: pd.Series) -> int:
    try:
        bid, ask, mid = float(r['bid1']), float(r['ask1']), float(r['mid_price'])
        if mid > 0 and bid > 0 and ask >= bid:
            sp = (ask - bid) / mid
            if sp <= SPREAD_TIER1: return 1
            if sp <= SPREAD_TIER2: return 2
            return 3
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return 2


def _get_row(ms: pd.DataFrame, cp, K, del_d):
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    n = _spread_ticks(r); v = r['bid1']
    if pd.notna(v) and v > 0: return float(v) + n * TICK_SIZE, n
    v = r['mid_price']
    return ((float(v) + n * TICK_SIZE), n) if (pd.notna(v) and v > 0) else (None, 0)


def _exec_sell(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    n = _spread_ticks(r); v = r['ask1']
    if pd.notna(v) and v > 0: return max(float(v) - n * TICK_SIZE, 0.01), n
    v = r['mid_price']
    return (max(float(v) - n * TICK_SIZE, 0.01), n) if (pd.notna(v) and v > 0) else (None, 0)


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


def _is_theta_expired(pos: dict, t: pd.Timestamp) -> bool:
    if THETA_MAX_HOLD_MINUTES is None: return False
    if THETA_MAX_HOLD_DIR is not None and pos['direction'] != THETA_MAX_HOLD_DIR: return False
    return (t - pos['open_time']).total_seconds() / 60 >= THETA_MAX_HOLD_MINUTES


def _make_record(pos, close_time, pk, px_m0, px_m1,
                 reason, sigma, tk0, tk1, regime) -> tuple[dict, float]:
    cp, K, del_m0, del_m1 = pk
    if pos['direction'] == 'sell_near':
        pnl_m0 = pos['open_px_m0'] - px_m0
        pnl_m1 = px_m1 - pos['open_px_m1']
    else:
        pnl_m0 = px_m0 - pos['open_px_m0']
        pnl_m1 = pos['open_px_m1'] - px_m1
    gross = (pnl_m0 + pnl_m1) * CONTRACT_MULT
    comm  = COMMISSION_PER_LEG * 4
    net   = gross - comm
    rec = {
        'open_time':          pos['open_time'],
        'close_time':         close_time,
        'close_date':         close_time.normalize(),
        'call_put':           cp,
        'K':                  K,
        'del_m0':             del_m0.date(),
        'del_m1':             del_m1.date(),
        'direction':          pos['direction'],
        'open_px_m0':         round(pos['open_px_m0'], 4),
        'open_px_m1':         round(pos['open_px_m1'], 4),
        'close_px_m0':        round(px_m0, 4),
        'close_px_m1':        round(px_m1, 4),
        'pnl_m0':             round(pnl_m0, 4),
        'pnl_m1':             round(pnl_m1, 4),
        'pnl_gross':          round(gross, 2),
        'commission':         comm,
        'pnl_net':            round(net, 2),
        'close_reason':       reason,
        'z_at_open':          round(pos['z_open'], 4),
        'iv_ratio_open':      round(pos['iv_ratio_open'], 6),
        'roll_mean_open':     round(pos['roll_mean_open'], 6),
        'roll_std_open':      round(pos['roll_std_open'], 6),
        'hold_minutes':       int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma':        sigma,
        'regime_at_open':     pos.get('regime_at_open', 'MID'),
        'regime_at_close':    regime,
        'open_delta_diff':    round(pos.get('open_delta_diff', float('nan')), 4),
        'capital_used':       round(pos['capital_used'], 2),
        'open_ticks_m0':      pos.get('open_ticks_m0', 2),
        'open_ticks_m1':      pos.get('open_ticks_m1', 2),
        'close_ticks_m0':     tk0,
        'close_ticks_m1':     tk1,
        # ── SSVI 新增字段 ──
        'ssvi_residual_m0':   round(pos.get('ssvi_residual_m0', float('nan')), 5),
        'ssvi_residual_m1':   round(pos.get('ssvi_residual_m1', float('nan')), 5),
        'ssvi_align':         round(pos.get('ssvi_align', float('nan')), 5),
        'ssvi_active':        pos.get('ssvi_active', False),
    }
    return rec, net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环（多σ并行）
# ══════════════════════════════════════════════════════════════
print(f'[7/9] 执行回测（σ={ENTRY_SIGMA_LIST}  SSVI={SSVI_ENABLED}/{SSVI_MODE}）...')

positions_all       = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}
theta_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}
no_open_dates_all   = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all   = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all       = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash      = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used_all    = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_queue      = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_capital_all   = {s: {} for s in ENTRY_SIGMA_LIST}
regime_skip_count   = {s: {'HIGH': 0, 'MID': 0, 'LOW': 0} for s in ENTRY_SIGMA_LIST}
delta_skip_count    = {s: 0 for s in ENTRY_SIGMA_LIST}
ssvi_skip_count     = {s: 0 for s in ENTRY_SIGMA_LIST}   # 因 SSVI 拒绝的开仓次数
ssvi_fallback_count = {s: 0 for s in ENTRY_SIGMA_LIST}   # 因无曲面而 fallback 的次数

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        info = '  '.join(
            f'σ{s}:{len(positions_all[s])}pos/{len(closed_trades_all[s])}cls'
            for s in ENTRY_SIGMA_LIST
        )
        print(f'  [{i:>7,}/{len(all_minutes):,}] {info}')

    ms         = gb.get_group(t)
    t_date     = t.normalize()
    cur_regime = _get_regime(t)
    rcfg       = _regime_cfg(t)

    for sigma in ENTRY_SIGMA_LIST:
        positions     = positions_all[sigma]
        force_pending = force_pending_all[sigma]
        theta_pending = theta_pending_all[sigma]
        no_open_dates = no_open_dates_all[sigma]
        closed_trades = closed_trades_all[sigma]
        daily_pnl     = daily_pnl_all[sigma]
        cq            = cooldown_queue[sigma]
        cap_used      = capital_used_all
        min_pnl       = 0.0

        # ── 0: 解锁冷却资金 ──────────────────────────────
        while cq and cq[0][0] <= t:
            _, amt = cq.popleft()
            available_cash[sigma] += amt

        # ── A: 标记强平 & Theta 时限 ─────────────────────
        for pk, pos in positions.items():
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk); no_open_dates.add(dd_norm)
            if _is_theta_expired(pos, t):
                theta_pending.add(pk)

        # ── B: 强平执行 ─────────────────────────────────
        def _do_close(pk_set, reason_label):
            done = []
            for pk in list(pk_set):
                if pk not in positions:
                    pk_set.discard(pk); continue
                pos2 = positions[pk]
                cp2, K2, del_m0_2, del_m1_2 = pk
                if pos2['direction'] == 'sell_near':
                    (px0, tk0_) = _exec_buy(ms, cp2, K2, del_m0_2)
                    (px1, tk1_) = _exec_sell(ms, cp2, K2, del_m1_2)
                else:
                    (px0, tk0_) = _exec_sell(ms, cp2, K2, del_m0_2)
                    (px1, tk1_) = _exec_buy(ms, cp2, K2, del_m1_2)
                if px0 is not None and px1 is not None:
                    done.append((pk, px0, px1, tk0_, tk1_, reason_label))
            batch_pnl = 0.0
            for pk, px0, px1, tk0_, tk1_, rr in done:
                pos2 = positions.pop(pk); pk_set.discard(pk)
                imm, cool = _capital_close_delta(pos2, px0, px1)
                capital_used_all[sigma]   -= pos2['capital_used']
                available_cash[sigma]     += imm
                if cool > 0 and COOLDOWN_MIN > 0:
                    cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
                else:
                    available_cash[sigma] += cool
                rec, net = _make_record(pos2, t, pk, px0, px1, rr, sigma, tk0_, tk1_, cur_regime)
                closed_trades.append(rec); batch_pnl += net
            return batch_pnl

        min_pnl += _do_close(force_pending, 'force_close')
        min_pnl += _do_close(theta_pending, 'theta_expire')

        # ── C: 信号平仓 ─────────────────────────────────
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending or pk in theta_pending:
                continue
            cp = pk[0]
            sig = signal_lk.get((t, cp))
            if sig is None: continue
            z_exit = (sig['iv_ratio'] - pos['roll_mean_open']) / pos['roll_std_open']
            if abs(z_exit) <= EXIT_ZSCORE:
                sig_close.append(pk)

        for pk in sig_close:
            pos = positions.pop(pk)
            force_pending.discard(pk); theta_pending.discard(pk)
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            else:
                (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            imm, cool = _capital_close_delta(pos, px_m0, px_m1)
            capital_used_all[sigma]   -= pos['capital_used']
            available_cash[sigma]     += imm
            if cool > 0 and COOLDOWN_MIN > 0:
                cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
            else:
                available_cash[sigma] += cool
            rec, net = _make_record(pos, t, pk, px_m0, px_m1,
                                    'signal_revert', sigma, tk0, tk1, cur_regime)
            closed_trades.append(rec); min_pnl += net

        # ── D: 新开仓 ─────────────────────────────────────
        if not rcfg['open_allowed']:
            daily_pnl[t_date]                  = daily_pnl.get(t_date, 0.0) + min_pnl
            daily_capital_all[sigma][t_date]   = capital_used_all[sigma]
            continue

        eff_sigma = sigma * rcfg['sigma_mult']

        for cp in ['C', 'P']:
            sig_base = signal_lk.get((t, cp))
            if sig_base is None: continue
            z_raw = sig_base['z_base']
            if abs(z_raw) < eff_sigma: continue

            direction = 'buy_near' if z_raw > 0 else 'sell_near'

            if rcfg['direction_block'] is not None and direction == rcfg['direction_block']:
                regime_skip_count[sigma][cur_regime] += 1
                continue

            if MAX_POSITIONS is not None and len(positions) >= MAX_POSITIONS:
                break

            ms_m0_all = ms[
                (ms['exp_slot']==1) & (ms['call_put']==cp)
                & ms['moneyness'].between(KS_LO, KS_HI)
                & ms['iv'].notna() & (ms['iv'] > 0)
            ]
            if len(ms_m0_all) == 0: continue

            del_m0      = sorted(ms_m0_all['delivery_date'].unique())[0]
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)
            if del_m0_norm in no_open_dates: continue
            if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS: continue

            ms_m0_del = ms_m0_all[ms_m0_all['delivery_date']==del_m0].copy()
            ms_m0_del['atm_dist'] = (ms_m0_del['moneyness'] - 1.0).abs()
            ms_m0_del = ms_m0_del.sort_values('atm_dist')

            for _, row_m0 in ms_m0_del.iterrows():
                K    = int(row_m0['strike_price'])
                pvol = prev_vol_lk.get((t_date, cp, K, del_m0), 0.0)
                if pvol < MIN_VOLUME_M0: continue

                ms_m1 = ms[(ms['exp_slot']==2) & (ms['call_put']==cp) & (ms['strike_price']==K)]
                if len(ms_m1) == 0: continue
                del_m1 = sorted(ms_m1['delivery_date'].unique())[0]

                pk = (cp, K, del_m0, del_m1)
                if pk in positions: continue

                # ── ① Delta 差值过滤 ───────────────────
                delta_diff = float('nan')
                if DELTA_DIFF_MAX is not None and HAS_DELTA:
                    d_m0 = delta_lk.get((t, cp, K, del_m0), float('nan'))
                    d_m1 = delta_lk.get((t, cp, K, del_m1), float('nan'))
                    if not (np.isnan(d_m0) or np.isnan(d_m1)):
                        delta_diff = abs(d_m1 - d_m0)
                        if delta_diff > DELTA_DIFF_MAX:
                            delta_skip_count[sigma] += 1; continue

                # ── ② SSVI 辅助判断（新增）─────────────
                ssvi_residual_m0 = float('nan')
                ssvi_residual_m1 = float('nan')
                ssvi_align       = float('nan')
                ssvi_active      = False

                if SSVI_ENABLED:
                    lm_m0 = lm_lk.get((t, cp, K, del_m0))
                    lm_m1 = lm_lk.get((t, cp, K, del_m1))

                    if lm_m0 is not None and lm_m1 is not None:
                        iv_m0_, k_m0 = lm_m0
                        iv_m1_, k_m1 = lm_m1
                        r_m0 = _compute_ssvi_residual(t_date, del_m0, cp, iv_m0_, k_m0)
                        r_m1 = _compute_ssvi_residual(t_date, del_m1, cp, iv_m1_, k_m1)
                        al   = _ssvi_alignment(direction, r_m0, r_m1)

                        ssvi_residual_m0 = r_m0
                        ssvi_residual_m1 = r_m1
                        ssvi_align       = al

                        if not np.isnan(al):
                            ssvi_active = True
                            if SSVI_MODE in ('confirm', 'filter'):
                                if al <= SSVI_ALIGN_THRESHOLD:
                                    ssvi_skip_count[sigma] += 1; continue
                            elif SSVI_MODE == 'boost':
                                eff_z_boosted = z_raw * (1.0 + SSVI_WEIGHT * np.tanh(al))
                                if abs(eff_z_boosted) < eff_sigma:
                                    ssvi_skip_count[sigma] += 1; continue
                        else:
                            # 曲面不可用
                            if SSVI_MODE == 'filter':
                                ssvi_skip_count[sigma] += 1; continue
                            ssvi_fallback_count[sigma] += 1  # confirm/boost → fallback

                # ── 执行价格 ─────────────────────────────
                if direction == 'sell_near':
                    (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                else:
                    (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)

                if px_m0 is None or px_m1 is None: continue

                # ── 资金约束检查 ─────────────────────────
                cap_needed = _capital_open(direction, px_m0, px_m1)
                if cap_needed > available_cash[sigma]: continue

                available_cash[sigma]       -= cap_needed
                capital_used_all[sigma]     += cap_needed

                positions[pk] = {
                    'direction':         direction,
                    'open_time':         t,
                    'del_m0':            del_m0,
                    'del_m1':            del_m1,
                    'open_px_m0':        px_m0,
                    'open_px_m1':        px_m1,
                    'z_open':            z_raw,
                    'iv_ratio_open':     sig_base['iv_ratio'],
                    'roll_mean_open':    sig_base['roll_mean_base'],
                    'roll_std_open':     sig_base['roll_std_base'],
                    'open_ticks_m0':     tk0,
                    'open_ticks_m1':     tk1,
                    'capital_used':      cap_needed,
                    'regime_at_open':    cur_regime,
                    'open_delta_diff':   delta_diff,
                    # SSVI
                    'ssvi_residual_m0':  ssvi_residual_m0,
                    'ssvi_residual_m1':  ssvi_residual_m1,
                    'ssvi_align':        ssvi_align,
                    'ssvi_active':       ssvi_active,
                }
                break  # 找到第一个满足条件的行权价即开仓

        daily_pnl[t_date]                = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_capital_all[sigma][t_date] = capital_used_all[sigma]

# ── 期末清仓 ──────────────────────────────────────────────────
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    if positions_all[sigma]:
        print(f'  ⚠ σ={sigma}: 期末 {len(positions_all[sigma])} 笔未平仓，强制清仓')
        for pk, pos in list(positions_all[sigma].items()):
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                (px0, tk0) = _exec_buy(ms_last, cp, K, del_m0)
                if px0 is None: px0, tk0 = pos['open_px_m0'], 2
                (px1, tk1) = _exec_sell(ms_last, cp, K, del_m1)
                if px1 is None: px1, tk1 = pos['open_px_m1'], 2
            else:
                (px0, tk0) = _exec_sell(ms_last, cp, K, del_m0)
                if px0 is None: px0, tk0 = pos['open_px_m0'], 2
                (px1, tk1) = _exec_buy(ms_last, cp, K, del_m1)
                if px1 is None: px1, tk1 = pos['open_px_m1'], 2
            imm, cool = _capital_close_delta(pos, px0, px1)
            capital_used_all[sigma]   -= pos['capital_used']
            available_cash[sigma]     += imm + cool
            rec, net = _make_record(pos, t_last, pk, px0, px1,
                                    'end_of_data', sigma, tk0, tk1, 'MID')
            closed_trades_all[sigma].append(rec)
            daily_pnl_all[sigma][t_last.normalize()] = (
                daily_pnl_all[sigma].get(t_last.normalize(), 0.0) + net
            )

print('\n  过滤统计：')
for sigma in ENTRY_SIGMA_LIST:
    print(f'  σ={sigma}: Delta跳过={delta_skip_count[sigma]}  '
          f'Regime跳过(H/M/L)=({regime_skip_count[sigma]["HIGH"]}/'
          f'{regime_skip_count[sigma]["MID"]}/{regime_skip_count[sigma]["LOW"]})  '
          f'SSVI拒绝={ssvi_skip_count[sigma]}  SSVI-fallback={ssvi_fallback_count[sigma]}')


# ══════════════════════════════════════════════════════════════
#  8. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[8/9] 统计与输出...')

SIGMA_COLORS = {1.0: '#7c3aed', 1.5: '#2563eb', 2.0: '#16a34a',
                2.5: '#16a34a', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows    = []
all_trades_dfs  = {}
all_pnl_ts      = {}
all_cap_ts      = {}

# ── 参数快照（含 SSVI 新增参数）────────────────────────────
params_snap = {
    'ROLLING_WIN': ROLLING_WIN, 'MIN_PERIODS': MIN_PERIODS,
    'ENTRY_SIGMA_LIST': str(ENTRY_SIGMA_LIST), 'EXIT_ZSCORE': EXIT_ZSCORE,
    'KS_LO': KS_LO, 'KS_HI': KS_HI,
    'TICK_SIZE': TICK_SIZE, 'CONTRACT_MULT': CONTRACT_MULT,
    'SPREAD_TIER1': SPREAD_TIER1, 'SPREAD_TIER2': SPREAD_TIER2,
    'MIN_VOLUME_M0': MIN_VOLUME_M0, 'NO_OPEN_DAYS': NO_OPEN_DAYS,
    'FORCE_CLOSE_DAYS': FORCE_CLOSE_DAYS,
    'FORCE_CLOSE_HOUR': FORCE_CLOSE_HOUR, 'FORCE_CLOSE_MIN': FORCE_CLOSE_MIN,
    'MAX_POSITIONS': MAX_POSITIONS, 'COMMISSION_PER_LEG': COMMISSION_PER_LEG,
    'INITIAL_CAPITAL': INITIAL_CAPITAL, 'MARGIN_RATIO': MARGIN_RATIO,
    'COOLDOWN_MIN': COOLDOWN_MIN,
    'DELTA_DIFF_MAX': DELTA_DIFF_MAX,
    'THETA_MAX_HOLD_DIR': THETA_MAX_HOLD_DIR,
    'THETA_MAX_HOLD_MINUTES': THETA_MAX_HOLD_MINUTES,
    'REGIME_ENABLED': REGIME_ENABLED,
    'REGIME_WINDOW': REGIME_WINDOW, 'VOV_WINDOW': VOV_WINDOW,
    'REGIME_VOV_LOW_PCT': REGIME_VOV_LOW_PCT,
    'REGIME_VOV_HIGH_PCT': REGIME_VOV_HIGH_PCT,
    'REGIME_LOW': str(REGIME_LOW), 'REGIME_MID': str(REGIME_MID),
    'REGIME_HIGH': str(REGIME_HIGH),
    'SSVI_ENABLED': SSVI_ENABLED,
    'SSVI_MODE': SSVI_MODE,
    'SSVI_MIN_POINTS': SSVI_MIN_POINTS,
    'SSVI_MAX_RMSE': SSVI_MAX_RMSE,
    'SSVI_ALIGN_THRESHOLD': SSVI_ALIGN_THRESHOLD,
    'SSVI_WEIGHT': SSVI_WEIGHT,
    'SSVI_WIDE_LO': SSVI_WIDE_LO, 'SSVI_WIDE_HI': SSVI_WIDE_HI,
    'run_ts': RUN_TS,
    'data_dir': str(DATA_DIR),
    'data_start': str(all_trade_dates[0].date()),
    'data_end':   str(all_trade_dates[-1].date()),
}
pd.DataFrame(list(params_snap.items()), columns=['param','value']).to_csv(
    _out('params.csv'), index=False, encoding='utf-8-sig'
)
print(f'  → {_out("params.csv").name}')

for sigma in ENTRY_SIGMA_LIST:
    trades_df = pd.DataFrame(closed_trades_all[sigma])
    if trades_df.empty:
        print(f'  ⚠ σ={sigma}: 无已平仓交易'); continue

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['close_date'] = pd.to_datetime(trades_df['close_date'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    pnl_ts   = (pd.Series(daily_pnl_all[sigma]).sort_index()
                 .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0))
    cum_pnl  = pnl_ts.cumsum()
    roll_max = cum_pnl.cummax()
    drawdown = cum_pnl - roll_max
    max_dd   = drawdown.min()
    non_zero = pnl_ts[pnl_ts != 0]
    sharpe   = (non_zero.mean() / non_zero.std() * np.sqrt(252)
                if len(non_zero) > 1 and non_zero.std() > 0 else 0)

    cap_ts   = (pd.Series(daily_capital_all[sigma]).sort_index()
                 .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
                 .ffill().fillna(0))

    total_pnl    = trades_df['pnl_net'].sum()
    win_mask     = trades_df['pnl_net'] > 0
    win_rate     = win_mask.mean()
    avg_win      = trades_df.loc[win_mask,  'pnl_net'].mean() if win_mask.any()  else 0
    avg_loss     = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0
    pf           = (trades_df.loc[win_mask, 'pnl_net'].sum() /
                    abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
                    if (~win_mask).any() and trades_df.loc[~win_mask,'pnl_net'].sum() != 0
                    else float('inf'))
    max_cap      = cap_ts.max()
    ann_days     = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret_cap  = (total_pnl / max(max_cap, 1)) * (365 / max(ann_days, 1)) * 100
    ann_ret_init = (total_pnl / INITIAL_CAPITAL) * (365 / max(ann_days, 1)) * 100

    tick_cols = ['open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1']
    tick_cost = (trades_df[tick_cols].sum(axis=1) * TICK_SIZE * CONTRACT_MULT).sum() \
                if all(c in trades_df.columns for c in tick_cols) else 0

    # SSVI 活跃比率
    ssvi_rate = trades_df['ssvi_active'].mean() if 'ssvi_active' in trades_df.columns else 0.0
    ssvi_win  = (trades_df[trades_df['ssvi_active']==True]['pnl_net'] > 0).mean() \
                if 'ssvi_active' in trades_df.columns else 0.0
    ssvi_win_fb = (trades_df[trades_df['ssvi_active']==False]['pnl_net'] > 0).mean() \
                  if 'ssvi_active' in trades_df.columns else 0.0

    all_trades_dfs[sigma] = trades_df
    all_pnl_ts[sigma]     = (pnl_ts, cum_pnl, drawdown, roll_max)
    all_cap_ts[sigma]     = cap_ts

    summary_rows.append({
        'sigma': sigma, 'n_trades': len(trades_df),
        'total_pnl': total_pnl, 'win_rate': win_rate,
        'sharpe': sharpe, 'max_dd': max_dd, 'max_cap': max_cap,
        'ann_ret_cap': ann_ret_cap, 'ann_ret_init': ann_ret_init,
        'tick_cost': tick_cost,
        'delta_skip': delta_skip_count[sigma],
        'regime_skip_high': regime_skip_count[sigma]['HIGH'],
        'ssvi_skip': ssvi_skip_count[sigma],
        'ssvi_fallback': ssvi_fallback_count[sigma],
        'ssvi_active_rate': ssvi_rate,
    })

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 4.0  |  σ={sigma}  |  run={RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  Margin折扣{MARGIN_RATIO}  冷却{COOLDOWN_MIN}min')
    print(f'  SSVI：{SSVI_ENABLED}  Mode={SSVI_MODE}  AlignThr={SSVI_ALIGN_THRESHOLD}')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} P{(trades_df["call_put"]=="P").sum()})')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}  tick：{tick_cost:,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}（{max_cap/INITIAL_CAPITAL*100:.1f}%）  '
          f'年化(峰)：{ann_ret_cap:.1f}%  年化(初)：{ann_ret_init:.2f}%')
    print(f'  过滤：Delta={delta_skip_count[sigma]}  '
          f'SSVI拒绝={ssvi_skip_count[sigma]}  '
          f'SSVI-fallback={ssvi_fallback_count[sigma]}  '
          f'SSVI活跃率={ssvi_rate:.1%}')
    print(f'  SSVI激活胜率={ssvi_win:.1%}  fallback胜率={ssvi_win_fb:.1%}')
    print('\n  月度绩效：')
    mo = trades_df.groupby('month').agg(
        n=('pnl_net','count'), pnl=('pnl_net','sum'),
        wr=('pnl_net', lambda x: (x>0).mean())
    )
    for m, row in mo.iterrows():
        print(f'  {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    if 'regime_at_open' in trades_df.columns:
        print('\n  按 Regime 开仓分布：')
        for r, g in trades_df.groupby('regime_at_open'):
            print(f'    {r}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
                  f'胜率={(g["pnl_net"]>0).mean():.0%}')

    # 保存 CSV
    col_order = [
        'open_time','close_time','close_date','call_put','K','direction',
        'del_m0','del_m1','hold_minutes','close_reason',
        'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
        'pnl_m0','pnl_m1','pnl_gross','commission','pnl_net',
        'z_at_open','iv_ratio_open','roll_mean_open','roll_std_open',
        'entry_sigma','regime_at_open','regime_at_close',
        'open_delta_diff','capital_used',
        'open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1',
        'ssvi_residual_m0','ssvi_residual_m1','ssvi_align','ssvi_active',
    ]
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values('open_time').to_csv(
        _out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig'
    )
    cap_df = cap_ts.reset_index()
    cap_df.columns = ['date','capital_used']
    cap_df['available_cash']  = INITIAL_CAPITAL - cap_df['capital_used']
    cap_df['utilization_pct'] = cap_df['capital_used'] / INITIAL_CAPITAL * 100
    cap_df.to_csv(_out(f'capital_{sigma}sigma.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out(f"trades_{sigma}sigma.csv").name}')

combined = pd.concat(
    [all_trades_dfs[s] for s in ENTRY_SIGMA_LIST if s in all_trades_dfs],
    ignore_index=True,
)
combined.sort_values(['entry_sigma','open_time']).to_csv(
    _out('trades_all.csv'), index=False, encoding='utf-8-sig'
)
print(f'\n  → {_out("trades_all.csv").name}')


# ══════════════════════════════════════════════════════════════
#  图1：净值曲线 + Regime + VoV
# ══════════════════════════════════════════════════════════════
n_panels = 6 if (REGIME_ENABLED and vov_series is not None) else 5
heights  = [3, 1.5, 1.2, 1.0, 1.2] if n_panels == 5 else [3, 1.5, 1.2, 1.0, 1.0, 1.2]
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                           gridspec_kw={'height_ratios': heights})
fig1.suptitle(
    f'Backtest 4.0  |  IV Ratio 均值回归 + SSVI 曲面辅助  |  {RUN_TS}\n'
    f'SSVI_MODE={SSVI_MODE}  AlignThr={SSVI_ALIGN_THRESHOLD}  '
    f'初始{INITIAL_CAPITAL/1e4:.0f}万  σ={ENTRY_SIGMA_LIST}',
    fontsize=11, fontweight='bold', y=1.01,
)

ax_eq = axes[0]; ax_eq.set_facecolor('#f9fafb')
ax_eq.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts: continue
    _, cum, _, _ = all_pnl_ts[sigma]
    n = len(all_trades_dfs[sigma]) if sigma in all_trades_dfs else 0
    r = next((x for x in summary_rows if x['sigma']==sigma), {})
    ax_eq.plot(cum.index, cum.values/1e4, color=SIGMA_COLORS.get(sigma,'gray'), lw=1.8,
               label=f'{sigma}σ n={n} 净利={r.get("total_pnl",0):+,.0f} Sharpe={r.get("sharpe",0):.2f}')
ax_eq.set_ylabel('累计P&L（万元）'); ax_eq.legend(fontsize=8)
ax_eq.set_title('(a) 三σ累计净值', fontsize=10)
ax_eq.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_eq.tick_params(axis='x', rotation=30); ax_eq.grid(True, alpha=0.2, ls='--')

ax_mo = axes[1]; ax_mo.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts: continue
    pnl_ts, *_ = all_pnl_ts[sigma]
    mo = pnl_ts.resample('ME').sum() / 1e4
    ax_mo.plot(mo.index, mo.values, color=SIGMA_COLORS.get(sigma,'gray'),
               lw=1.2, marker='o', markersize=3)
ax_mo.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_mo.set_ylabel('月度P&L（万）')
ax_mo.set_title('(b) 月度P&L', fontsize=10)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30); ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[2]; ax_cap.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_cap_ts: continue
    cap = all_cap_ts[sigma]
    ax_cap.fill_between(cap.index, 0, cap.values/1e4, alpha=0.2, color=SIGMA_COLORS.get(sigma,'gray'))
    ax_cap.plot(cap.index, cap.values/1e4, color=SIGMA_COLORS.get(sigma,'gray'), lw=1.0)
ax_cap.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.6)
ax_cap.set_ylabel('资金占用（万）')
ax_cap.set_title('(c) 资金占用', fontsize=10)
ax_cap.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_cap.tick_params(axis='x', rotation=30); ax_cap.grid(True, alpha=0.2, ls='--')

ax_sig = axes[3]; ax_sig.set_facecolor('#f9fafb')
for cp, c, ls_ in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = sig_df[sig_df['call_put']==cp].sort_values('minute')
    if not sub.empty:
        ax_sig.plot(sub['minute'], sub['iv_ratio'], color=c, lw=0.5, ls=ls_, alpha=0.45,
                    label=f'{"Call" if cp=="C" else "Put"} IV Ratio')
        ax_sig.plot(sub['minute'], sub['roll_mean_base'], color=c, lw=1.0, ls=':', alpha=0.4)
ax_sig.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax_sig.set_ylabel('IV Ratio'); ax_sig.legend(fontsize=8)
ax_sig.set_title(f'(d) IV Ratio 信号（窗口={ROLLING_WIN}min）', fontsize=9)
ax_sig.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_sig.tick_params(axis='x', rotation=30); ax_sig.grid(True, alpha=0.2, ls='--')

# SSVI 对齐评分时序
ax_ssvi = axes[4]; ax_ssvi.set_facecolor('#f9fafb')
if any(s in all_trades_dfs for s in ENTRY_SIGMA_LIST):
    ref_sigma = ENTRY_SIGMA_LIST[0]
    if ref_sigma in all_trades_dfs:
        tdf = all_trades_dfs[ref_sigma]
        active = tdf[tdf['ssvi_active'] == True]
        inactive = tdf[tdf['ssvi_active'] == False]
        if not active.empty:
            ax_ssvi.scatter(active['open_time'], active['ssvi_align'],
                            c=[C_GREEN if v > 0 else C_RED for v in active['ssvi_align']],
                            s=12, alpha=0.6, label='SSVI激活')
        if not inactive.empty:
            ax_ssvi.scatter(inactive['open_time'], [0]*len(inactive),
                            c=C_GRAY, s=8, alpha=0.3, marker='x', label='fallback/无曲面')
        ax_ssvi.axhline(SSVI_ALIGN_THRESHOLD, color='#e67e22', lw=1.0, ls=':', alpha=0.9,
                        label=f'对齐阈值={SSVI_ALIGN_THRESHOLD}')
ax_ssvi.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_ssvi.set_ylabel('SSVI 对齐评分'); ax_ssvi.legend(fontsize=8)
ax_ssvi.set_title(f'(e) SSVI 对齐评分（σ={ref_sigma if ENTRY_SIGMA_LIST else "?"}）', fontsize=9)
ax_ssvi.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_ssvi.tick_params(axis='x', rotation=30); ax_ssvi.grid(True, alpha=0.2, ls='--')

if n_panels == 6 and vov_series is not None:
    ax_vov = axes[5]; ax_vov.set_facecolor('#f9fafb')
    ax_vov.plot(vov_series.index, vov_series.values, color='#7c3aed', lw=0.8, alpha=0.7)
    ax_vov.axhline(vov_low_thr,  color='#16a34a', lw=1.0, ls='--', alpha=0.8,
                   label=f'LOW≤{vov_low_thr:.4f}')
    ax_vov.axhline(vov_high_thr, color='#dc2626', lw=1.0, ls='--', alpha=0.8,
                   label=f'HIGH≥{vov_high_thr:.4f}')
    ax_vov.set_ylabel('Vol of Vol'); ax_vov.legend(fontsize=8)
    ax_vov.set_title('(f) 市场Regime（Vol of Vol）', fontsize=9)
    ax_vov.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax_vov.tick_params(axis='x', rotation=30); ax_vov.grid(True, alpha=0.2, ls='--')

plt.tight_layout()
fig1.savefig(_out('pnl_curve.png'), bbox_inches='tight', dpi=150)
plt.close(fig1)
print(f'\n  → {_out("pnl_curve.png").name}')


# ══════════════════════════════════════════════════════════════
#  图2：多维度分析（每个 σ）
# ══════════════════════════════════════════════════════════════
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs: continue
    trades_df = all_trades_dfs[sigma].sort_values('close_time').reset_index(drop=True)
    trades_df['cum_pnl']  = trades_df['pnl_net'].cumsum()
    trades_df['trade_no'] = range(1, len(trades_df)+1)
    pnl_ts, cum_pnl, drawdown, roll_max = all_pnl_ts[sigma]
    cap_ts = all_cap_ts[sigma]
    r      = next((x for x in summary_rows if x['sigma']==sigma), {})
    clr    = SIGMA_COLORS.get(sigma, 'gray')

    fig2 = plt.figure(figsize=(22, 20))
    fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(4, 3, figure=fig2, hspace=0.5, wspace=0.38,
                           left=0.06, right=0.97, top=0.92, bottom=0.05)

    regime_colors = {'LOW':'#16a34a','MID':'#2563eb','HIGH':'#dc2626'}

    # ① 累积净值
    ax1 = fig2.add_subplot(gs[0, :])
    ax1.set_facecolor('#fdfdfd')
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']>=0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']<0, alpha=0.2, color=C_RED)
    ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
    for _, row in trades_df.iterrows():
        mc = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk = {'signal_revert':'o','force_close':'^','theta_expire':'s',
              'end_of_data':'x'}.get(row['close_reason'],'o')
        rc = regime_colors.get(row.get('regime_at_open','MID'), C_GRAY)
        ssvi_edge = '#f39c12' if row.get('ssvi_active', False) else rc
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc, marker=mk,
                    s=22 if row.get('ssvi_active', False) else 14,
                    zorder=6, alpha=0.7, edgecolors=ssvi_edge, linewidths=0.9)
    ax1.set_title(
        f'Backtest 4.0 σ={sigma} | 净利={r.get("total_pnl",0):+,.0f}元  '
        f'胜率={r.get("win_rate",0):.1%}  Sharpe={r.get("sharpe",0):.3f}  '
        f'年化(峰)={r.get("ann_ret_cap",0):.1f}%  SSVI活跃={r.get("ssvi_active_rate",0):.1%}',
        fontsize=10, fontweight='bold')
    ax1.set_xlabel('交易笔序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[
        mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈'),
        mpatches.Patch(color=C_RED,   alpha=0.7, label='亏'),
        plt.scatter([],[],marker='o',c=C_GRAY,s=14,label='信号平仓'),
        plt.scatter([],[],marker='^',c=C_GRAY,s=25,label='强平/时限'),
        mpatches.Patch(color='#f39c12', alpha=0.7, label='SSVI激活'),
        mpatches.Patch(color='#16a34a', alpha=0.7, label='开于LOW'),
        mpatches.Patch(color='#2563eb', alpha=0.7, label='开于MID'),
        mpatches.Patch(color='#dc2626', alpha=0.7, label='开于HIGH'),
    ], fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.25, ls='--')

    # ② 月度 PnL
    ax2b = fig2.add_subplot(gs[1, 0]); ax2b.set_facecolor('#fdfdfd')
    mo = trades_df.groupby('month')['pnl_net'].sum().reset_index()
    mo['ms'] = mo['month'].astype(str)
    ax2b.bar(range(len(mo)), mo['pnl_net'],
             color=[C_GREEN if v>=0 else C_RED for v in mo['pnl_net']],
             alpha=0.8, width=0.7)
    ax2b.axhline(0, color='black', lw=0.8)
    ax2b.set_xticks(range(len(mo))); ax2b.set_xticklabels(mo['ms'], rotation=70, fontsize=7)
    ax2b.set_title('月度盈亏', fontsize=11, fontweight='bold')
    ax2b.grid(axis='y', alpha=0.25, ls='--')

    # ③ Regime 分布
    ax3b = fig2.add_subplot(gs[1, 1]); ax3b.set_facecolor('#fdfdfd')
    if 'regime_at_open' in trades_df.columns:
        rg = trades_df.groupby('regime_at_open')['pnl_net'].agg(['sum','count','mean']).reset_index()
        colors_r = [regime_colors.get(r,'gray') for r in rg['regime_at_open']]
        bars = ax3b.bar(rg['regime_at_open'], rg['sum'], color=colors_r, alpha=0.8, edgecolor='white')
        for bar, row in zip(bars, rg.itertuples()):
            wr = (trades_df[trades_df['regime_at_open']==row.regime_at_open]['pnl_net'] > 0).mean()
            ax3b.text(bar.get_x()+bar.get_width()/2, row.sum+(200 if row.sum>=0 else -800),
                      f'{row.count}笔\n{wr:.0%}', ha='center', fontsize=8)
    ax3b.axhline(0, color='black', lw=0.8)
    ax3b.set_title('Regime 盈亏分布', fontsize=10, fontweight='bold')
    ax3b.grid(axis='y', alpha=0.25, ls='--')

    # ④ z-score vs PnL
    ax4b = fig2.add_subplot(gs[1, 2]); ax4b.set_facecolor('#fdfdfd')
    for cp, mk in [('C','o'), ('P','s')]:
        sub = trades_df[trades_df['call_put']==cp]
        ax4b.scatter(sub['z_at_open'], sub['pnl_net'],
                     c=[C_GREEN if v>0 else C_RED for v in sub['pnl_net']],
                     marker=mk, s=28, alpha=0.55, edgecolors='white', lw=0.3,
                     label=f'{"Call" if cp=="C" else "Put"}')
    if len(trades_df) > 2:
        zf = np.polyfit(trades_df['z_at_open'], trades_df['pnl_net'], 1)
        xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
        ax4b.plot(xs, np.poly1d(zf)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7)
    ax4b.axhline(0, color='black', lw=0.8)
    ax4b.axvline( sigma, color='#e67e22', lw=1, ls=':', alpha=0.9)
    ax4b.axvline(-sigma, color='#e67e22', lw=1, ls=':', alpha=0.9)
    ax4b.set_title('z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
    ax4b.set_xlabel('z@open'); ax4b.set_ylabel('净利（元）'); ax4b.legend(fontsize=8)
    ax4b.grid(True, alpha=0.25, ls='--')

    # ⑤ SSVI 对齐评分 vs PnL（新增）
    ax5b = fig2.add_subplot(gs[2, 0]); ax5b.set_facecolor('#fdfdfd')
    ssvi_active_df = trades_df[trades_df['ssvi_active'] == True].dropna(subset=['ssvi_align'])
    if not ssvi_active_df.empty:
        ax5b.scatter(ssvi_active_df['ssvi_align'], ssvi_active_df['pnl_net'],
                     c=[C_GREEN if v>0 else C_RED for v in ssvi_active_df['pnl_net']],
                     s=30, alpha=0.6, edgecolors='white', lw=0.3)
        if len(ssvi_active_df) > 2:
            zf2 = np.polyfit(ssvi_active_df['ssvi_align'], ssvi_active_df['pnl_net'], 1)
            xs2 = np.linspace(ssvi_active_df['ssvi_align'].min(),
                              ssvi_active_df['ssvi_align'].max(), 100)
            ax5b.plot(xs2, np.poly1d(zf2)(xs2), color='#7c3aed', lw=1.5, ls='--', alpha=0.7)
    ax5b.axhline(0, color='black', lw=0.8)
    ax5b.axvline(SSVI_ALIGN_THRESHOLD, color='#e67e22', lw=1, ls=':', alpha=0.9)
    ax5b.set_title('SSVI 对齐评分 vs 盈亏', fontsize=11, fontweight='bold')
    ax5b.set_xlabel('align_score'); ax5b.set_ylabel('净利（元）')
    ax5b.grid(True, alpha=0.25, ls='--')

    # ⑥ SSVI 激活 vs Fallback 胜率对比
    ax6b = fig2.add_subplot(gs[2, 1]); ax6b.set_facecolor('#fdfdfd')
    ssvi_on  = trades_df[trades_df['ssvi_active'] == True]['pnl_net']
    ssvi_off = trades_df[trades_df['ssvi_active'] == False]['pnl_net']
    groups   = {'SSVI激活': ssvi_on, 'Fallback': ssvi_off}
    for gi, (label, grp) in enumerate(groups.items()):
        if grp.empty: continue
        wr = (grp > 0).mean()
        ax6b.bar(gi, wr, color='#7c3aed' if gi==0 else '#95a5a6', alpha=0.8,
                 label=f'{label} {wr:.1%} (n={len(grp)})', edgecolor='white')
        ax6b.text(gi, wr+0.01, f'{wr:.1%}\nn={len(grp)}',
                  ha='center', va='bottom', fontsize=9)
    ax6b.axhline(0.5, color='gray', lw=0.8, ls='--', alpha=0.6)
    ax6b.set_xticks([0,1]); ax6b.set_xticklabels(['SSVI激活','Fallback'])
    ax6b.set_ylim(0, 1.0); ax6b.set_title('SSVI激活 vs Fallback 胜率', fontsize=10, fontweight='bold')
    ax6b.grid(axis='y', alpha=0.25, ls='--')

    # ⑦ 持仓时间分布
    ax7b = fig2.add_subplot(gs[2, 2]); ax7b.set_facecolor('#fdfdfd')
    for reason, c, lb in [('force_close', C_RED, '强平'),
                           ('signal_revert', C_GREEN, '信号'),
                           ('theta_expire', '#7c3aed', 'Theta时限')]:
        sub = trades_df[trades_df['close_reason']==reason]['hold_minutes']
        if len(sub):
            ax7b.hist(sub, bins=25, alpha=0.65, color=c,
                      label=f'{lb}(n={len(sub)})', edgecolor='white', lw=0.4)
    ax7b.set_title('持仓分钟数分布', fontsize=11, fontweight='bold')
    ax7b.set_xlabel('分钟'); ax7b.set_ylabel('笔数'); ax7b.legend(fontsize=9)
    ax7b.grid(axis='y', alpha=0.25, ls='--')

    # ⑧ 资金占用
    ax8b = fig2.add_subplot(gs[3, 0]); ax8b.set_facecolor('#fdfdfd')
    ax8b.fill_between(cap_ts.index, 0, cap_ts.values/1e4, alpha=0.3, color=clr)
    ax8b.plot(cap_ts.index, cap_ts.values/1e4, color=clr, lw=1.2)
    ax8b.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.7)
    ax8b.set_title(f'资金占用  峰值={r.get("max_cap",0)/1e4:.0f}万  '
                   f'利用率={r.get("max_cap",0)/INITIAL_CAPITAL*100:.1f}%',
                   fontsize=10, fontweight='bold')
    ax8b.set_ylabel('万元')
    ax8b.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax8b.tick_params(axis='x', rotation=30); ax8b.grid(True, alpha=0.25, ls='--')

    # ⑨ 方向 × 期权类型
    ax9b = fig2.add_subplot(gs[3, 1]); ax9b.set_facecolor('#fdfdfd')
    grp = trades_df.groupby(['direction','call_put'])['pnl_net'].agg(['sum','count']).reset_index()
    grp['label'] = (
        grp['direction'].map({'sell_near':'卖近/买远','buy_near':'买近/卖远'})
        + '\n' + grp['call_put'].map({'C':'Call','P':'Put'})
    )
    bars9 = ax9b.barh(grp['label'], grp['sum'],
                      color=[C_GREEN if v>=0 else C_RED for v in grp['sum']],
                      alpha=0.85, edgecolor='white')
    ax9b.axvline(0, color='black', lw=0.8)
    for bar, rr in zip(bars9, grp.itertuples()):
        ax9b.text(rr.sum+(50 if rr.sum>=0 else -50),
                  bar.get_y()+bar.get_height()/2,
                  f'{rr.sum:+,.0f}元 ({rr.count}笔)',
                  va='center', ha='left' if rr.sum>=0 else 'right', fontsize=8)
    ax9b.set_title('方向×期权类型', fontsize=11, fontweight='bold')
    ax9b.grid(axis='x', alpha=0.25, ls='--')

    # ⑩ 近远月残差联合分布（SSVI 激活笔）
    ax10b = fig2.add_subplot(gs[3, 2]); ax10b.set_facecolor('#fdfdfd')
    if not ssvi_active_df.empty:
        sc = ax10b.scatter(ssvi_active_df['ssvi_residual_m0'],
                           ssvi_active_df['ssvi_residual_m1'],
                           c=[C_GREEN if v>0 else C_RED for v in ssvi_active_df['pnl_net']],
                           s=25, alpha=0.6, edgecolors='white', lw=0.3)
        ax10b.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
        ax10b.axvline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
        # 理论上买近应在第II象限（near残差<0, far残差>0）
        # 卖近应在第IV象限（near残差>0, far残差<0）
        ax10b.text(ax10b.get_xlim()[0]*0.9 if ax10b.get_xlim()[0] < 0 else 0.01,
                   ax10b.get_ylim()[1]*0.85 if len(ax10b.get_ylim()) else 0.01,
                   'Ⅱ: buy_near区', fontsize=8, color='#16a34a', alpha=0.7)
    ax10b.set_xlabel('近月 SVI 残差'); ax10b.set_ylabel('远月 SVI 残差')
    ax10b.set_title('近月 vs 远月 SVI 残差分布', fontsize=10, fontweight='bold')
    ax10b.grid(True, alpha=0.25, ls='--')

    fig2.suptitle(
        f'Backtest 4.0 多维分析  σ={sigma}  |  {RUN_TS}  |  '
        f'SSVI_MODE={SSVI_MODE}  AlignThr={SSVI_ALIGN_THRESHOLD}',
        fontsize=12, fontweight='bold', color=C_DARK, y=0.975,
    )
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), dpi=150,
                 bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig2)
    print(f'  → {_out(f"analysis_{sigma}sigma.png").name}')


# ══════════════════════════════════════════════════════════════
#  9. SSVI 曲面质量汇总图
# ══════════════════════════════════════════════════════════════
print('[9/9] SSVI 质量汇总...')

if SSVI_ENABLED and ssvi_quality_rows:
    qdf = pd.DataFrame(ssvi_quality_rows)
    qdf['date'] = pd.to_datetime(qdf['date'])

    fig3, (axq1, axq2) = plt.subplots(2, 1, figsize=(16, 8))
    fig3.suptitle(f'SSVI 曲面拟合质量  |  {RUN_TS}', fontsize=11, fontweight='bold')

    ok  = qdf[qdf['status']=='ok']
    rej = qdf[qdf['status']=='rejected_rmse']

    if not ok.empty:
        for cp, c in [('C','#2563eb'), ('P','#dc2626')]:
            sub = ok[ok['call_put']==cp]
            axq1.scatter(sub['date'], sub['rmse_iv'],
                         c=c, s=12, alpha=0.6, label=f'{cp} ok (n={len(sub)})')
    if not rej.empty:
        axq1.scatter(rej['date'], rej['rmse_iv'],
                     c='gray', s=18, marker='x', alpha=0.8,
                     label=f'rejected (n={len(rej)})')
    axq1.axhline(SSVI_MAX_RMSE, color='orange', lw=1.0, ls='--',
                 alpha=0.9, label=f'RMSE上限={SSVI_MAX_RMSE}')
    axq1.set_ylabel('RMSE IV'); axq1.legend(fontsize=8)
    axq1.set_title('每日 SVI 切片拟合 RMSE（IV 单位）', fontsize=10)
    axq1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axq1.tick_params(axis='x', rotation=30); axq1.grid(True, alpha=0.2, ls='--')

    if not ok.empty:
        daily_ok = ok.groupby('date').size()
        axq2.bar(daily_ok.index, daily_ok.values, width=1.5,
                 color='#2563eb', alpha=0.7, label='有效切片数')
    daily_rej = rej.groupby('date').size() if not rej.empty else pd.Series(dtype=int)
    if not daily_rej.empty:
        axq2.bar(daily_rej.index, -daily_rej.values, width=1.5,
                 color='#dc2626', alpha=0.6, label='拒绝切片数')
    axq2.axhline(0, color='black', lw=0.8)
    axq2.set_ylabel('切片数'); axq2.legend(fontsize=8)
    axq2.set_title('每日有效 SVI 切片数', fontsize=10)
    axq2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axq2.tick_params(axis='x', rotation=30); axq2.grid(True, alpha=0.2, ls='--')

    plt.tight_layout()
    fig3.savefig(_out('ssvi_surface_quality.png'), bbox_inches='tight', dpi=150)
    plt.close(fig3)
    print(f'  → {_out("ssvi_surface_quality.png").name}')

    ok_total  = len(qdf[qdf['status']=='ok'])
    rej_total = len(qdf[qdf['status']=='rejected_rmse'])
    print(f'  拟合总览：有效={ok_total}  拒绝={rej_total}  '
          f'通过率={ok_total/max(ok_total+rej_total,1):.1%}')


# ── 对比摘要 ────────────────────────────────────────────────────
print('\n' + '='*80)
print(f' Backtest 4.0 对比摘要  |  {RUN_TS}')
print(f' SSVI={SSVI_ENABLED}  Mode={SSVI_MODE}  AlignThr={SSVI_ALIGN_THRESHOLD}  '
      f'MAX_POS={MAX_POSITIONS}  初始={INITIAL_CAPITAL/1e4:.0f}万')
print('='*80)
print(f"  {'σ':>4}  {'笔数':>6}  {'净利(元)':>12}  {'胜率':>6}  {'Sharpe':>7}  "
      f"{'最大回撤':>10}  {'峰值占用':>10}  {'年化(峰)':>8}  {'SSVI拒绝':>8}  {'Fallback':>8}")
print('-'*80)
for r in summary_rows:
    print(f"  {r['sigma']:>4.1f}σ  {r['n_trades']:>6}  {r['total_pnl']:>11,.0f}  "
          f"{r['win_rate']:>5.1%}  {r['sharpe']:>7.3f}  {r['max_dd']:>10,.0f}  "
          f"{r['max_cap']:>10,.0f}  {r['ann_ret_cap']:>7.1f}%  "
          f"{r['ssvi_skip']:>8}  {r['ssvi_fallback']:>8}")
print('='*80)
print(f'\n[完成]  输出目录：{OUT_DIR}')