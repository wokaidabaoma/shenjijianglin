#!/usr/bin/env python3
"""
Backtest 6.3 — SSVI 期限结构波动率套利（同步快照数据源版本）
================================================================
在 6.0 参数基础上，将数据源从 mo_greeks_minute 替换为
build_snapshot_dataset.py 生成的预计算同步期权链快照：
  · output/option_snapshots/{YYYYMMDD}.parquet  — 每 30 秒期权链
  · output/surface_params/{YYYYMMDD}.parquet    — 每 30 秒 SSVI 曲面参数

与 6.0 的核心区别：
  1. SSVI 曲面参数直接从 surface_params 读取，无需实时拟合
  2. 日线基线（daily_baseline）从 T-1 收盘 surface_params 提取
  3. params_cache 从 surface_params 5 分钟桶聚合
  4. 主循环改为 30 秒快照粒度（约 2× 原来的分钟数据）
  5. 所有期权报价已在同一时刻对齐（index_close 与 bid/ask 同步）
  6. 执行规则保持 6.0 风格：买用 ask1，卖用 bid1（穿越全价差）

信号、EWMA 参照、Regime、持仓管理、强平窗口等逻辑与 6.0 完全一致。
================================================================
"""

from __future__ import annotations

import warnings
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数配置区（与 6.0 完全一致）
# ══════════════════════════════════════════════════════════════

BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR.parent / 'output'            # 新数据源根目录
SNAP_DIR  = DATA_DIR / 'option_snapshots'         # 30s 期权链快照
SURF_DIR  = DATA_DIR / 'surface_params'           # 30s SSVI 曲面参数

# ── SSVI 过滤 ─────────────────────────────────────────────────
SVI_MIN_POINTS     = 6
SVI_MIN_POINTS_LOW = 4
SVI_MAX_RMSE_CACHE = 0.050
SVI_KF_LO          = 0.85
SVI_KF_HI          = 1.15
ATM_KF_LO          = 0.98
ATM_KF_HI          = 1.02
SURF_RMSE_MAX      = 0.025    # 拒绝 RMSE 过大的 surface_params snap

# ── 信号阈值 ──────────────────────────────────────────────────
Z_FWD_ENTRY        = 0.3
Z_GAMMA_ENTRY      = 0.3
RICHNESS_MIN       = 0.0
ENTRY_THRESHOLD    = 0.2
TREND_THRESHOLD    = 0.15

# ── 时序参数 ──────────────────────────────────────────────────
PARAM_UPDATE_MIN   = 5
LAG_HALFLIFE_MIN   = 30
OPEN_COOLDOWN_MIN  = 30
JUMP_COOLDOWN_MIN  = 60
EWMA_HALFLIFE_DAYS = 15
EWMA_MIN_DAYS      = 5
JUMP_THRESHOLD     = 0.025
AMBIG_WAIT_MIN     = 120

# ── 换月逻辑 ──────────────────────────────────────────────────
ROLLOVER_START_DAYS = 15
ROLLOVER_END_DAYS   = 7
FWD_VAR_WINDOW_DAYS = 28

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0      = 1000
NO_OPEN_DAYS       = 7
FORCE_CLOSE_DAYS   = 3
FORCE_CLOSE_HOUR   = 14
FORCE_CLOSE_MIN    = 1

# ── 仓位 & 成本 ───────────────────────────────────────────────
MAX_POSITIONS      = 100
COMMISSION_PER_LEG = 15
CONTRACT_MULT      = 100
INITIAL_CAPITAL    = 2_000_000
MARGIN_RATIO       = 0.5
COOLDOWN_MIN       = 0
MAX_LOTS_PER_TRADE = 1
MONTHLY_LOSS_LIMIT = 0.20

# ── Regime 分档（Vol of Vol）──────────────────────────────────
REGIME_ENABLED      = True
REGIME_WINDOW       = 240
VOV_WINDOW          = 1200
REGIME_VOV_LOW_PCT  = 33.3
REGIME_VOV_HIGH_PCT = 66.6

# ── 输出目录 ──────────────────────────────────────────────────
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

_TRADING_MIN_PER_DAY = 240  # 用于持仓时间参考显示


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SSVI 预测函数（只保留 predict，不再实时拟合）
# ══════════════════════════════════════════════════════════════

def _ssvi_w(k: np.ndarray, theta: float,
            rho: float, eta: float, gamma: float) -> np.ndarray:
    phi = eta / (theta ** gamma)
    return (theta / 2.0) * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + (1.0 - rho ** 2))
    )


def ssvi_predict_iv(rho: float, eta: float, gamma: float,
                    theta: float, k: float, T: float) -> float:
    if T <= 0 or theta <= 0:
        return float('nan')
    w = _ssvi_w(np.array([k]), theta, rho, eta, gamma)[0]
    w = max(w, 1e-8)
    return float(np.sqrt(w / T))


# ══════════════════════════════════════════════════════════════
#  1. 加载快照数据
# ══════════════════════════════════════════════════════════════
print('[1/9] 加载 option_snapshots + surface_params...')

SNAP_COLS = [
    'snap_time', 'delivery_date', 'contract_month', 'call_put', 'strike_price',
    'exp_slot', 'bid1', 'ask1', 'mid_price', 'bid1_volume',
    'iv', 'index_close', 'F', 'T_year', 'moneyness', 'snap_quality',
]
SURF_COLS = [
    'snap_time', 'exp_slot', 'theta', 'rho', 'eta', 'gamma',
    'atm_iv', 'fit_ok', 'rmse_iv',
]

snap_files = sorted(SNAP_DIR.glob('*.parquet'))
surf_files = sorted(SURF_DIR.glob('*.parquet'))
if not snap_files:
    raise FileNotFoundError(f'No parquet files in {SNAP_DIR}')
if not surf_files:
    raise FileNotFoundError(f'No parquet files in {SURF_DIR}')

df = pd.concat(
    [pd.read_parquet(f, columns=SNAP_COLS) for f in snap_files],
    ignore_index=True,
)
df['snap_time']     = pd.to_datetime(df['snap_time'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['bid1', 'ask1', 'mid_price', 'bid1_volume',
            'iv', 'index_close', 'F', 'T_year', 'moneyness']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('snap_time').reset_index(drop=True)

# 派生列（与 6.0 中 mo_greeks_minute 对应）
# moneyness = K/F，与原 kf 含义相同
df['kf']           = df['moneyness']
df['log_moneyness'] = np.where(
    df['moneyness'].between(0.5, 2.0),
    np.log(df['moneyness'].clip(0.5, 2.0)),
    np.nan,
)
df['kf_in_wide']  = df['kf'].between(SVI_KF_LO, SVI_KF_HI)
df['trade_date']  = df['snap_time'].dt.normalize()

# surf_df
surf_df = pd.concat(
    [pd.read_parquet(f, columns=SURF_COLS) for f in surf_files],
    ignore_index=True,
)
surf_df['snap_time']  = pd.to_datetime(surf_df['snap_time'])
surf_df['trade_date'] = surf_df['snap_time'].dt.normalize()
for col in ['theta', 'rho', 'eta', 'gamma', 'atm_iv', 'rmse_iv']:
    surf_df[col] = pd.to_numeric(surf_df[col], errors='coerce')
# 只保留有效拟合且 RMSE 可接受的行
surf_df = surf_df[
    surf_df['fit_ok'] & (surf_df['rmse_iv'] <= SURF_RMSE_MAX)
].copy()

HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()
all_trade_dates = sorted(df['trade_date'].unique())

print(f'  option_snapshots：{len(df):,} 行  |  '
      f'{df["snap_time"].min():%Y-%m-%d} ~ {df["snap_time"].max():%Y-%m-%d}')
print(f'  surface_params（有效）：{len(surf_df):,} 行')


# ══════════════════════════════════════════════════════════════
#  2. Regime 预计算（Vol of Vol）
# ══════════════════════════════════════════════════════════════
print('[2/9] 预计算市场 Regime（Vol of Vol）...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    # 取 slot=1 每个 snap 的 index_close，去重到分钟级别做 realized vol
    idx_ts = (df[df['exp_slot'] == 1]
              .groupby('snap_time')['index_close'].first()
              .sort_index())
    idx_ts = idx_ts[idx_ts > 0].dropna()
    # 对齐到分钟均值，以保持 REGIME_WINDOW=240 与原始含义（240 分钟）一致
    idx_min = idx_ts.resample('1min').last().dropna()
    log_ret  = np.log(idx_min / idx_min.shift(1))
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
    # 优先精确时刻，回退到分钟，再回退到日期
    v = regime_lk.get(t)
    if v is not None:
        return v
    t_min = t.floor('1min')
    v = regime_lk.get(t_min)
    if v is not None:
        return v
    return regime_lk.get(t.normalize(), 'MID')


# ══════════════════════════════════════════════════════════════
#  3. 跳空检测
# ══════════════════════════════════════════════════════════════
print('[3/9] 计算日间跳空...')

jump_map: dict[pd.Timestamp, float] = {}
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
#  4. 日线 SSVI 基线（从 T-1 收盘 surface_params 提取，替代实时拟合）
# ══════════════════════════════════════════════════════════════
print('[4/9] 从 T-1 收盘 surface_params 构建日线基线...')

daily_baseline: dict[pd.Timestamp, dict] = {}

for i, today in enumerate(all_trade_dates):
    if i == 0:
        continue
    prev_day = all_trade_dates[i - 1]
    prev_surf = surf_df[surf_df['trade_date'] == prev_day]
    if prev_surf.empty:
        continue

    # T-1 最后 30 分钟的曲面参数（与原 6.0 保持相同的收盘数据窗口）
    last_snap = prev_surf['snap_time'].max()
    cutoff    = last_snap - pd.Timedelta(minutes=30)
    eod_surf  = prev_surf[prev_surf['snap_time'] >= cutoff]

    s1 = eod_surf[eod_surf['exp_slot'] == 1]
    s2 = eod_surf[eod_surf['exp_slot'] == 2]
    if len(s1) < 2 or len(s2) < 2:
        continue

    # rho/eta/gamma 由联合拟合得到，两个 slot 应相同，取中位数消噪
    rho   = float(s1['rho'].median())
    eta   = float(s1['eta'].median())
    gamma = float(s1['gamma'].median())

    theta_m0  = float(s1['theta'].median())
    theta_m1  = float(s2['theta'].median())
    atm_iv_m0 = float(s1['atm_iv'].median())
    atm_iv_m1 = float(s2['atm_iv'].median())

    if theta_m0 <= 0 or theta_m1 <= 0 or atm_iv_m0 <= 0 or atm_iv_m1 <= 0:
        continue

    # T_year = theta / atm_iv^2（由 theta = sigma_ATM^2 * T 反推）
    T0 = theta_m0 / (atm_iv_m0 ** 2)
    T1 = theta_m1 / (atm_iv_m1 ** 2)
    if T0 <= 0 or T1 <= 0 or T1 <= T0:
        continue

    fwd_var = (theta_m1 - theta_m0) / (T1 - T0)

    daily_baseline[today] = {
        'rho': rho, 'eta': eta, 'gamma': gamma,
        'theta_m0': theta_m0, 'theta_m1': theta_m1,
        'atm_iv_m0': atm_iv_m0, 'atm_iv_m1': atm_iv_m1,
        'T0': T0, 'T1': T1,
        'fwd_var': fwd_var,
    }

print(f'  日线基线：{len(daily_baseline)}/{len(all_trade_dates)-1} 天有效')


# ══════════════════════════════════════════════════════════════
#  5. 扩展窗口 EWMA 参照（按 Regime 分层）
# ══════════════════════════════════════════════════════════════
print('[5/9] 计算扩展窗口 EWMA 参照（Regime 分层）...')

daily_ref: dict[pd.Timestamp, dict] = {}
all_dates_bl = sorted(daily_baseline.keys())
bl_df = pd.DataFrame([
    {'date': d, **daily_baseline[d]}
    for d in all_dates_bl
]).set_index('date')


def _ewma_stats(series: pd.Series,
                halflife: int = EWMA_HALFLIFE_DAYS) -> tuple[float, float]:
    if len(series) < 2:
        return float(series.mean()), float(series.std())
    ewm_mean = float(series.ewm(halflife=halflife, adjust=True).mean().iloc[-1])
    ewm_var  = float(series.ewm(halflife=halflife, adjust=True).var().iloc[-1])
    return ewm_mean, float(np.sqrt(max(ewm_var, 1e-12)))


realized_rv: dict[pd.Timestamp, float] = {}
if HAS_INDEX_CLOSE and vov_series is not None:
    for td in all_trade_dates:
        vs = vov_series[vov_series.index.normalize() == td]
        realized_rv[td] = float(vs.mean()) if len(vs) > 0 else 0.0

for i, today in enumerate(all_trade_dates):
    hist = bl_df[bl_df.index < today].copy()
    if len(hist) < EWMA_MIN_DAYS:
        continue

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
                hist.index.map(
                    lambda d: rv_lo <= realized_rv.get(d, cur_rv) < rv_hi)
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
#  6. 5 分钟 params_cache（从 surface_params 聚合，替代原 ATM 重算）
#
#  原 6.0 的 params_cache 逻辑：
#    - 用 ATM IV 重算 theta，再配合 daily_baseline 的 rho/eta/gamma
#  新逻辑：
#    - surface_params 已在每个 30s snap 直接给出 rho/eta/gamma/theta
#    - 按 5 分钟桶取最新一个有效 snap 的参数
# ══════════════════════════════════════════════════════════════
print('[6/9] 构建 5 分钟 params_cache（从 surface_params 读取）...')

surf_5min = surf_df.copy()
surf_5min['bucket']     = surf_5min['snap_time'].dt.floor('5min')
surf_5min['trade_date'] = surf_5min['snap_time'].dt.normalize()

params_cache: dict[pd.Timestamp, dict] = {}
cache_ok = 0

for (bucket,), grp in surf_5min.groupby(['bucket']):
    s1 = grp[grp['exp_slot'] == 1].sort_values('snap_time')
    s2 = grp[grp['exp_slot'] == 2].sort_values('snap_time')
    if s1.empty or s2.empty:
        continue
    # 取桶内最新有效 snap
    r1 = s1.iloc[-1]
    r2 = s2.iloc[-1]

    rho   = float(r1['rho'])
    eta   = float(r1['eta'])
    gamma = float(r1['gamma'])
    theta_m0  = float(r1['theta'])
    theta_m1  = float(r2['theta'])
    atm_iv_m0 = float(r1['atm_iv'])
    atm_iv_m1 = float(r2['atm_iv'])

    if (theta_m0 <= 0 or theta_m1 <= 0 or theta_m1 <= theta_m0
            or atm_iv_m0 <= 0 or atm_iv_m1 <= 0):
        continue

    T0 = theta_m0 / (atm_iv_m0 ** 2)
    T1 = theta_m1 / (atm_iv_m1 ** 2)
    if T0 <= 0 or T1 <= 0 or T1 <= T0:
        continue

    fwd_var = (theta_m1 - theta_m0) / (T1 - T0)
    params_cache[pd.Timestamp(bucket)] = {
        'rho': rho, 'eta': eta, 'gamma': gamma,
        'theta_m0': theta_m0, 'theta_m1': theta_m1,
        'atm_iv_m0': atm_iv_m0, 'atm_iv_m1': atm_iv_m1,
        'T0': T0, 'T1': T1, 'fwd_var': fwd_var,
    }
    cache_ok += 1

total_buckets = surf_5min.groupby('bucket').ngroups
print(f'  params_cache：{cache_ok} 个有效5分钟桶 / {total_buckets} 总桶')


# ══════════════════════════════════════════════════════════════
#  7. 快照索引 & 前日成交量 & 强平窗口 & 趋势过滤
# ══════════════════════════════════════════════════════════════
print('[7/9] 建立快照索引 & 强平窗口...')

gb          = df.groupby('snap_time', sort=True)
all_snaps   = sorted(df['snap_time'].unique())

# 前日成交量（使用 bid1_volume 每日累计，与 6.0 口径一致）
m0_df     = df[df['exp_slot'] == 1].copy()
daily_vol = m0_df.groupby(
    ['trade_date', 'call_put', 'strike_price', 'delivery_date']
)['bid1_volume'].sum()

prev_vol_lk: dict[tuple, float] = {}
for (cp, K, del_d), grp in m0_df.groupby(
        ['call_put', 'strike_price', 'delivery_date']):
    dates_sorted = sorted(grp['trade_date'].unique())
    for j in range(1, len(dates_sorted)):
        vol = float(daily_vol.get((dates_sorted[j - 1], cp, K, del_d), 0.0))
        prev_vol_lk[(dates_sorted[j], cp, int(K), del_d)] = vol

# 交割日距离缓存
all_delivery_dates = sorted(df['delivery_date'].unique())
_days_cache: dict[tuple, int] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    dd_idx  = bisect_right(all_trade_dates, dd_norm)
    for td in all_trade_dates:
        _days_cache[(td, dd_norm)] = dd_idx - bisect_right(all_trade_dates, td)

# 强平窗口开始时刻
fc_window_start: dict[pd.Timestamp, pd.Timestamp] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    for td in all_trade_dates:
        if _days_cache.get((td, dd_norm), 9999) == FORCE_CLOSE_DAYS:
            fc_window_start[dd_norm] = pd.Timestamp(
                td.year, td.month, td.day, FORCE_CLOSE_HOUR, FORCE_CLOSE_MIN, 0
            )
            break

# 趋势过滤（5 日涨跌幅 > 15%）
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
            trend_filter[td] = bool(abs((c_now - c_5ago) / c_5ago) > TREND_THRESHOLD)
        else:
            trend_filter[td] = False

print(f'  强平窗口：{len(fc_window_start)} 个合约  '
      f'趋势过滤触发天数：{sum(trend_filter.values())}')


# ══════════════════════════════════════════════════════════════
#  执行价格函数（6.0 风格：买用 ask1，卖用 bid1）
# ══════════════════════════════════════════════════════════════

def _get_row(ms: pd.DataFrame, cp, K, del_d):
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K)
              & (ms['delivery_date'] == del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms: pd.DataFrame, cp, K, del_d) -> Optional[float]:
    """主动买入，用卖一价（ask1）。"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None
    v = r['ask1']
    return float(v) if pd.notna(v) and v > 0 else None


def _exec_sell(ms: pd.DataFrame, cp, K, del_d) -> Optional[float]:
    """主动卖出，用买一价（bid1）。"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None
    v = r['bid1']
    return float(v) if pd.notna(v) and v > 0 else None


def _capital_open(direction: str, px_m0: float, px_m1: float) -> float:
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if direction == 'sell_near':
        return pm0 * MARGIN_RATIO + pm1   # 卖 M0（保证金）+ 买 M1（全额）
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
    t5  = t.floor('5min') - pd.Timedelta(minutes=PARAM_UPDATE_MIN)
    p   = params_cache.get(t5)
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
    """从当前快照计算实时 ATM fwd var（用于与 EWMA 参照比较）。"""
    def _atm_iv_T(slot: int) -> Optional[tuple]:
        s = ms[
            (ms['exp_slot'] == slot)
            & ms['kf'].between(ATM_KF_LO, ATM_KF_HI)
            & ms['iv'].notna() & (ms['iv'] > 0)
            & ms['snap_quality'].eq('ok')
        ]
        if s.empty:
            return None
        return float(s['iv'].median()), float(s['T_year'].median())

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


def _layer2_strike(ms: pd.DataFrame, cp: str, slot: int,
                   z_gamma: float, z_rho: float, z_eta: float,
                   direction: str) -> Optional[tuple]:
    cands = ms[
        (ms['exp_slot'] == slot)
        & (ms['call_put'] == cp)
        & ms['iv'].notna() & (ms['iv'] > 0)
        & ms['kf'].notna()
        & ms['snap_quality'].eq('ok')
    ].copy()
    if cands.empty:
        return None

    if abs(z_gamma) > Z_GAMMA_ENTRY:
        target_k = (0.04 if z_gamma > 0 else -0.04) if cp == 'C' else \
                   (-0.04 if z_gamma > 0 else 0.04)
        if abs(z_eta) > 1.0:
            target_k *= (1.5 if z_eta > 0 else 0.7)
    else:
        target_k = 0.0

    if abs(z_rho) > 1.0:
        if z_rho < -1.0 and cp == 'C':
            target_k -= 0.02
        elif z_rho > 1.0 and cp == 'P':
            target_k += 0.02

    cands['log_k']      = np.log(cands['kf'].clip(0.5, 2.0))
    cands['target_dist'] = (cands['log_k'] - target_k).abs()
    best  = cands.sort_values('target_dist').iloc[0]
    return int(best['strike_price']), best['delivery_date']


def _layer3_rmse_class(params_ref: dict,
                       ms: pd.DataFrame) -> tuple[str, float]:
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
            & ms['snap_quality'].eq('ok')
        ].copy()
        for _, row in s.iterrows():
            k    = float(row['log_moneyness'])
            iv_m = float(row['iv'])
            iv_f = ssvi_predict_iv(rho, eta, gamma, theta, k, T)
            if not np.isnan(iv_f) and iv_f > 0:
                res_list.append(iv_m - iv_f)

    if not residuals_m0 and not residuals_m1:
        return 'unavailable', 0.5

    all_res = np.array(residuals_m0 + residuals_m1)
    n_large = int(np.sum(np.abs(all_res) > 0.015))
    rmse    = float(np.sqrt(np.mean(all_res ** 2)))
    mean_m0 = float(np.mean(residuals_m0)) if residuals_m0 else 0.0
    mean_m1 = float(np.mean(residuals_m1)) if residuals_m1 else 0.0
    cross_consistent = bool(np.sign(mean_m0) == np.sign(mean_m1))

    if n_large >= 3 and rmse > 0.012 and cross_consistent:
        return 'structural_opportunity', 1.5
    elif n_large == 0 and rmse < 0.008:
        return 'noise', 0.0
    elif n_large >= 2 and rmse > 0.01:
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
#  - 只做 sell_near（卖 M0、买 M1）
#  - 每 30 秒快照扫描（vs 6.0 的每分钟），逻辑完全相同
#  - 执行：买用 ask1，卖用 bid1（与 6.0 一致）
#  - 出场：仅强平窗口（delivery 前 3 天）+ 期末清仓
# ══════════════════════════════════════════════════════════════
print('[8/9] 执行回测主循环（仅 sell_near，每 30 秒扫描）...')

positions:     dict[int, dict] = {}
force_pending: set[int]        = set()
no_open_dates: set             = set()
closed_trades: list            = []
daily_pnl:     dict            = {}
daily_capital: dict            = {}
available_cash  = float(INITIAL_CAPITAL)
capital_used    = 0.0
pos_counter     = 0
monthly_loss:   dict           = {}

richness_skip_count = 0
layer1_skip_count   = 0
layer3_skip_count   = 0
jump_cooldown_end: dict[pd.Timestamp, pd.Timestamp] = {}


def _is_in_cooldown(t: pd.Timestamp) -> bool:
    end = jump_cooldown_end.get(t.normalize())
    return end is not None and t < end


for i, t in enumerate(all_snaps):
    if i % 20_000 == 0:
        print(f'  [{i:>7,}/{len(all_snaps):,}] pos={len(positions)}  '
              f'closed={len(closed_trades)}  cash={available_cash:,.0f}')

    ms         = gb.get_group(t)
    t_date     = t.normalize()
    cur_regime = _get_regime(t)
    min_pnl    = 0.0

    # ── 0.5: 跳空检测 & 开盘冷却期 ──────────────────────────
    gap = jump_map.get(t_date, 0.0)
    if t_date not in jump_cooldown_end:
        open_t = pd.Timestamp(t_date.year, t_date.month, t_date.day, 9, 25, 0)
        cd_min = JUMP_COOLDOWN_MIN if abs(gap) >= JUMP_THRESHOLD else OPEN_COOLDOWN_MIN
        jump_cooldown_end[t_date] = open_t + pd.Timedelta(minutes=cd_min)

    # ── A: 标记强平 ───────────────────────────────────────────
    for pid, pos in positions.items():
        dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month,
                                pos['del_m0'].day)
        fc_start = fc_window_start.get(dd_norm)
        if fc_start is not None and t >= fc_start:
            force_pending.add(pid)
            no_open_dates.add(dd_norm)

    # ── B: 强平执行（delivery 窗口）──────────────────────────
    done_ids = []
    for pid in list(force_pending):
        if pid not in positions:
            force_pending.discard(pid); continue
        pos = positions[pid]
        px0 = _exec_buy(ms, pos['cp'], pos['K'], pos['del_m0'])   # 买回 M0
        px1 = _exec_sell(ms, pos['cp'], pos['K'], pos['del_m1'])  # 卖出 M1
        if px0 is not None and px1 is not None:
            done_ids.append((pid, px0, px1, 'force_close'))

    for pid, px0, px1, rr in done_ids:
        pos2 = positions.pop(pid); force_pending.discard(pid)
        imm, cool   = _capital_close_delta(pos2, px0, px1)
        capital_used   -= pos2['capital_used']
        available_cash += imm + cool
        rec, net = _make_record(pos2, t, px0, px1, rr, cur_regime,
                                float('nan'), float('nan'))
        closed_trades.append(rec); min_pnl += net

    # ── C: 获取参照参数 ───────────────────────────────────────
    params_ref = _get_params_ref(t)
    fwd_info   = _compute_atm_fwd_var(ms)
    ref_today  = daily_ref.get(t_date, {})

    if params_ref is not None and fwd_info is not None and ref_today:
        z_fn = _compute_z(fwd_info['fwd_var'],
                          ref_today.get('ewma_fwd_mean', 0),
                          ref_today.get('ewma_fwd_std', 1))
        z_gn = _compute_z(params_ref['gamma'],
                          ref_today.get('ewma_gamma_mean', 0),
                          ref_today.get('ewma_gamma_std', 1))
    else:
        z_fn = z_gn = float('nan')

    # ── E: 新开仓（s6.0 逻辑）────────────────────────────────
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

        if abs(z_fwd) < Z_FWD_ENTRY and abs(z_gamma) < Z_GAMMA_ENTRY:
            layer1_skip_count += 1
        else:
            signal_score = (0.50 * abs(z_fwd) + 0.30 * abs(z_gamma)) * lag_pen
            entry_thr    = ENTRY_THRESHOLD * (1.5 if abs(gap) >= JUMP_THRESHOLD else 1.0)

            if signal_score >= entry_thr:
                rmse_class, pos_mult = _layer3_rmse_class(params_ref, ms)
                if pos_mult == 0.0:
                    layer3_skip_count += 1
                else:
                    for cp in ['C', 'P']:
                        if len(positions) >= MAX_POSITIONS or available_cash <= 0:
                            break

                        target = _layer2_strike(ms, cp, 1,
                                                z_gamma, z_rho, z_eta, 'sell_near')
                        if target is None:
                            continue
                        K, del_m0 = target

                        del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month,
                                                   del_m0.day)
                        if del_m0_norm in no_open_dates:
                            continue
                        if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS:
                            continue

                        m1_rows = ms[(ms['exp_slot'] == 2) & (ms['call_put'] == cp)
                                     & (ms['strike_price'] == K)]
                        if m1_rows.empty:
                            continue
                        del_m1 = m1_rows['delivery_date'].iloc[0]

                        pvol = prev_vol_lk.get((t_date, cp, K, del_m0), 0.0)
                        if pvol < MIN_VOLUME_M0:
                            continue

                        # 6.0 执行：卖 M0 用 bid1，买 M1 用 ask1
                        px_m0 = _exec_sell(ms, cp, K, del_m0)
                        px_m1 = _exec_buy(ms, cp, K, del_m1)
                        if px_m0 is None or px_m1 is None:
                            continue

                        # Richness 检查（开仓过滤）
                        row_m0   = _get_row(ms, cp, K, del_m0)
                        richness = float('nan')
                        if row_m0 is not None:
                            F_val = row_m0['F']
                            if pd.notna(F_val) and F_val > 0:
                                k_log    = float(np.log(K / F_val))
                                iv_m0_v  = float(row_m0['iv']) if pd.notna(
                                    row_m0['iv']) else np.nan
                                if pd.notna(iv_m0_v) and iv_m0_v > 0:
                                    iv_fair  = ssvi_predict_iv(
                                        rho, eta, gamma,
                                        params_ref['theta_m0'], k_log,
                                        params_ref['T0'])
                                    richness = (iv_m0_v - iv_fair
                                                if not np.isnan(iv_fair) else float('nan'))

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
                            'direction':      'sell_near',
                            'open_time':      t,
                            'del_m0':         del_m0,
                            'del_m1':         del_m1,
                            'cp':             cp,
                            'K':              K,
                            'open_px_m0':     px_m0,
                            'open_px_m1':     px_m1,
                            'z_fwd_open':     z_fwd,
                            'z_gamma_open':   z_gamma,
                            'richness_open':  richness,
                            'signal_score':   signal_score,
                            'rmse_class':     rmse_class,
                            'pos_mult':       pos_mult,
                            'capital_used':   cap_needed,
                            'regime_at_open': cur_regime,
                            'lots':           1,
                        }

    daily_pnl[t_date]     = daily_pnl.get(t_date, 0.0) + min_pnl
    daily_capital[t_date] = capital_used

    if min_pnl < 0:
        monthly_loss[monthly_key] = monthly_loss.get(monthly_key, 0.0) + min_pnl

# 期末清仓
t_last  = all_snaps[-1]
ms_last = gb.get_group(t_last)
if positions:
    print(f'  ⚠ 期末 {len(positions)} 笔未平仓，强制清仓')
for pid, pos in list(positions.items()):
    px0 = _exec_buy(ms_last, pos['cp'], pos['K'], pos['del_m0'])  or pos['open_px_m0']
    px1 = _exec_sell(ms_last, pos['cp'], pos['K'], pos['del_m1']) or pos['open_px_m1']
    imm, cool = _capital_close_delta(pos, px0, px1)
    capital_used   -= pos['capital_used']
    available_cash += imm + cool
    rec, net = _make_record(pos, t_last, px0, px1, 'end_of_data', 'MID',
                             float('nan'), float('nan'))
    closed_trades.append(rec)
    daily_pnl[t_last.normalize()] = daily_pnl.get(t_last.normalize(), 0.0) + net

print(f'\n  过滤统计：Layer1跳过={layer1_skip_count}  '
      f'Layer3跳过={layer3_skip_count}  Richness不足={richness_skip_count}')


# ══════════════════════════════════════════════════════════════
#  9. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[9/9] 统计与输出...')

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

    total_pnl = trades_df['pnl_net'].sum()
    win_mask  = trades_df['pnl_net'] > 0
    win_rate  = win_mask.mean()
    avg_win   = trades_df.loc[win_mask, 'pnl_net'].mean() if win_mask.any() else 0.0
    avg_loss  = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0.0
    pf        = (trades_df.loc[win_mask, 'pnl_net'].sum()
                 / abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
                 if (~win_mask).any() and trades_df.loc[~win_mask, 'pnl_net'].sum() != 0
                 else float('inf'))
    max_cap   = cap_ts.max()
    ann_days  = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret   = (total_pnl / INITIAL_CAPITAL) * (365 / max(ann_days, 1)) * 100

    rmse_dist = (trades_df['rmse_class'].value_counts().to_dict()
                 if 'rmse_class' in trades_df.columns else {})

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 6.3  |  SSVI 期限结构套利（快照数据源）  |  run={RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  Margin={MARGIN_RATIO}  冷却={COOLDOWN_MIN}min')
    print(f'  执行：买用 ask1 / 卖用 bid1（穿越全价差）')
    print(f'  信号：Z_FWD_ENTRY={Z_FWD_ENTRY}  Z_GAMMA_ENTRY={Z_GAMMA_ENTRY}  '
          f'RICHNESS_MIN={RICHNESS_MIN}')
    print(f'  日线基线有效：{len(daily_baseline)}天  '
          f'params_cache有效：{cache_ok}个5min桶')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} '
          f'P{(trades_df["call_put"]=="P").sum()})')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  '
          f'盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}（{max_cap/INITIAL_CAPITAL*100:.1f}%）  '
          f'年化(初)：{ann_ret:.2f}%')
    print(f'  RMSE分类分布：{rmse_dist}')

    print(f'\n  平仓原因分布：')
    for reason, g in trades_df.groupby('close_reason'):
        print(f'    {reason}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
              f'胜率={(g["pnl_net"]>0).mean():.0%}  '
              f'均持{g["hold_minutes"].mean()/60:.1f}h')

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
    cap_df['available_cash']  = INITIAL_CAPITAL - cap_df['capital_used']
    cap_df['utilization_pct'] = cap_df['capital_used'] / INITIAL_CAPITAL * 100
    cap_df.to_csv(_out('capital.csv'), index=False, encoding='utf-8-sig')

    pd.DataFrame([{
        'backtest_version': '6.3',
        'strategy': 'SSVI_TermStructure_SnapshotDataSource',
        'execution': 'bid1(sell) / ask1(buy)',
        'data_source': 'output/option_snapshots + output/surface_params',
        'snap_interval_sec': 30,
        'Z_FWD_ENTRY': Z_FWD_ENTRY, 'Z_GAMMA_ENTRY': Z_GAMMA_ENTRY,
        'RICHNESS_MIN': RICHNESS_MIN, 'ENTRY_THRESHOLD': ENTRY_THRESHOLD,
        'EWMA_HALFLIFE_DAYS': EWMA_HALFLIFE_DAYS,
        'JUMP_THRESHOLD': JUMP_THRESHOLD,
        'NO_OPEN_DAYS': NO_OPEN_DAYS, 'FORCE_CLOSE_DAYS': FORCE_CLOSE_DAYS,
        'MAX_POSITIONS': MAX_POSITIONS, 'INITIAL_CAPITAL': INITIAL_CAPITAL,
        'MARGIN_RATIO': MARGIN_RATIO, 'SURF_RMSE_MAX': SURF_RMSE_MAX,
        'data_start': str(all_trade_dates[0].date()),
        'data_end':   str(all_trade_dates[-1].date()),
        'run_ts': RUN_TS,
    }]).T.to_csv(_out('params.csv'), header=False, encoding='utf-8-sig')

    # ── 图表 ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl >= 0), alpha=0.3, color=C_GREEN)
    ax1.fill_between(cum_pnl.index, cum_pnl, 0,
                     where=(cum_pnl < 0), alpha=0.3, color=C_RED)
    ax1.plot(cum_pnl.index, cum_pnl, color=C_DARK, lw=1.4, label='累计净利')
    ax1.fill_between(drawdown.index, drawdown, 0, alpha=0.25, color=C_RED, label='回撤')
    ax1.axhline(0, color=C_GRAY, lw=0.8, ls='--')
    ax1.set_title(f'Backtest 6.3 — 累计净利  (Sharpe={sharpe:.2f}  MaxDD={max_dd:,.0f})',
                  fontsize=12)
    ax1.set_ylabel('元')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='x', rotation=30)

    ax2 = fig.add_subplot(gs[1, 0])
    mo_pnl = trades_df.groupby('month')['pnl_net'].sum()
    colors = [C_GREEN if v >= 0 else C_RED for v in mo_pnl.values]
    ax2.bar(range(len(mo_pnl)), mo_pnl.values, color=colors, alpha=0.8)
    ax2.set_xticks(range(len(mo_pnl)))
    ax2.set_xticklabels([str(m) for m in mo_pnl.index], rotation=45, fontsize=7)
    ax2.axhline(0, color=C_GRAY, lw=0.8)
    ax2.set_title('月度净利')

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(trades_df['pnl_net'], bins=40,
             color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax3.axvline(0, color=C_RED, lw=1.2, ls='--')
    ax3.axvline(trades_df['pnl_net'].mean(), color=C_GREEN, lw=1.2, ls='--',
                label=f'均值={trades_df["pnl_net"].mean():.0f}')
    ax3.set_title('单笔 PnL 分布')
    ax3.legend(fontsize=8)

    if 'z_fwd_at_open' in trades_df.columns:
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.scatter(
            trades_df['z_fwd_at_open'], trades_df['z_gamma_at_open'],
            c=[C_GREEN if v > 0 else C_RED for v in trades_df['pnl_net']],
            alpha=0.6, s=20,
        )
        ax4.axhline(0, color=C_GRAY, lw=0.8); ax4.axvline(0, color=C_GRAY, lw=0.8)
        ax4.set_xlabel('z_fwd@open'); ax4.set_ylabel('z_gamma@open')
        ax4.set_title('Layer1 信号散点（绿=盈 红=亏）')

    ax5 = fig.add_subplot(gs[2, 1])
    hold_days = trades_df['hold_minutes'] / _TRADING_MIN_PER_DAY
    ax5.hist(hold_days, bins=30, color=C_DARK, alpha=0.7, edgecolor='white', lw=0.3)
    ax5.set_xlabel('持仓天数（交易日）')
    ax5.set_title('持仓时间分布')

    if 'regime_at_open' in trades_df.columns:
        ax6 = fig.add_subplot(gs[3, 0])
        regime_pnl = trades_df.groupby('regime_at_open')['pnl_net'].sum()
        ax6.bar(regime_pnl.index, regime_pnl.values,
                color=[C_GREEN if v >= 0 else C_RED for v in regime_pnl.values], alpha=0.8)
        ax6.set_title('Regime 净利分布')

    ax7 = fig.add_subplot(gs[3, 1])
    if 'close_reason' in trades_df.columns:
        cr = trades_df.groupby('close_reason')['pnl_net'].sum()
        ax7.bar(cr.index, cr.values,
                color=[C_GREEN if v >= 0 else C_RED for v in cr.values], alpha=0.8)
        ax7.set_title('平仓原因净利')
        ax7.tick_params(axis='x', rotation=30)

    fig.suptitle(
        f'Backtest 6.3 — SSVI 快照数据源  |  {RUN_TS}\n'
        f'净利={total_pnl:,.0f}元  胜率={win_rate:.1%}  '
        f'笔数={len(trades_df)}  年化={ann_ret:.1f}%',
        fontsize=12, y=1.01,
    )
    fig.savefig(_out('report.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {_out("report.png").name}')

print(f'\n[完成] 所有输出在 {OUT_DIR}')
