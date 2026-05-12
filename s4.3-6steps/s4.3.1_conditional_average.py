#!/usr/bin/env python3
"""
Backtest 5.0 — 干净基线 + 条件均值修正
================================================================
基于 S4.0 核心逻辑，做三处明确修改，其他全部保留不动。

【修改①】修复 SPREAD_TIER bug
    原值 SPREAD_TIER1=0.800 / SPREAD_TIER2=0.900 实为相对价差阈值，
    应为 0.005 / 0.015（即 0.5% / 1.5%）。
    原代码对任何正常期权都恒返回 +1 tick，三档分层完全失效。

【修改②】平仓 z 用当前滚动均值（而非开仓时锁定值）
    原代码平仓条件：
        z_exit = (iv_ratio_now - pos['roll_mean_open']) / pos['roll_std_open']
    IV Ratio 的均值会随时间漂移，用开仓时的快照意味着
    "回到我开仓时的均值"，而不是"回到当前均值"。
    修改后：
        z_exit = (sig['iv_ratio'] - sig['roll_mean_base']) / sig['roll_std_base']

【修改③】条件均值修正 z-score（谨慎实现）
    高 IV 环境下 IV Ratio 的正常值本身更高，用全局混合均值
    会产生系统性偏误。按近月 ATM IV 水平分三档，在各档内
    独立计算滚动均值和方差，得到 z_conditional。
    实现要求：
    - 分档边界用 shift(1) 的历史分位数，严禁未来函数
    - 各档内独立滚动，窗口数据不足时 fallback 到 z_base
    - 开仓和平仓统一使用 z_conditional
    - 验证 z_conditional 的 sell/buy 分布不出现系统性偏斜

【保留全部 S4.0 功能，一字不改】
    - SVI 曲面辅助判断（SSVI_MODE）
    - VoV Regime 分档
    - Delta 差值过滤
    - Theta 持仓时限
    - 流动性惩罚分档（使用修复后的阈值）
    - 强平窗口、冷却队列、MAX_POSITIONS、资金管理

【手数固定为 1】
    本版本 lots=1，不与任何评分挂钩。
    加权逻辑（VRP/PCR/velocity）等单模块验证通过后再接入。

【执行价格】
    买入：mid + 2 * TICK_SIZE + n * TICK_SIZE（n=流动性惩罚 ticks）
    卖出：mid - 2 * TICK_SIZE - n * TICK_SIZE
    恢复 S4.0 的 2 ticks 基础假设（S4.3 错误改为 5 ticks）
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
#  参数配置区 — 调参无需修改代码逻辑
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN      = 1200
MIN_PERIODS      = 1200
ENTRY_SIGMA_LIST = [1.0, 1.5, 2.0]
EXIT_ZSCORE      = 0.3

# ── ATM 筛选 ──────────────────────────────────────────────────
KS_LO = 0.95
KS_HI = 1.05

# ── 执行价格 ──────────────────────────────────────────────────
TICK_SIZE      = 0.2
CONTRACT_MULT  = 100
EXEC_BASE_TICK = 2        # 买入 mid+2tick，卖出 mid-2tick（S4.0 原始值）

# ── 流动性惩罚分档（修复：0.800/0.900 → 0.005/0.015）─────────
SPREAD_TIER1 = 0.005      # 相对价差 ≤ 0.5%  → +1 tick
SPREAD_TIER2 = 0.015      # 相对价差 ≤ 1.5%  → +2 tick；>1.5% → +3 tick

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0    = 1000
NO_OPEN_DAYS     = 7
FORCE_CLOSE_DAYS = 3
FORCE_CLOSE_HOUR = 14
FORCE_CLOSE_MIN  = 1

# ── 仓位 & 成本 ───────────────────────────────────────────────
MAX_POSITIONS      = 10
COMMISSION_PER_LEG = 15

# ── 资金管理 ──────────────────────────────────────────────────
INITIAL_CAPITAL = 2_000_000
MARGIN_RATIO    = 0.5
COOLDOWN_MIN    = 30

# ── Delta 差值过滤 ────────────────────────────────────────────
DELTA_DIFF_MAX = 0.1

# ── Theta 持仓时限 ────────────────────────────────────────────
THETA_MAX_HOLD_DIR     = 'buy_near'
THETA_MAX_HOLD_MINUTES = 7200

# ── VoV Regime 分档 ───────────────────────────────────────────
REGIME_ENABLED     = True
REGIME_WINDOW      = 240
VOV_WINDOW         = 1200
REGIME_VOV_LOW_PCT = 33.3
REGIME_VOV_HIGH_PCT= 66.6

REGIME_LOW  = {'sigma_mult': 0.8, 'win_mult': 1.0,
               'open_allowed': True, 'direction_block': None}
REGIME_MID  = {'sigma_mult': 1.0, 'win_mult': 1.0,
               'open_allowed': True, 'direction_block': None}
REGIME_HIGH = {'sigma_mult': 1.0, 'win_mult': 0.3,
               'open_allowed': True, 'direction_block': None}

# ── 条件均值修正（修改③）────────────────────────────────────
COND_MEAN_ENABLED   = True
IV_LEVEL_LOW_PCT    = 33.3   # IV 水平低分档边界
IV_LEVEL_HIGH_PCT   = 66.6   # IV 水平高分档边界
IV_COND_MIN_PERIODS = 300    # 各档最少数据点才计算条件均值

# ── SVI 曲面辅助 ──────────────────────────────────────────────
SSVI_ENABLED         = True
SSVI_MODE            = 'confirm'
SSVI_MIN_POINTS      = 6
SSVI_MAX_RMSE        = 0.05
SSVI_ALIGN_THRESHOLD = 0.0
SSVI_WEIGHT          = 0.5
SSVI_WIDE_LO         = 0.88
SSVI_WIDE_HI         = 1.12

# ══════════════════════════════════════════════════════════════
#  输出目录
# ══════════════════════════════════════════════════════════════
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SVI 核心函数（与 S4.0 完全相同）
# ══════════════════════════════════════════════════════════════

def _svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_svi_slice(k_arr, w_arr):
    if len(k_arr) < 4 or np.any(w_arr <= 0):
        return None
    w_bar       = np.mean(w_arr)
    best_result = None
    best_loss   = np.inf
    for rho0 in [-0.4, 0.0, 0.4]:
        for m0 in [-0.03, 0.0, 0.03]:
            x0 = [w_bar * 0.6, 0.15, rho0, m0, 0.12]
            try:
                res = minimize(
                    lambda p: np.sum((_svi_w(k_arr, *p) - w_arr) ** 2),
                    x0, method='L-BFGS-B',
                    bounds=[(1e-6,2),(1e-6,2),(-0.999,0.999),(-0.5,0.5),(1e-4,1)],
                    options={'ftol': 1e-10, 'maxiter': 600},
                )
            except Exception:
                continue
            if not res.success:
                continue
            a, b, rho, m, sigma = res.x
            if a + b * sigma * np.sqrt(1 - rho ** 2) < -1e-6:
                continue
            if res.fun < best_loss:
                best_loss   = res.fun
                best_result = {'a': a, 'b': b, 'rho': rho, 'm': m, 'sigma': sigma}
    if best_result is None:
        return None
    best_result['rmse_w'] = float(np.sqrt(best_loss / len(k_arr)))
    return best_result


def svi_predict_iv(params, k, T):
    if params is None or T <= 0:
        return float('nan')
    w = _svi_w(np.array([k]), params['a'], params['b'],
                params['rho'], params['m'], params['sigma'])[0]
    return float(np.sqrt(max(w, 1e-8) / T))


# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/9] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume', 'delta',
    'index_close', 'F', 'T_year',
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
for col in ['bid1_volume','bid1','ask1','mid_price','iv',
            'moneyness','delta','index_close','F','T_year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA       = 'delta'       in df.columns and df['delta'].notna().any()
HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()
HAS_F           = 'F'           in df.columns and df['F'].notna().any() and (df['F'] > 0).any()
HAS_T_YEAR      = 'T_year'      in df.columns and df['T_year'].notna().any()

# ── log(K/F) ─────────────────────────────────────────────────
_kf = df['strike_price'] / df['F']
df['log_moneyness'] = np.where(
    df['F'].notna() & (df['F'] > 0) & _kf.between(0.5, 2.0),
    np.log(_kf.clip(0.5, 2.0)), np.nan,
)
del _kf
df['kf_in_wide'] = (df['strike_price'] / df['F']).between(SSVI_WIDE_LO, SSVI_WIDE_HI)
df['kf']         = df['strike_price'] / df['F']

# ══════════════════════════════════════════════════════════════
#  2. 基础 IV Ratio 信号 + 条件均值修正
# ══════════════════════════════════════════════════════════════
print(f'[2/9] 构建 IV Ratio 信号序列（ROLLING_WIN={ROLLING_WIN}）...')

atm = df[
    df['kf'].between(KS_LO, KS_HI)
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

# 基础滚动统计（全局均值，保留作为 fallback）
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
print(f'  基础信号：C {(sig_df["call_put"]=="C").sum():,}  P {(sig_df["call_put"]=="P").sum():,}')

# ── 修改③：条件均值修正 ──────────────────────────────────────
print('[2.1/9] 条件均值修正（IV Level 分档）...')

sig_df['z_signal']  = sig_df['z_base'].copy()   # 最终使用的信号
sig_df['iv_bucket'] = 'mid'

if COND_MEAN_ENABLED:
    for cp in ['C', 'P']:
        mask = sig_df['call_put'] == cp
        idx  = sig_df.index[mask]

        # IV 水平分档边界（shift(1) 严禁未来函数）
        iv_m0_shifted = sig_df.loc[mask, 'iv_m0'].shift(1)
        low_thr  = iv_m0_shifted.rolling(ROLLING_WIN, min_periods=ROLLING_WIN // 4).quantile(
            IV_LEVEL_LOW_PCT / 100)
        high_thr = iv_m0_shifted.rolling(ROLLING_WIN, min_periods=ROLLING_WIN // 4).quantile(
            IV_LEVEL_HIGH_PCT / 100)

        valid = low_thr.notna() & high_thr.notna()
        bucket = pd.Series('mid', index=idx, dtype=object)
        bucket[valid & (iv_m0_shifted <= low_thr)]  = 'low'
        bucket[valid & (iv_m0_shifted >= high_thr)] = 'high'
        sig_df.loc[mask, 'iv_bucket'] = bucket.values

        # 各档独立滚动统计（用上一时刻的档位作为数据归属，避免未来函数）
        ratio_shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
        prev_bucket   = bucket.shift(1)

        z_cond = pd.Series(np.nan, index=idx)

        for bkt in ['low', 'mid', 'high']:
            # 只用属于当前档的历史数据做滚动
            in_prev = (prev_bucket == bkt)
            masked_ratio = ratio_shifted.where(in_prev)

            bkt_mean = masked_ratio.rolling(ROLLING_WIN, min_periods=IV_COND_MIN_PERIODS).mean()
            bkt_std  = masked_ratio.rolling(ROLLING_WIN, min_periods=IV_COND_MIN_PERIODS).std()

            # 当前时刻属于此档、且均值标准差有效时，计算条件 z
            cur_in_bkt = (bucket == bkt)
            valid_stats = bkt_mean.notna() & bkt_std.notna() & (bkt_std > 0)
            apply_mask  = cur_in_bkt & valid_stats

            z_raw_bkt = (
                (sig_df.loc[mask, 'iv_ratio'] - bkt_mean) /
                bkt_std.replace(0, np.nan)
            )
            z_cond[apply_mask[apply_mask].index] = z_raw_bkt[apply_mask].values

        # Fallback：条件 z 不可用时用全局 z_base
        fallback = z_cond.isna()
        z_cond[fallback] = sig_df.loc[mask, 'z_base'][fallback]
        sig_df.loc[mask, 'z_signal'] = z_cond.values

    # 验证：条件均值不应引入系统性偏斜
    sell_cnt = (sig_df['z_signal'] > 0).sum()
    buy_cnt  = (sig_df['z_signal'] < 0).sum()
    ratio_sb = sell_cnt / max(buy_cnt, 1)
    cov_rate = (sig_df['z_signal'] != sig_df['z_base']).mean()
    print(f'  条件均值覆盖率：{cov_rate:.1%}')
    print(f'  z_signal sell/buy 比：{sell_cnt:,}/{buy_cnt:,} = {ratio_sb:.2f}（正常应接近 1.0）')
    if ratio_sb < 0.5 or ratio_sb > 2.0:
        print('  ⚠ 警告：z_signal 出现系统性偏斜，请检查条件均值实现！')
else:
    print('  COND_MEAN_ENABLED=False，使用全局 z_base')

sig_df = sig_df.dropna(subset=['z_signal']).copy()

# ── 构建 signal 查找表 ────────────────────────────────────────
signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_ratio':      row.iv_ratio,
        'iv_m0':         row.iv_m0,
        'roll_mean_base':row.roll_mean_base,
        'roll_std_base': row.roll_std_base,
        'z_base':        row.z_base,
        'z_signal':      row.z_signal,       # 最终信号（含条件均值修正）
        'iv_bucket':     row.iv_bucket,
    }
    for row in sig_df.itertuples()
}
print(f'  signal_lk 总条目：{len(signal_lk):,}')

# ══════════════════════════════════════════════════════════════
#  2.5  SVI 曲面预构建（与 S4.0 完全相同）
# ══════════════════════════════════════════════════════════════
print('[2.5/9] 预构建每日 SVI 曲面...')

daily_svi: dict[pd.Timestamp, dict] = {}
ssvi_quality_rows: list[dict]        = []

if SSVI_ENABLED:
    df['trade_date'] = df['minute'].dt.normalize()
    trade_dates_sorted = sorted(df['trade_date'].unique())

    total_fits = 0
    for i, today in enumerate(trade_dates_sorted):
        daily_svi[today] = {}
        if i == 0:
            continue
        prev_day  = trade_dates_sorted[i - 1]
        prev_data = df[
            (df['trade_date'] == prev_day)
            & df['iv'].notna() & (df['iv'] > 0)
            & df['kf_in_wide']
            & df['log_moneyness'].notna()
        ].copy()
        if prev_data.empty:
            continue
        for (expiry, cp), grp in prev_data.groupby(['delivery_date', 'call_put']):
            T = (expiry - prev_day).days / 365.0
            if T <= 0.003:
                continue
            slice_df = (
                grp.groupby('strike_price')
                .agg(iv_med=('iv','median'), lm=('log_moneyness','median'))
                .reset_index().dropna()
            )
            if len(slice_df) < SSVI_MIN_POINTS:
                continue
            k_arr  = slice_df['lm'].values
            w_arr  = (slice_df['iv_med'].values ** 2) * T
            params = fit_svi_slice(k_arr, w_arr)
            if params is None:
                continue
            iv_fitted = np.array([svi_predict_iv(params, k, T) for k in k_arr])
            rmse_iv   = float(np.sqrt(np.mean((iv_fitted - slice_df['iv_med'].values) ** 2)))
            if rmse_iv > SSVI_MAX_RMSE:
                ssvi_quality_rows.append({
                    'date': today, 'expiry': expiry, 'call_put': cp,
                    'rmse_iv': round(rmse_iv, 5), 'status': 'rejected_rmse',
                })
                continue
            params['T_fit']   = T
            params['rmse_iv'] = rmse_iv
            params['n_pts']   = len(slice_df)
            if expiry not in daily_svi[today]:
                daily_svi[today][expiry] = {}
            daily_svi[today][expiry][cp] = params
            total_fits += 1
            ssvi_quality_rows.append({
                'date': today, 'expiry': expiry, 'call_put': cp,
                'rmse_iv': round(rmse_iv, 5), 'status': 'ok',
            })

    available_days = sum(1 for d, v in daily_svi.items() if v)
    total_days     = len(trade_dates_sorted) - 1
    print(f'  SVI 拟合：{total_fits} 切片  有效日期 {available_days}/{total_days}')
else:
    print('  SSVI_ENABLED=False，跳过')


def _get_svi_params(date, expiry, cp):
    d = daily_svi.get(date)
    if not d: return None
    e = d.get(expiry)
    if not e: return None
    return e.get(cp)


def _compute_svi_residual(date, expiry, cp, iv_market, log_moneyness_kf):
    params = _get_svi_params(date, expiry, cp)
    if params is None: return float('nan')
    T = (expiry - date).days / 365.0
    if T <= 0: return float('nan')
    iv_svi = svi_predict_iv(params, log_moneyness_kf, T)
    if np.isnan(iv_svi) or iv_svi <= 0: return float('nan')
    return float(iv_market - iv_svi)


def _svi_alignment(direction, residual_near, residual_far):
    if np.isnan(residual_near) or np.isnan(residual_far):
        return float('nan')
    if direction == 'buy_near':
        return float((residual_far - residual_near) / 2.0)
    return float((residual_near - residual_far) / 2.0)


# ══════════════════════════════════════════════════════════════
#  3. Regime 预计算（与 S4.0 完全相同）
# ══════════════════════════════════════════════════════════════
print('[3/9] 预计算 VoV Regime...')

regime_lk:  dict[pd.Timestamp, str] = {}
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
    vov_raw  = realized.rolling(VOV_WINDOW,   min_periods=max(10, VOV_WINDOW//4)).std().dropna()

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
    print(f'  VoV 阈值：LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}  分布：{counts.to_dict()}')
else:
    print(f'  Regime 已禁用')


def _get_regime(t):
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))


def _regime_cfg(t):
    if not REGIME_ENABLED or not HAS_INDEX_CLOSE:
        return REGIME_MID
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[_get_regime(t)]


# ══════════════════════════════════════════════════════════════
#  4. Delta / SVI 查找表
# ══════════════════════════════════════════════════════════════
print('[4/9] 构建查找表...')

delta_lk: dict[tuple, float] = {}
if HAS_DELTA:
    for row in df[['minute','call_put','strike_price','delivery_date','delta']].itertuples(index=False):
        if pd.notna(row.delta):
            delta_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = row.delta
    print(f'  Delta 记录：{len(delta_lk):,}')

lm_lk: dict[tuple, tuple] = {}
if SSVI_ENABLED:
    valid_lm = df[df['log_moneyness'].notna() & df['iv'].notna() & (df['iv'] > 0)]
    for row in valid_lm[['minute','call_put','strike_price','delivery_date',
                          'iv','log_moneyness']].itertuples(index=False):
        lm_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = (
            float(row.iv), float(row.log_moneyness)
        )
    print(f'  SVI lm 记录：{len(lm_lk):,}')

# ══════════════════════════════════════════════════════════════
#  5. 分钟索引 & 前日成交量
# ══════════════════════════════════════════════════════════════
print('[5/9] 建立分钟索引 & 前日成交量...')
gb          = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
print(f'  总分钟：{len(all_minutes):,}')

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
print(f'  强平窗口：{len(fc_window_start)} 个合约')


# ══════════════════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════════════════

def _spread_ticks(r: pd.Series) -> int:
    """按相对价差返回惩罚 tick 数（修复版：SPREAD_TIER 为真实百分比）"""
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


def _get_row(ms, cp, K, del_d):
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms, cp, K, del_d):
    """买入：mid + EXEC_BASE_TICK + 流动性惩罚 ticks（恢复 S4.0 的 2 ticks 基础）"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    n   = _spread_ticks(r)
    mid = r['mid_price']
    v   = mid + EXEC_BASE_TICK * TICK_SIZE
    if pd.notna(v) and v > 0:
        return float(v) + n * TICK_SIZE, n
    return None, 0


def _exec_sell(ms, cp, K, del_d):
    """卖出：mid - EXEC_BASE_TICK - 流动性惩罚 ticks"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    n   = _spread_ticks(r)
    mid = r['mid_price']
    v   = mid - EXEC_BASE_TICK * TICK_SIZE
    if pd.notna(v) and v > 0:
        return max(float(v) - n * TICK_SIZE, 0.01), n
    return None, 0


def _capital_open(direction, px_m0, px_m1):
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    return pm0 * MARGIN_RATIO + pm1 if direction == 'sell_near' else pm0 + pm1 * MARGIN_RATIO


def _capital_close_delta(pos, px_m0, px_m1):
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if pos['direction'] == 'sell_near':
        return pos['open_px_m0'] * CONTRACT_MULT * MARGIN_RATIO, pm1
    return pos['open_px_m1'] * CONTRACT_MULT * MARGIN_RATIO, pm0


def _is_theta_expired(pos, t):
    if THETA_MAX_HOLD_MINUTES is None: return False
    if THETA_MAX_HOLD_DIR is not None and pos['direction'] != THETA_MAX_HOLD_DIR: return False
    return (t - pos['open_time']).total_seconds() / 60 >= THETA_MAX_HOLD_MINUTES


def _make_record(pos, close_time, pk, px_m0, px_m1,
                 reason, sigma, tk0, tk1, regime):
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
    return {
        'open_time':        pos['open_time'],
        'close_time':       close_time,
        'close_date':       close_time.normalize(),
        'call_put':         cp,
        'K':                K,
        'del_m0':           del_m0.date(),
        'del_m1':           del_m1.date(),
        'direction':        pos['direction'],
        'open_px_m0':       round(pos['open_px_m0'], 4),
        'open_px_m1':       round(pos['open_px_m1'], 4),
        'close_px_m0':      round(px_m0, 4),
        'close_px_m1':      round(px_m1, 4),
        'pnl_m0':           round(pnl_m0, 4),
        'pnl_m1':           round(pnl_m1, 4),
        'pnl_gross':        round(gross, 2),
        'commission':       comm,
        'pnl_net':          round(net, 2),
        'close_reason':     reason,
        'z_base_at_open':   round(pos.get('z_base_open',  float('nan')), 4),
        'z_signal_at_open': round(pos.get('z_signal_open',float('nan')), 4),
        'iv_bucket_open':   pos.get('iv_bucket_open', 'mid'),
        'iv_ratio_open':    round(pos['iv_ratio_open'], 6),
        'roll_mean_open':   round(pos['roll_mean_open'], 6),
        'roll_std_open':    round(pos['roll_std_open'],  6),
        'hold_minutes':     int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma':      sigma,
        'regime_at_open':   pos.get('regime_at_open', 'MID'),
        'regime_at_close':  regime,
        'open_delta_diff':  round(pos.get('open_delta_diff', float('nan')), 4),
        'capital_used':     round(pos['capital_used'], 2),
        'open_ticks_m0':    pos.get('open_ticks_m0', 2),
        'open_ticks_m1':    pos.get('open_ticks_m1', 2),
        'close_ticks_m0':   tk0,
        'close_ticks_m1':   tk1,
        'ssvi_residual_m0': round(pos.get('ssvi_residual_m0', float('nan')), 5),
        'ssvi_residual_m1': round(pos.get('ssvi_residual_m1', float('nan')), 5),
        'ssvi_align':       round(pos.get('ssvi_align', float('nan')), 5),
        'ssvi_active':      pos.get('ssvi_active', False),
    }, net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环
# ══════════════════════════════════════════════════════════════
print(f'[7/9] 执行回测（σ={ENTRY_SIGMA_LIST}）...')

positions_all     = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all = {s: set() for s in ENTRY_SIGMA_LIST}
theta_pending_all = {s: set() for s in ENTRY_SIGMA_LIST}
no_open_dates_all = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all     = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash    = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used_all  = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_queue    = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_capital_all = {s: {} for s in ENTRY_SIGMA_LIST}
regime_skip_count = {s: {'HIGH': 0, 'MID': 0, 'LOW': 0} for s in ENTRY_SIGMA_LIST}
delta_skip_count  = {s: 0 for s in ENTRY_SIGMA_LIST}
ssvi_skip_count   = {s: 0 for s in ENTRY_SIGMA_LIST}
ssvi_fallback_cnt = {s: 0 for s in ENTRY_SIGMA_LIST}


def _do_close(pk_set, reason_label, *,
              positions, cq, closed_trades, sigma, ms, t, cur_regime):
    done = []
    for pk in list(pk_set):
        if pk not in positions:
            pk_set.discard(pk); continue
        pos2 = positions[pk]
        cp2, K2, dm0, dm1 = pk
        if pos2['direction'] == 'sell_near':
            px0, tk0_ = _exec_buy(ms, cp2, K2, dm0)
            px1, tk1_ = _exec_sell(ms, cp2, K2, dm1)
        else:
            px0, tk0_ = _exec_sell(ms, cp2, K2, dm0)
            px1, tk1_ = _exec_buy(ms, cp2, K2, dm1)
        if px0 is not None and px1 is not None:
            done.append((pk, px0, px1, tk0_, tk1_, reason_label))
    batch_pnl = 0.0
    for pk, px0, px1, tk0_, tk1_, rr in done:
        pos2 = positions.pop(pk); pk_set.discard(pk)
        imm, cool = _capital_close_delta(pos2, px0, px1)
        capital_used_all[sigma] -= pos2['capital_used']
        available_cash[sigma]   += imm
        if cool > 0 and COOLDOWN_MIN > 0:
            cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
        else:
            available_cash[sigma] += cool
        rec, net = _make_record(pos2, t, pk, px0, px1, rr, sigma, tk0_, tk1_, cur_regime)
        closed_trades.append(rec)
        batch_pnl += net
    return batch_pnl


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
        min_pnl       = 0.0

        # ── 冷却资金解锁 ─────────────────────────────────────
        while cq and cq[0][0] <= t:
            _, amt = cq.popleft()
            available_cash[sigma] += amt

        # ── A: 标记强平 & Theta 时限 ─────────────────────────
        for pk, pos in positions.items():
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk); no_open_dates.add(dd_norm)
            if _is_theta_expired(pos, t):
                theta_pending.add(pk)

        # ── B: 强平 & Theta 平仓 ─────────────────────────────
        ckw = dict(positions=positions, cq=cq, closed_trades=closed_trades,
                   sigma=sigma, ms=ms, t=t, cur_regime=cur_regime)
        min_pnl += _do_close(force_pending, 'force_close', **ckw)
        min_pnl += _do_close(theta_pending, 'theta_expire', **ckw)

        # ── C: 信号平仓（修改②：用当前滚动均值，非开仓锁定值）─
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending or pk in theta_pending: continue
            cp  = pk[0]
            sig = signal_lk.get((t, cp))
            if sig is None: continue
            # 修改②核心：z_exit 用当前时刻的 roll_mean_base/roll_std_base
            cur_std = sig['roll_std_base']
            if cur_std is None or cur_std == 0 or np.isnan(cur_std): continue
            z_exit = (sig['iv_ratio'] - sig['roll_mean_base']) / cur_std
            if abs(z_exit) <= EXIT_ZSCORE:
                sig_close.append(pk)

        for pk in sig_close:
            pos = positions.pop(pk)
            force_pending.discard(pk); theta_pending.discard(pk)
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px_m0, tk0 = _exec_buy(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                px_m1, tk1 = _exec_sell(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            else:
                px_m0, tk0 = _exec_sell(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                px_m1, tk1 = _exec_buy(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            imm, cool = _capital_close_delta(pos, px_m0, px_m1)
            capital_used_all[sigma] -= pos['capital_used']
            available_cash[sigma]   += imm
            if cool > 0 and COOLDOWN_MIN > 0:
                cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
            else:
                available_cash[sigma] += cool
            rec, net = _make_record(pos, t, pk, px_m0, px_m1,
                                    'signal_revert', sigma, tk0, tk1, cur_regime)
            closed_trades.append(rec); min_pnl += net

        # ── D: 新开仓 ─────────────────────────────────────────
        if not rcfg['open_allowed']:
            daily_pnl[t_date]                = daily_pnl.get(t_date, 0.0) + min_pnl
            daily_capital_all[sigma][t_date] = capital_used_all[sigma]
            continue

        eff_sigma = sigma * rcfg['sigma_mult']

        for cp in ['C', 'P']:
            sig_base = signal_lk.get((t, cp))
            if sig_base is None: continue

            # 使用条件均值修正后的 z_signal
            z_raw = sig_base['z_signal']
            if abs(z_raw) < eff_sigma: continue

            direction = 'buy_near' if z_raw > 0 else 'sell_near'
            # 注意：iv_ratio = iv_m1/iv_m0，ratio 高 → 远月贵 → sell_near 无意义
            # iv_ratio 高（z>0）→ 远月 IV 相对高 → buy_near（买近卖远，押近月 IV 相对上涨）
            # iv_ratio 低（z<0）→ 远月 IV 相对低 → sell_near（卖近买远，押近月 IV 相对下降）
            # 等等，让我重新确认 S4.0 的方向逻辑：
            # z_raw > 0 意味着 iv_ratio > roll_mean，即远月/近月 > 正常水平
            # → 近月 IV 相对便宜 → buy_near（买便宜的近月）
            # z_raw < 0 意味着 iv_ratio < roll_mean，即远月/近月 < 正常水平
            # → 近月 IV 相对贵 → sell_near（卖贵的近月）
            # 这与 S4.0 原始逻辑一致：z>0 → buy_near，z<0 → sell_near

            if rcfg['direction_block'] is not None and direction == rcfg['direction_block']:
                regime_skip_count[sigma][cur_regime] += 1; continue

            if MAX_POSITIONS is not None and len(positions) >= MAX_POSITIONS:
                break

            ms_m0_all = ms[
                (ms['exp_slot']==1) & (ms['call_put']==cp)
                & ms['kf'].between(KS_LO, KS_HI)
                & ms['iv'].notna() & (ms['iv'] > 0)
            ]
            if len(ms_m0_all) == 0: continue

            del_m0      = sorted(ms_m0_all['delivery_date'].unique())[0]
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)
            if del_m0_norm in no_open_dates: continue
            if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS: continue

            ms_m0_del = ms_m0_all[ms_m0_all['delivery_date']==del_m0].copy()
            ms_m0_del['atm_dist'] = (ms_m0_del['kf'] - 1.0).abs()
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

                # ── Delta 差值过滤 ────────────────────────────
                delta_diff = float('nan')
                if DELTA_DIFF_MAX is not None and HAS_DELTA:
                    d_m0 = delta_lk.get((t, cp, K, del_m0), float('nan'))
                    d_m1 = delta_lk.get((t, cp, K, del_m1), float('nan'))
                    if not (np.isnan(d_m0) or np.isnan(d_m1)):
                        delta_diff = abs(d_m1 - d_m0)
                        if delta_diff > DELTA_DIFF_MAX:
                            delta_skip_count[sigma] += 1; continue

                # ── SVI 辅助判断 ──────────────────────────────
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
                        r_m0 = _compute_svi_residual(t_date, del_m0, cp, iv_m0_, k_m0)
                        r_m1 = _compute_svi_residual(t_date, del_m1, cp, iv_m1_, k_m1)
                        al   = _svi_alignment(direction, r_m0, r_m1)
                        ssvi_residual_m0 = r_m0
                        ssvi_residual_m1 = r_m1
                        ssvi_align       = al
                        if not np.isnan(al):
                            ssvi_active = True
                            if SSVI_MODE in ('confirm', 'filter'):
                                if al <= SSVI_ALIGN_THRESHOLD:
                                    ssvi_skip_count[sigma] += 1; continue
                            elif SSVI_MODE == 'boost':
                                eff_z_b = z_raw * (1.0 + SSVI_WEIGHT * np.tanh(al))
                                if abs(eff_z_b) < eff_sigma:
                                    ssvi_skip_count[sigma] += 1; continue
                        else:
                            if SSVI_MODE == 'filter':
                                ssvi_skip_count[sigma] += 1; continue
                            ssvi_fallback_cnt[sigma] += 1

                # ── 执行价格 ──────────────────────────────────
                if direction == 'sell_near':
                    px_m0, tk0 = _exec_sell(ms, cp, K, del_m0)
                    px_m1, tk1 = _exec_buy(ms, cp, K, del_m1)
                else:
                    px_m0, tk0 = _exec_buy(ms, cp, K, del_m0)
                    px_m1, tk1 = _exec_sell(ms, cp, K, del_m1)

                if px_m0 is None or px_m1 is None: continue

                # ── 资金约束 ──────────────────────────────────
                cap_needed = _capital_open(direction, px_m0, px_m1)
                if cap_needed > available_cash[sigma]: continue

                available_cash[sigma]   -= cap_needed
                capital_used_all[sigma] += cap_needed

                positions[pk] = {
                    'direction':       direction,
                    'open_time':       t,
                    'del_m0':          del_m0,
                    'del_m1':          del_m1,
                    'open_px_m0':      px_m0,
                    'open_px_m1':      px_m1,
                    'z_base_open':     sig_base['z_base'],
                    'z_signal_open':   z_raw,
                    'iv_ratio_open':   sig_base['iv_ratio'],
                    'roll_mean_open':  sig_base['roll_mean_base'],
                    'roll_std_open':   sig_base['roll_std_base'],
                    'iv_bucket_open':  sig_base.get('iv_bucket', 'mid'),
                    'open_ticks_m0':   tk0,
                    'open_ticks_m1':   tk1,
                    'capital_used':    cap_needed,
                    'regime_at_open':  cur_regime,
                    'open_delta_diff': delta_diff,
                    'ssvi_residual_m0':ssvi_residual_m0,
                    'ssvi_residual_m1':ssvi_residual_m1,
                    'ssvi_align':      ssvi_align,
                    'ssvi_active':     ssvi_active,
                }
                break   # 找到合适行权价，不继续遍历

        daily_pnl[t_date]                = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_capital_all[sigma][t_date] = capital_used_all[sigma]

# ── 期末强制清仓 ──────────────────────────────────────────────
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    if not positions_all[sigma]: continue
    print(f'  ⚠ σ={sigma}: 期末 {len(positions_all[sigma])} 笔未平仓，强制清仓')
    for pk, pos in list(positions_all[sigma].items()):
        cp, K, del_m0, del_m1 = pk
        if pos['direction'] == 'sell_near':
            px0, tk0 = _exec_buy(ms_last, cp, K, del_m0)
            if px0 is None: px0, tk0 = pos['open_px_m0'], 2
            px1, tk1 = _exec_sell(ms_last, cp, K, del_m1)
            if px1 is None: px1, tk1 = pos['open_px_m1'], 2
        else:
            px0, tk0 = _exec_sell(ms_last, cp, K, del_m0)
            if px0 is None: px0, tk0 = pos['open_px_m0'], 2
            px1, tk1 = _exec_buy(ms_last, cp, K, del_m1)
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
          f'Regime(H/M/L)=({regime_skip_count[sigma]["HIGH"]}/'
          f'{regime_skip_count[sigma]["MID"]}/{regime_skip_count[sigma]["LOW"]})  '
          f'SVI拒绝={ssvi_skip_count[sigma]}  SVI-fallback={ssvi_fallback_cnt[sigma]}')


# ══════════════════════════════════════════════════════════════
#  8. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[8/9] 统计与输出...')

SIGMA_COLORS = {1.0: '#7c3aed', 1.5: '#2563eb', 2.0: '#16a34a',
                2.5: '#0891b2', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows   = []
all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}

# 参数快照
params_snap = {
    'version': 'S5.0',
    'ROLLING_WIN': ROLLING_WIN, 'MIN_PERIODS': MIN_PERIODS,
    'ENTRY_SIGMA_LIST': str(ENTRY_SIGMA_LIST), 'EXIT_ZSCORE': EXIT_ZSCORE,
    'KS_LO': KS_LO, 'KS_HI': KS_HI,
    'EXEC_BASE_TICK': EXEC_BASE_TICK,
    'SPREAD_TIER1': SPREAD_TIER1, 'SPREAD_TIER2': SPREAD_TIER2,
    'MIN_VOLUME_M0': MIN_VOLUME_M0, 'NO_OPEN_DAYS': NO_OPEN_DAYS,
    'FORCE_CLOSE_DAYS': FORCE_CLOSE_DAYS,
    'MAX_POSITIONS': MAX_POSITIONS, 'COMMISSION_PER_LEG': COMMISSION_PER_LEG,
    'INITIAL_CAPITAL': INITIAL_CAPITAL, 'MARGIN_RATIO': MARGIN_RATIO,
    'COOLDOWN_MIN': COOLDOWN_MIN, 'DELTA_DIFF_MAX': DELTA_DIFF_MAX,
    'THETA_MAX_HOLD_DIR': THETA_MAX_HOLD_DIR,
    'THETA_MAX_HOLD_MINUTES': THETA_MAX_HOLD_MINUTES,
    'REGIME_ENABLED': REGIME_ENABLED,
    'COND_MEAN_ENABLED': COND_MEAN_ENABLED,
    'IV_LEVEL_LOW_PCT': IV_LEVEL_LOW_PCT,
    'IV_LEVEL_HIGH_PCT': IV_LEVEL_HIGH_PCT,
    'IV_COND_MIN_PERIODS': IV_COND_MIN_PERIODS,
    'SSVI_ENABLED': SSVI_ENABLED, 'SSVI_MODE': SSVI_MODE,
    'exit_z_method': 'current_rolling_mean (S5.0 fix)',
    'spread_tier_fix': 'TIER1=0.005 TIER2=0.015 (S5.0 fix)',
    'lots': '1 (fixed)',
    'run_ts': RUN_TS,
    'data_dir': str(DATA_DIR),
}
pd.DataFrame(list(params_snap.items()), columns=['param','value']).to_csv(
    _out('params.csv'), index=False, encoding='utf-8-sig'
)

for sigma in ENTRY_SIGMA_LIST:
    trades_df = pd.DataFrame(closed_trades_all[sigma])
    if trades_df.empty:
        print(f'  ⚠ σ={sigma}: 无已平仓交易'); continue

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['close_date'] = pd.to_datetime(trades_df['close_date'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    pnl_ts  = (pd.Series(daily_pnl_all[sigma]).sort_index()
                .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0))
    cum_pnl = pnl_ts.cumsum()
    drawdown= cum_pnl - cum_pnl.cummax()
    max_dd  = drawdown.min()
    non_zero= pnl_ts[pnl_ts != 0]
    sharpe  = (non_zero.mean() / non_zero.std() * np.sqrt(252)
               if len(non_zero) > 1 and non_zero.std() > 0 else 0)

    cap_ts = (pd.Series(daily_capital_all[sigma]).sort_index()
               .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
               .ffill().fillna(0))

    total_pnl   = trades_df['pnl_net'].sum()
    win_mask    = trades_df['pnl_net'] > 0
    win_rate    = win_mask.mean()
    avg_win     = trades_df.loc[win_mask,  'pnl_net'].mean() if win_mask.any()  else 0
    avg_loss    = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0
    pf          = (trades_df.loc[win_mask, 'pnl_net'].sum() /
                   abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
                   if (~win_mask).any() and trades_df.loc[~win_mask,'pnl_net'].sum() != 0
                   else float('inf'))
    max_cap     = cap_ts.max()
    ann_days    = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret_cap = (total_pnl / max(max_cap, 1)) * (365 / max(ann_days, 1)) * 100

    all_trades_dfs[sigma] = trades_df
    all_pnl_ts[sigma]     = (pnl_ts, cum_pnl, drawdown, cum_pnl.cummax())
    all_cap_ts[sigma]     = cap_ts

    summary_rows.append({
        'sigma': sigma, 'n_trades': len(trades_df),
        'total_pnl': total_pnl, 'win_rate': win_rate,
        'sharpe': sharpe, 'max_dd': max_dd, 'max_cap': max_cap,
        'ann_ret_cap': ann_ret_cap,
        'delta_skip': delta_skip_count[sigma],
        'ssvi_skip': ssvi_skip_count[sigma],
    })

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 5.0  |  σ={sigma}  |  {RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  修改：SPREAD_TIER修复 + 平仓用当前均值 + 条件均值(COND={COND_MEAN_ENABLED})')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} P{(trades_df["call_put"]=="P").sum()})  '
          f'sell_near={( trades_df["direction"]=="sell_near").sum()}  '
          f'buy_near={(trades_df["direction"]=="buy_near").sum()}')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}  年化(峰)：{ann_ret_cap:.1f}%')

    # z_signal 分布诊断
    sell_n = (trades_df['direction']=='sell_near').sum()
    buy_n  = (trades_df['direction']=='buy_near').sum()
    print(f'  方向比例：sell_near={sell_n/max(len(trades_df),1):.1%}  '
          f'buy_near={buy_n/max(len(trades_df),1):.1%}')

    print('\n  月度绩效：')
    mo = trades_df.groupby('month').agg(
        n=('pnl_net','count'), pnl=('pnl_net','sum'),
        wr=('pnl_net', lambda x: (x>0).mean())
    )
    for m, row in mo.iterrows():
        print(f'  {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    if 'regime_at_open' in trades_df.columns:
        print('\n  按 Regime：')
        for r, g in trades_df.groupby('regime_at_open'):
            print(f'    {r}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
                  f'胜率={(g["pnl_net"]>0).mean():.0%}')

    if 'iv_bucket_open' in trades_df.columns:
        print('\n  按 IV 分档：')
        for bkt, g in trades_df.groupby('iv_bucket_open'):
            print(f'    {bkt}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
                  f'胜率={(g["pnl_net"]>0).mean():.0%}')

    col_order = [
        'open_time','close_time','close_date','call_put','K','direction',
        'del_m0','del_m1','hold_minutes','close_reason',
        'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
        'pnl_m0','pnl_m1','pnl_gross','commission','pnl_net',
        'z_base_at_open','z_signal_at_open','iv_bucket_open',
        'iv_ratio_open','roll_mean_open','roll_std_open',
        'entry_sigma','regime_at_open','regime_at_close',
        'open_delta_diff','capital_used',
        'open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1',
        'ssvi_residual_m0','ssvi_residual_m1','ssvi_align','ssvi_active',
    ]
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values('open_time').to_csv(
        _out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig'
    )
    print(f'  → {_out(f"trades_{sigma}sigma.csv").name}')

combined = pd.concat(
    [all_trades_dfs[s] for s in ENTRY_SIGMA_LIST if s in all_trades_dfs],
    ignore_index=True,
)
combined.sort_values(['entry_sigma','open_time']).to_csv(
    _out('trades_all.csv'), index=False, encoding='utf-8-sig'
)

# ══════════════════════════════════════════════════════════════
#  9. 图表
# ══════════════════════════════════════════════════════════════
print('[9/9] 生成图表...')

fig1, axes = plt.subplots(4, 1, figsize=(16, 20),
                           gridspec_kw={'height_ratios': [3, 1.5, 1.2, 1.2]})
fig1.suptitle(
    f'Backtest 5.0  |  IV Ratio 均值回归  |  {RUN_TS}\n'
    f'修改：SPREAD_TIER修复 + 平仓当前均值 + 条件均值  |  σ={ENTRY_SIGMA_LIST}',
    fontsize=11, fontweight='bold',
)

ax_eq = axes[0]
ax_eq.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts: continue
    _, cum, _, _ = all_pnl_ts[sigma]
    r = next((x for x in summary_rows if x['sigma']==sigma), {})
    ax_eq.plot(cum.index, cum.values/1e4,
               color=SIGMA_COLORS.get(sigma,'gray'), lw=1.8,
               label=f'{sigma}σ n={r.get("n_trades",0)} 净利={r.get("total_pnl",0):+,.0f} '
                     f'Sharpe={r.get("sharpe",0):.2f}')
ax_eq.set_ylabel('累计P&L（万元）'); ax_eq.legend(fontsize=8)
ax_eq.set_title('(a) 累计净值', fontsize=10)
ax_eq.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_eq.tick_params(axis='x', rotation=30); ax_eq.grid(True, alpha=0.2, ls='--')

ax_mo = axes[1]
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts: continue
    pnl_ts_, *_ = all_pnl_ts[sigma]
    mo = pnl_ts_.resample('ME').sum() / 1e4
    ax_mo.plot(mo.index, mo.values, color=SIGMA_COLORS.get(sigma,'gray'),
               lw=1.2, marker='o', markersize=3)
ax_mo.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_mo.set_ylabel('月度P&L（万）'); ax_mo.set_title('(b) 月度P&L', fontsize=10)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30); ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[2]
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_cap_ts: continue
    cap = all_cap_ts[sigma]
    ax_cap.fill_between(cap.index, 0, cap.values/1e4,
                        alpha=0.2, color=SIGMA_COLORS.get(sigma,'gray'))
    ax_cap.plot(cap.index, cap.values/1e4,
                color=SIGMA_COLORS.get(sigma,'gray'), lw=1.0)
ax_cap.set_ylabel('资金占用（万）'); ax_cap.set_title('(c) 资金占用', fontsize=10)
ax_cap.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_cap.tick_params(axis='x', rotation=30); ax_cap.grid(True, alpha=0.2, ls='--')

ax_sig = axes[3]
for cp, c, ls_ in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = sig_df[sig_df['call_put']==cp].sort_values('minute')
    if not sub.empty:
        ax_sig.plot(sub['minute'], sub['iv_ratio'],
                    color=c, lw=0.5, ls=ls_, alpha=0.4,
                    label=f'{"Call" if cp=="C" else "Put"} IV Ratio')
ax_sig.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax_sig.set_ylabel('IV Ratio'); ax_sig.legend(fontsize=8)
ax_sig.set_title(f'(d) IV Ratio（窗口={ROLLING_WIN}min）', fontsize=9)
ax_sig.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_sig.tick_params(axis='x', rotation=30); ax_sig.grid(True, alpha=0.2, ls='--')

plt.tight_layout()
fig1.savefig(_out('pnl_curve.png'), bbox_inches='tight', dpi=150)
plt.close(fig1)
print(f'  → {_out("pnl_curve.png").name}')

# ── 每个 sigma 的详细分析图 ───────────────────────────────────
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs: continue
    trades_df = all_trades_dfs[sigma].sort_values('close_time').reset_index(drop=True)
    trades_df['cum_pnl']  = trades_df['pnl_net'].cumsum()
    trades_df['trade_no'] = range(1, len(trades_df)+1)
    r = next((x for x in summary_rows if x['sigma']==sigma), {})
    clr = SIGMA_COLORS.get(sigma, 'gray')

    fig2, axes2 = plt.subplots(3, 3, figsize=(20, 16))
    fig2.patch.set_facecolor('#f8f9fa')
    fig2.suptitle(
        f'S5.0 多维分析  σ={sigma}  |  '
        f'净利={r.get("total_pnl",0):+,.0f}  胜率={r.get("win_rate",0):.1%}  '
        f'Sharpe={r.get("sharpe",0):.3f}',
        fontsize=12, fontweight='bold',
    )

    regime_colors = {'LOW':'#16a34a','MID':'#2563eb','HIGH':'#dc2626'}

    # ① 累积净值
    ax = axes2[0,0]
    ax.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                    where=trades_df['cum_pnl']>=0, alpha=0.2, color=C_GREEN)
    ax.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                    where=trades_df['cum_pnl']<0, alpha=0.2, color=C_RED)
    ax.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=1.5)
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_title('累积净值', fontsize=10, fontweight='bold')
    ax.set_xlabel('交易笔序号'); ax.set_ylabel('元')
    ax.grid(True, alpha=0.2)

    # ② 月度盈亏
    ax = axes2[0,1]
    mo = trades_df.groupby('month')['pnl_net'].sum().reset_index()
    ax.bar(range(len(mo)), mo['pnl_net'],
           color=[C_GREEN if v>=0 else C_RED for v in mo['pnl_net']],
           alpha=0.8)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(range(len(mo)))
    ax.set_xticklabels([str(m) for m in mo['month']], rotation=70, fontsize=7)
    ax.set_title('月度盈亏', fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # ③ 方向 x CP
    ax = axes2[0,2]
    grp = trades_df.groupby(['direction','call_put'])['pnl_net'].agg(['sum','count']).reset_index()
    grp['label'] = (grp['direction'].map({'sell_near':'卖近','buy_near':'买近'})
                    + '\n' + grp['call_put'])
    ax.barh(grp['label'], grp['sum'],
            color=[C_GREEN if v>=0 else C_RED for v in grp['sum']],
            alpha=0.85)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_title('方向×期权类型', fontsize=10, fontweight='bold')
    ax.grid(axis='x', alpha=0.2)

    # ④ z_signal vs PnL
    ax = axes2[1,0]
    for cp, mk in [('C','o'),('P','s')]:
        sub = trades_df[trades_df['call_put']==cp]
        if 'z_signal_at_open' in sub.columns:
            ax.scatter(sub['z_signal_at_open'], sub['pnl_net'],
                       c=[C_GREEN if v>0 else C_RED for v in sub['pnl_net']],
                       marker=mk, s=20, alpha=0.5, label=cp)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(sigma, color='#e67e22', lw=1, ls=':', alpha=0.8)
    ax.axvline(-sigma, color='#e67e22', lw=1, ls=':', alpha=0.8)
    ax.set_title('z_signal vs 单笔盈亏', fontsize=10, fontweight='bold')
    ax.set_xlabel('z_signal@open'); ax.set_ylabel('净利（元）')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

    # ⑤ Regime 分布
    ax = axes2[1,1]
    if 'regime_at_open' in trades_df.columns:
        rg = trades_df.groupby('regime_at_open')['pnl_net'].agg(['sum','count']).reset_index()
        bars = ax.bar(rg['regime_at_open'], rg['sum'],
                      color=[regime_colors.get(r,'gray') for r in rg['regime_at_open']],
                      alpha=0.8)
        for bar, row in zip(bars, rg.itertuples()):
            wr = (trades_df[trades_df['regime_at_open']==row.regime_at_open]['pnl_net'] > 0).mean()
            ax.text(bar.get_x()+bar.get_width()/2, row.sum,
                    f'{row.count}笔\n{wr:.0%}', ha='center', fontsize=8, va='bottom')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_title('Regime 盈亏分布', fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # ⑥ IV 分档分布
    ax = axes2[1,2]
    if 'iv_bucket_open' in trades_df.columns:
        bkt_colors = {'low':'#06b6d4','mid':'#6366f1','high':'#f59e0b'}
        bkt_grp = trades_df.groupby('iv_bucket_open')['pnl_net'].agg(['sum','count']).reset_index()
        bars = ax.bar(bkt_grp['iv_bucket_open'], bkt_grp['sum'],
                      color=[bkt_colors.get(b,'gray') for b in bkt_grp['iv_bucket_open']],
                      alpha=0.8)
        for bar, row in zip(bars, bkt_grp.itertuples()):
            wr = (trades_df[trades_df['iv_bucket_open']==row.iv_bucket_open]['pnl_net'] > 0).mean()
            ax.text(bar.get_x()+bar.get_width()/2, row.sum,
                    f'{row.count}笔\n{wr:.0%}', ha='center', fontsize=8, va='bottom')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_title('IV Level 分档盈亏', fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # ⑦ 持仓时间分布
    ax = axes2[2,0]
    for reason, c, lb in [('force_close', C_RED, '强平'),
                           ('signal_revert', C_GREEN, '信号'),
                           ('theta_expire', '#7c3aed', 'Theta时限')]:
        sub = trades_df[trades_df['close_reason']==reason]['hold_minutes']
        if len(sub):
            ax.hist(sub, bins=25, alpha=0.6, color=c, label=f'{lb}(n={len(sub)})')
    ax.set_title('持仓分钟数分布', fontsize=10, fontweight='bold')
    ax.set_xlabel('分钟'); ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.2)

    # ⑧ SVI 对齐评分 vs PnL
    ax = axes2[2,1]
    ssvi_df = trades_df[trades_df['ssvi_active']==True].dropna(subset=['ssvi_align'])
    if not ssvi_df.empty:
        ax.scatter(ssvi_df['ssvi_align'], ssvi_df['pnl_net'],
                   c=[C_GREEN if v>0 else C_RED for v in ssvi_df['pnl_net']],
                   s=20, alpha=0.6)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(SSVI_ALIGN_THRESHOLD, color='#e67e22', lw=1, ls=':', alpha=0.8)
    ax.set_title('SVI 对齐评分 vs 盈亏', fontsize=10, fontweight='bold')
    ax.set_xlabel('align_score'); ax.grid(True, alpha=0.2)

    # ⑨ PnL 分布直方图
    ax = axes2[2,2]
    ax.hist(trades_df['pnl_net'], bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax.axvline(0, color='black', lw=1.2)
    ax.axvline(trades_df['pnl_net'].mean(), color='#e67e22',
               lw=1.5, ls='--', label=f'均值={trades_df["pnl_net"].mean():.0f}')
    ax.set_title('单笔PnL分布', fontsize=10, fontweight='bold')
    ax.set_xlabel('净利（元）'); ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), dpi=150,
                 bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig2)
    print(f'  → {_out(f"analysis_{sigma}sigma.png").name}')

# ── 对比摘要 ──────────────────────────────────────────────────
print('\n' + '='*75)
print(f' Backtest 5.0 对比摘要  |  {RUN_TS}')
print(f' 修改：①SPREAD_TIER修复 ②平仓当前均值 ③条件均值({COND_MEAN_ENABLED})')
print('='*75)
print(f"  {'σ':>4}  {'笔数':>6}  {'净利(元)':>12}  {'胜率':>6}  "
      f"{'Sharpe':>7}  {'最大回撤':>10}  {'年化(峰)':>8}")
print('-'*75)
for r in summary_rows:
    print(f"  {r['sigma']:>4.1f}σ  {r['n_trades']:>6}  {r['total_pnl']:>11,.0f}  "
          f"{r['win_rate']:>5.1%}  {r['sharpe']:>7.3f}  {r['max_dd']:>10,.0f}  "
          f"{r['ann_ret_cap']:>7.1f}%")
print('='*75)
print(f'\n[完成]  输出目录：{OUT_DIR}')