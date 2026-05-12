#!/usr/bin/env python3
"""
Backtest 5.1 — 双卖主策略（改进版）
================================================================
【相对5.0的10条改进】

① Tail Put 行权价从7%虚值改到3%虚值（TAIL_PUT_MONEYNESS: 0.93 → 0.97）
   - 3~5%的急跌行情可以真实激活保护，不再等到7%才发力

② Tail Put 到期日延到M1（exp_slot=2，不随双卖M0同期到期）
   - 保护窗口不再有空档：双卖到期时保护Put仍在

③ 月度P&L控制（新增MONTHLY_PROFIT_TARGET / MONTHLY_LOSS_LIMIT）
   - 月度盈利≥2%：停止新开仓，存量仓位止盈目标降至30%
   - 月度亏损≥1.5%：停止新开仓直到月底

④ Delta对冲阈值从2.0降到0.5，频率从5分钟改到1分钟
   - DELTA_HEDGE_THRESHOLD=0.5, DELTA_HEDGE_INTERVAL=1
   - 更接近实时Delta中性，平滑净值曲线

⑤ 开仓行权价从ATM改成微OTM组合（Strangle而非Straddle）
   - Call选 kf≈1.03，Put选 kf≈0.97
   - 6%缓冲区内delta变化极慢，持仓体验更稳定
   - 位置key改为 (K_call, K_put, del_m0)

⑥ IV百分位过滤：pct_iv_m0 ≥ IV_PCT_MIN（默认40%分位）
   - 绝对IV水平低时禁止开仓，避免权利金薄时承担高风险

⑦ 趋势过滤：近5日标的涨跌超过5%时暂停开仓1交易日
   - TREND_FILTER_DAYS=5, TREND_FILTER_LIMIT=0.05
   - 趋势形成初期不追高位新仓

⑧ IV飙升主动退出：current_iv / open_iv_atm > IV_SPIKE_MULT（1.6）
   - 比止损价格更早的预警层，IV重新定价时主动出清
   - 开仓时记录open_iv_atm，每分钟扫描

⑨ HIGH Regime下总仓位上限降到50%（200万→100万）
   - MAX_CAPITAL_DEPLOYED_HIGH = INITIAL_CAPITAL * 0.50
   - 高VoV环境整体收缩，不只是提高入场门槛

⑩ 同一到期日最多持MAX_STRANGLE_PER_EXPIRY=2笔双卖
   - 分散到期日，单月单事件冲击从全仓受损变为部分受损
"""

from __future__ import annotations

import glob
import warnings
from bisect import bisect_right
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数配置
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN      = 1200
MIN_PERIODS      = 1200
ENTRY_SIGMA_LIST = [2.1, 2.2, 2.3]

# ── 行权价目标（改进⑤：微OTM Strangle）─────────────────────
STRANGLE_CALL_KF = 1.03     # 卖Call目标 kf（103%）
STRANGLE_PUT_KF  = 0.97     # 卖Put目标 kf（97%）
STRANGLE_KF_TOL  = 0.02     # 筛选容差：Call在(1.01,1.05)，Put在(0.95,0.99)

# ── ATM筛选（用于IV信号、对冲候选、iv_atm计算）──────────────
KS_LO = 0.97
KS_HI = 1.03

# ── 执行 ──────────────────────────────────────────────────────
TICK_SIZE     = 0.2
CONTRACT_MULT = 100

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0    = 1000
NO_OPEN_DAYS     = 7
FORCE_CLOSE_DAYS = 3
FORCE_CLOSE_HOUR = 14
FORCE_CLOSE_MIN  = 1

# ── 资金管理 ──────────────────────────────────────────────────
INITIAL_CAPITAL         = 2_000_000
MAX_CAPITAL_DEPLOYED    = 2_000_000       # 正常体制
MAX_CAPITAL_DEPLOYED_HIGH = 1_000_000     # 改进⑨：HIGH体制降至50%
MARGIN_RATIO            = 0.12
LOT_CAPITAL_FRACTION    = 0.10
MAX_LOTS_PER_TRADE      = 5
COMMISSION_PER_LEG      = 15
COOLDOWN_MIN            = 60

# ── 月度P&L控制（改进③）─────────────────────────────────────
MONTHLY_PROFIT_TARGET       = 0.10   # 月度盈利≥x%时停止新开仓
MONTHLY_LOSS_LIMIT          = 0.025   # 月度亏损≥1.5%时停止新开仓
STRANGLE_PROFIT_TARGET_POST = 0.70    # 月盈达标后存量止盈目标降至30%

# ── 双卖出场 ──────────────────────────────────────────────────
STRANGLE_PROFIT_TARGET  = 0.70
STRANGLE_STOP_LOSS      = 2.00
STRANGLE_MIN_HOLD_MIN   = 1440
STRANGLE_MAX_HOLD_MIN   = 21600

# ── IV飙升退出（改进⑧）──────────────────────────────────────
IV_SPIKE_MULT = 1.8   # current_atm_iv / open_iv_atm > 此值时主动退出

# ── IV百分位过滤（改进⑥）────────────────────────────────────
IV_PCT_MIN = 30.0      # pct_iv_m0 ≥ 此值才允许开仓（近月IV处于历史40%分位以上）

# ── 趋势过滤（改进⑦）────────────────────────────────────────
TREND_FILTER_DAYS   = 5       # 回望交易日数
TREND_FILTER_LIMIT  = 0.05    # 涨跌超过5%触发
TREND_COOLDOWN_MIN  = 60    # 触发后暂停1交易日（约240分钟×6根）

# ── 尾部看空保护（改进①②）──────────────────────────────────
TAIL_ENABLED           = True
TAIL_PUT_MONEYNESS     = 0.97    # 改进①：3%虚值（原0.93）
TAIL_MONEYNESS_TOL     = 0.02    # 容差：(0.95, 0.99)
TAIL_STRANGLES_PER_PUT = 3
TAIL_MIN_STRANGLES     = 2
# 改进②：Tail Put 选 M1（exp_slot=2），在A3扫描时也用M1的强平窗口

# ── Delta对冲（改进④）──────────────────────────────────────
DELTA_HEDGE_ENABLED    = True
DELTA_HEDGE_THRESHOLD  = 1.0     # 改进④ lower delta hedging thereshold
DELTA_HEDGE_TARGET     = 0.2
DELTA_HEDGE_INTERVAL   = 5       # 改进④：每分钟检查（原5分钟）
DELTA_HEDGE_MAX_LOTS   = 2
DELTA_HEDGE_EXIT_THR   = 0.25    # 对应缩小（原1.0）
DELTA_HEDGE_MAX_POS    = 4

# ── 分散到期日（改进⑩）─────────────────────────────────────
MAX_STRANGLE_PER_EXPIRY = 5

# ── TG比率 ────────────────────────────────────────────────────
TG_ENABLED    = True
EXIT_TG_SELL  = 0.6

# ── 市场Regime（VoV）─────────────────────────────────────────
REGIME_ENABLED      = True
REGIME_WINDOW       = 240
VOV_WINDOW          = 240
REGIME_VOV_LOW_PCT  = 33.3
REGIME_VOV_HIGH_PCT = 66.6

REGIME_LOW  = {'sigma_mult': 0.8,  'win_mult': 1.0}
REGIME_MID  = {'sigma_mult': 1.0,  'win_mult': 1.0}
REGIME_HIGH = {'sigma_mult': 1.0,  'win_mult': 0.5}

# ── SVI曲面 ───────────────────────────────────────────────────
SSVI_ENABLED         = False
SSVI_MIN_POINTS      = 6
SSVI_MAX_RMSE        = 0.05
SSVI_ALIGN_THRESHOLD = 0.0
SSVI_WIDE_LO         = 0.88
SSVI_WIDE_HI         = 1.12
SSVI_HALF_LOT_MULT   = 0.5

# ══════════════════════════════════════════════════════════════
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

SIGMA_COLORS = {1.5: '#2563eb', 2.0: '#16a34a', 2.5: '#dc2626'}


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SVI核心函数（与5.0相同）
# ══════════════════════════════════════════════════════════════

def _svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_svi_slice(k_arr, w_arr):
    if len(k_arr) < 4 or np.any(w_arr <= 0):
        return None
    w_bar = np.mean(w_arr)
    best_result, best_loss = None, np.inf
    for rho0 in [-0.4, 0.0, 0.4]:
        for m0 in [-0.03, 0.0, 0.03]:
            x0 = [w_bar * 0.6, 0.15, rho0, m0, 0.12]
            try:
                res = minimize(
                    lambda p: np.sum((_svi_w(k_arr, *p) - w_arr) ** 2), x0,
                    method='L-BFGS-B',
                    bounds=[(1e-6, 2.0), (1e-6, 2.0), (-0.999, 0.999), (-0.5, 0.5), (1e-4, 1.0)],
                    options={'ftol': 1e-10, 'maxiter': 600},
                )
            except Exception:
                continue
            if not res.success:
                continue
            a, b, rho, m, sigma_p = res.x
            if a + b * sigma_p * np.sqrt(1 - rho ** 2) < -1e-6:
                continue
            if res.fun < best_loss:
                best_loss = res.fun
                best_result = {'a': a, 'b': b, 'rho': rho, 'm': m, 'sigma': sigma_p}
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
print('[1/9] 加载数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta', 'gamma', 'theta_1d', 'vega',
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
missing = set(NEED_COLS) - set(load_cols)
if missing:
    print(f'  ⚠ 缺列: {missing}')

df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute'] = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])

for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv', 'moneyness',
            'delta', 'gamma', 'theta_1d', 'vega', 'index_close', 'F', 'T_year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行 | {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA = 'delta' in df.columns and df['delta'].notna().any()
HAS_GAMMA = 'gamma' in df.columns and df['gamma'].notna().any()
HAS_THETA = 'theta_1d' in df.columns and df['theta_1d'].notna().any()
HAS_VEGA  = 'vega' in df.columns and df['vega'].notna().any()
HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()
HAS_F = 'F' in df.columns and df['F'].notna().any() and (df['F'] > 0).any()

_kf = df['strike_price'] / df['F']
df['kf'] = _kf
df['log_moneyness'] = np.where(
    df['F'].notna() & (df['F'] > 0) & _kf.between(0.5, 2.0),
    np.log(_kf.clip(0.5, 2.0)), np.nan)
df['kf_in_wide'] = _kf.between(SSVI_WIDE_LO, SSVI_WIDE_HI)
del _kf

print(f'  Greeks: delta={HAS_DELTA} gamma={HAS_GAMMA} theta={HAS_THETA} vega={HAS_VEGA}')

# ══════════════════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号
# ══════════════════════════════════════════════════════════════
print('[2/9] 构建 IV Ratio 信号序列...')

atm = df[df['kf'].between(KS_LO, KS_HI) & df['iv'].notna() & (df['iv'] > 0)].copy()
iv_grp = (atm.groupby(['minute', 'call_put', 'exp_slot'])['iv']
          .median().reset_index().rename(columns={'iv': 'iv_med'}))
iv_m0 = (iv_grp[iv_grp['exp_slot'] == 1][['minute', 'call_put', 'iv_med']]
         .rename(columns={'iv_med': 'iv_m0'}))
iv_m1 = (iv_grp[iv_grp['exp_slot'] == 2][['minute', 'call_put', 'iv_med']]
         .rename(columns={'iv_med': 'iv_m1'}))
sig_df = iv_m0.merge(iv_m1, on=['minute', 'call_put'], how='inner')
sig_df['iv_ratio'] = sig_df['iv_m1'] / sig_df['iv_m0'].replace(0, np.nan)
sig_df = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df = sig_df.sort_values(['call_put', 'minute']).reset_index(drop=True)

WIN_MULT_UNIQUE = sorted({1.0, REGIME_HIGH['win_mult']})
for cp in ['C', 'P']:
    mask = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    for wm in WIN_MULT_UNIQUE:
        eff_win = max(int(ROLLING_WIN * wm), 30)
        eff_min = max(int(MIN_PERIODS * wm), 20)
        sig_df.loc[mask, f'roll_mean_{wm}'] = shifted.rolling(eff_win, min_periods=eff_min).mean()
        sig_df.loc[mask, f'roll_std_{wm}']  = shifted.rolling(eff_win, min_periods=eff_min).std()

    sig_df.loc[mask, 'z_base'] = (
        (sig_df.loc[mask, 'iv_ratio'] - sig_df.loc[mask, 'roll_mean_1.0'])
        / sig_df.loc[mask, 'roll_std_1.0'].replace(0, np.nan)
    )
    shifted_m0 = sig_df.loc[mask, 'iv_m0'].shift(1)
    rm0_mean = shifted_m0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS // 4).mean()
    rm0_std  = shifted_m0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS // 4).std()
    sig_df.loc[mask, 'pct_iv_m0'] = norm.cdf(
        ((sig_df.loc[mask, 'iv_m0'] - rm0_mean) / rm0_std.replace(0, np.nan)).values
    ) * 100

sig_df = sig_df.dropna(subset=['z_base']).copy()

signal_lk: dict[tuple, dict] = {}
for row_dict in sig_df.to_dict('records'):
    entry = {
        'iv_ratio': row_dict['iv_ratio'],
        'iv_m0':    row_dict['iv_m0'],
        'iv_m1':    row_dict['iv_m1'],
        'z_base':   row_dict['z_base'],
        'pct_iv_m0': row_dict.get('pct_iv_m0', float('nan')),
    }
    for wm in WIN_MULT_UNIQUE:
        entry[f'roll_mean_{wm}'] = row_dict[f'roll_mean_{wm}']
        entry[f'roll_std_{wm}']  = row_dict[f'roll_std_{wm}']
    signal_lk[(row_dict['minute'], row_dict['call_put'])] = entry

print(f'  信号分钟 C:{sum(1 for k in signal_lk if k[1]=="C"):,}  '
      f'P:{sum(1 for k in signal_lk if k[1]=="P"):,}')


def _get_z(sig: dict, win_mult: float) -> float:
    rm = sig.get(f'roll_mean_{win_mult}', sig.get('roll_mean_1.0'))
    rs = sig.get(f'roll_std_{win_mult}', sig.get('roll_std_1.0'))
    if rm is None or rs is None or pd.isna(rm) or pd.isna(rs) or rs <= 0:
        return float('nan')
    return (sig['iv_ratio'] - rm) / rs


# ══════════════════════════════════════════════════════════════
#  2.5 SVI 曲面
# ══════════════════════════════════════════════════════════════
print('[2.5/9] 构建每日 SVI 曲面...')

daily_svi: dict[pd.Timestamp, dict] = {}

if SSVI_ENABLED:
    df['trade_date'] = df['minute'].dt.normalize()
    trade_dates_sorted = sorted(df['trade_date'].unique())
    total_fits = 0
    for i, today in enumerate(trade_dates_sorted):
        daily_svi[today] = {}
        if i == 0:
            continue
        prev_day = trade_dates_sorted[i - 1]
        prev_data = df[
            (df['trade_date'] == prev_day) & df['iv'].notna() & (df['iv'] > 0)
            & df['kf_in_wide'] & df['log_moneyness'].notna()
        ].copy()
        if prev_data.empty:
            continue
        for (expiry, cp), grp in prev_data.groupby(['delivery_date', 'call_put']):
            T = (expiry - prev_day).days / 365.0
            if T <= 0.003:
                continue
            slice_df = grp.groupby('strike_price').agg(
                iv_med=('iv', 'median'), lm=('log_moneyness', 'median')
            ).reset_index().dropna()
            if len(slice_df) < SSVI_MIN_POINTS:
                continue
            k_arr = slice_df['lm'].values
            w_arr = (slice_df['iv_med'].values ** 2) * T
            params = fit_svi_slice(k_arr, w_arr)
            if params is None:
                continue
            iv_fitted = np.array([svi_predict_iv(params, k, T) for k in k_arr])
            rmse_iv = float(np.sqrt(np.mean((iv_fitted - slice_df['iv_med'].values) ** 2)))
            if rmse_iv > SSVI_MAX_RMSE:
                continue
            params['T_fit'] = T
            params['rmse_iv'] = rmse_iv
            if expiry not in daily_svi[today]:
                daily_svi[today][expiry] = {}
            daily_svi[today][expiry][cp] = params
            total_fits += 1
    print(f'  SVI 拟合完成：{total_fits} 个切片')


def _get_svi_params(date, expiry, cp):
    d = daily_svi.get(date)
    if not d:
        return None
    e = d.get(expiry)
    return e.get(cp) if e else None


def _svi_lot_mult(t_date, del_m0, cp, iv_m0_val, log_k_m0):
    if not SSVI_ENABLED or np.isnan(log_k_m0):
        return 1.0
    params = _get_svi_params(t_date, del_m0, cp)
    if params is None:
        return 1.0
    T = (del_m0 - t_date).days / 365.0
    if T <= 0:
        return 1.0
    iv_svi = svi_predict_iv(params, log_k_m0, T)
    if np.isnan(iv_svi) or iv_svi <= 0:
        return 1.0
    return 1.0 if (iv_m0_val - iv_svi) >= SSVI_ALIGN_THRESHOLD else SSVI_HALF_LOT_MULT


# ══════════════════════════════════════════════════════════════
#  3. Regime 预计算
# ══════════════════════════════════════════════════════════════
print('[3/9] 预计算 VoV Regime...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None
vov_low_thr = vov_high_thr = 0.0

# 提前计算 idx_ts 供 Regime 和 趋势过滤 共用
idx_ts = pd.Series(dtype=float)
if HAS_INDEX_CLOSE:
    idx_ts = (df[df['exp_slot'] == 1]
              .groupby('minute')['index_close'].first()
              .sort_index())
    idx_ts = idx_ts[idx_ts > 0].dropna()

if REGIME_ENABLED and not idx_ts.empty:
    log_ret = np.log(idx_ts / idx_ts.shift(1))
    realized = (log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW // 4))
                .std() * np.sqrt(240))
    vov_raw = realized.rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW // 4)).std().dropna()
    vov_shifted = vov_raw.shift(1).dropna()
    vov_low_thr  = float(vov_shifted.quantile(REGIME_VOV_LOW_PCT / 100))
    vov_high_thr = float(vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100))

    def _classify(v):
        if v <= vov_low_thr:  return 'LOW'
        if v >= vov_high_thr: return 'HIGH'
        return 'MID'

    regime_lk = {ts: _classify(v) for ts, v in vov_shifted.items()}
    vov_series = vov_shifted
    counts = pd.Series(list(regime_lk.values())).value_counts()
    print(f'  VoV LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}  分布:{counts.to_dict()}')


def _get_regime(t):
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))


def _regime_cfg(t):
    r = _get_regime(t)
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[r]


def _max_cap_deployed(regime: str) -> float:
    """改进⑨：HIGH体制下总仓位上限减半"""
    return MAX_CAPITAL_DEPLOYED_HIGH if regime == 'HIGH' else MAX_CAPITAL_DEPLOYED


# ══════════════════════════════════════════════════════════════
#  3.5 趋势过滤预计算（改进⑦）
# ══════════════════════════════════════════════════════════════
print('[3.5/9] 预计算趋势过滤...')

trend_filter_lk: dict[pd.Timestamp, bool] = {}  # True = 触发趋势过滤（禁止开仓）

if not idx_ts.empty:
    # 取每日收盘（最后一个分钟）
    daily_close = idx_ts.resample('B').last().dropna()
    daily_close_shifted = daily_close.shift(TREND_FILTER_DAYS)
    trend_ret = (daily_close / daily_close_shifted - 1).abs()
    # 映射回分钟级别
    for minute_ts in idx_ts.index:
        day = minute_ts.normalize()
        ret = trend_ret.get(day, 0.0)
        if pd.isna(ret):
            ret = 0.0
        trend_filter_lk[minute_ts] = bool(ret >= TREND_FILTER_LIMIT)

trending_count = sum(1 for v in trend_filter_lk.values() if v)
print(f'  趋势过滤触发分钟数：{trending_count:,} / {len(trend_filter_lk):,}')


def _is_trending(t: pd.Timestamp) -> bool:
    return trend_filter_lk.get(t, False)


# ══════════════════════════════════════════════════════════════
#  4. Greeks 查找表
# ══════════════════════════════════════════════════════════════
print('[4/9] 构建 Greeks 查找表...')

delta_lk: dict[tuple, float] = {}
gamma_lk: dict[tuple, float] = {}
theta_lk: dict[tuple, float] = {}
vega_lk:  dict[tuple, float] = {}
lm_lk:    dict[tuple, tuple] = {}

greeks_cols = [c for c in ['delta', 'gamma', 'theta_1d', 'vega']
               if c in df.columns and df[c].notna().any()]
extra_cols = ['iv', 'log_moneyness'] if 'log_moneyness' in df.columns else []
for row in df[['minute', 'call_put', 'strike_price', 'delivery_date']
               + greeks_cols + extra_cols].itertuples(index=False):
    key = (row.minute, row.call_put, int(row.strike_price), row.delivery_date)
    if HAS_DELTA and hasattr(row, 'delta') and pd.notna(row.delta):
        delta_lk[key] = float(row.delta)
    if HAS_GAMMA and hasattr(row, 'gamma') and pd.notna(row.gamma):
        gamma_lk[key] = float(row.gamma)
    if HAS_THETA and hasattr(row, 'theta_1d') and pd.notna(row.theta_1d):
        theta_lk[key] = float(row.theta_1d)
    if HAS_VEGA and hasattr(row, 'vega') and pd.notna(row.vega):
        vega_lk[key] = float(row.vega)
    if SSVI_ENABLED and hasattr(row, 'iv') and hasattr(row, 'log_moneyness'):
        if pd.notna(row.iv) and pd.notna(row.log_moneyness) and row.iv > 0:
            lm_lk[key] = (float(row.iv), float(row.log_moneyness))

print(f'  delta={len(delta_lk):,} gamma={len(gamma_lk):,} theta={len(theta_lk):,}')


def _tg_strangle(t, K_call: int, K_put: int, del_m0, spot: float, iv_ann: float) -> float:
    """双卖TG比率（改进⑤：Call和Put可不同行权价）"""
    if not (HAS_GAMMA and HAS_THETA) or spot <= 0 or iv_ann <= 0:
        return float('nan')
    g_c  = gamma_lk.get((t, 'C', K_call, del_m0), 0.0)
    g_p  = gamma_lk.get((t, 'P', K_put,  del_m0), 0.0)
    th_c = theta_lk.get((t, 'C', K_call, del_m0), 0.0)
    th_p = theta_lk.get((t, 'P', K_put,  del_m0), 0.0)
    net_gamma = g_c + g_p
    net_theta = -(th_c + th_p)
    sigma_daily = iv_ann / np.sqrt(252)
    gamma_pnl = 0.5 * abs(net_gamma) * (sigma_daily * spot) ** 2 * CONTRACT_MULT
    theta_yuan = abs(net_theta) * CONTRACT_MULT
    if gamma_pnl < 1e-8:
        return float('nan')
    return theta_yuan / gamma_pnl


# ══════════════════════════════════════════════════════════════
#  5. 分钟索引 & 前日成交量
# ══════════════════════════════════════════════════════════════
print('[5/9] 分钟索引 & 成交量...')

gb = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
print(f'  总分钟数：{len(all_minutes):,}')

m0_df = df[df['exp_slot'] == 1].copy()
m0_df['t_date'] = m0_df['minute'].dt.normalize()
daily_vol = m0_df.groupby(['t_date', 'call_put', 'strike_price', 'delivery_date'])['bid1_volume'].sum()
prev_vol_lk: dict[tuple, float] = {}
for (cp, K, del_d), grp in m0_df.groupby(['call_put', 'strike_price', 'delivery_date']):
    dates_sorted = sorted(grp['t_date'].unique())
    for i in range(1, len(dates_sorted)):
        vol = float(daily_vol.get((dates_sorted[i - 1], cp, K, del_d), 0.0))
        prev_vol_lk[(dates_sorted[i], cp, int(K), del_d)] = vol

# ══════════════════════════════════════════════════════════════
#  6. 交易日 & 强平窗口
# ══════════════════════════════════════════════════════════════
print('[6/9] 交易日 & 强平窗口...')

all_trade_dates = sorted(df['minute'].dt.normalize().unique())
all_delivery_dates = sorted(df['delivery_date'].unique())

_days_cache: dict[tuple, int] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    dd_idx = bisect_right(all_trade_dates, dd_norm)
    for td in all_trade_dates:
        _days_cache[(td, dd_norm)] = dd_idx - bisect_right(all_trade_dates, td)

fc_window_start: dict[pd.Timestamp, pd.Timestamp] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    for td in all_trade_dates:
        if _days_cache.get((td, dd_norm), 9999) == FORCE_CLOSE_DAYS:
            fc_window_start[dd_norm] = pd.Timestamp(
                td.year, td.month, td.day, FORCE_CLOSE_HOUR, FORCE_CLOSE_MIN, 0)
            break
print(f'  强平窗口：{len(fc_window_start)} 个')

# ══════════════════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════════════════

def _get_row(ms, cp, K, del_d):
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None, 0
    px = float(r['ask1']) if pd.notna(r['ask1']) and r['ask1'] > 0 else None
    if px:
        return px, 0
    mid = float(r['mid_price']) if pd.notna(r['mid_price']) and r['mid_price'] > 0 else None
    return (mid, 0) if mid else (None, 0)


def _exec_sell(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None, 0
    px = float(r['bid1']) if pd.notna(r['bid1']) and r['bid1'] > 0 else None
    if px:
        return px, 0
    mid = float(r['mid_price']) if pd.notna(r['mid_price']) and r['mid_price'] > 0 else None
    return (mid, 0) if mid else (None, 0)


def _get_mid(ms, cp, K, del_d) -> float:
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return float('nan')
    mid = r['mid_price']
    if pd.notna(mid) and mid > 0:
        return float(mid)
    b1 = r.get('bid1', float('nan'))
    a1 = r.get('ask1', float('nan'))
    if pd.notna(b1) and pd.notna(a1) and b1 > 0 and a1 > 0:
        return (float(b1) + float(a1)) / 2
    return float('nan')


def _capital_strangle(px_call, px_put) -> float:
    return (px_call + px_put) * CONTRACT_MULT * MARGIN_RATIO * 2.0


def _capital_tail(px_put) -> float:
    return px_put * CONTRACT_MULT


def _capital_hedge(px) -> float:
    return px * CONTRACT_MULT


def _calc_lots(capital_per_lot: float, available_cash: float) -> int:
    if capital_per_lot <= 0 or available_cash <= 0:
        return 0
    max_by_frac = max(1, int(INITIAL_CAPITAL * LOT_CAPITAL_FRACTION / capital_per_lot))
    max_by_cash = int(available_cash / capital_per_lot)
    return min(max_by_frac, max_by_cash, MAX_LOTS_PER_TRADE)


def _days_to_expiry(t_date, del_norm) -> int:
    return _days_cache.get((t_date, del_norm), 9999)


def _is_force_close(t, del_norm) -> bool:
    fc_start = fc_window_start.get(del_norm)
    return fc_start is not None and t >= fc_start


def _make_record_strangle(pos, close_time, pk, px_call, px_put, reason,
                          sigma, regime, open_premium) -> tuple:
    K_call, K_put, del_m0 = pk
    lots = pos['lots']
    gross = ((pos['open_px_call'] - px_call) + (pos['open_px_put'] - px_put)) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 4 * lots
    net = gross - comm
    close_premium = (px_call + px_put) * CONTRACT_MULT * lots
    profit_ratio = (open_premium - close_premium) / open_premium if open_premium > 0 else float('nan')
    hold_min = int((close_time - pos['open_time']).total_seconds() / 60)
    return {
        'open_time':  pos['open_time'],  'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'strangle',
        'call_put': 'C+P', 'K_call': K_call, 'K_put': K_put,
        'del_m0': del_m0.date(), 'direction': 'strangle_sell', 'lots': lots,
        'open_px_call':  round(pos['open_px_call'], 4),
        'open_px_put':   round(pos['open_px_put'], 4),
        'close_px_call': round(px_call, 4),
        'close_px_put':  round(px_put, 4),
        'open_premium':  round(open_premium, 2),
        'close_premium': round(close_premium, 2),
        'profit_ratio':  round(profit_ratio, 4) if not np.isnan(profit_ratio) else float('nan'),
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason,
        'z_at_open': round(pos.get('z_open', 0), 4),
        'hold_minutes': hold_min,
        'entry_sigma': sigma,
        'regime_at_open': pos.get('regime_open', 'MID'),
        'regime_at_close': regime,
        'open_tg': round(pos.get('open_tg', float('nan')), 4),
        'open_iv_atm': round(pos.get('open_iv_atm', float('nan')), 4),
        'ssvi_active': pos.get('ssvi_active', False),
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


def _make_record_tail(pos, close_time, pk, px_close, reason, regime) -> tuple:
    K, del_m0 = pk
    lots = pos['lots']
    gross = (px_close - pos['open_px']) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 2 * lots
    net = gross - comm
    hold_min = int((close_time - pos['open_time']).total_seconds() / 60)
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'tail_put',
        'call_put': 'P', 'K_call': 0, 'K_put': K,
        'del_m0': del_m0.date(), 'direction': 'tail_long_put', 'lots': lots,
        'open_px_call': 0.0, 'open_px_put': round(pos['open_px'], 4),
        'close_px_call': 0.0, 'close_px_put': round(px_close, 4),
        'open_premium': round(pos['open_px'] * CONTRACT_MULT * lots, 2),
        'close_premium': round(px_close * CONTRACT_MULT * lots, 2),
        'profit_ratio': float('nan'),
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason,
        'z_at_open': 0.0, 'hold_minutes': hold_min, 'entry_sigma': 0.0,
        'regime_at_open': pos.get('regime_open', 'MID'),
        'regime_at_close': regime,
        'open_tg': float('nan'), 'open_iv_atm': float('nan'),
        'ssvi_active': False,
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


def _make_record_hedge(pos, close_time, pk, px_close, reason, regime) -> tuple:
    cp, K, del_m0 = pk
    lots = pos['lots']
    sign = 1 if pos['direction'] == 'hedge_buy' else -1
    gross = sign * (px_close - pos['open_px']) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 2 * lots
    net = gross - comm
    hold_min = int((close_time - pos['open_time']).total_seconds() / 60)
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'hedge',
        'call_put': cp, 'K_call': K if cp == 'C' else 0, 'K_put': K if cp == 'P' else 0,
        'del_m0': del_m0.date(), 'direction': pos['direction'], 'lots': lots,
        'open_px_call': round(pos['open_px'], 4) if cp == 'C' else 0.0,
        'open_px_put':  round(pos['open_px'], 4) if cp == 'P' else 0.0,
        'close_px_call': round(px_close, 4) if cp == 'C' else 0.0,
        'close_px_put':  round(px_close, 4) if cp == 'P' else 0.0,
        'open_premium': round(pos['open_px'] * CONTRACT_MULT * lots, 2),
        'close_premium': round(px_close * CONTRACT_MULT * lots, 2),
        'profit_ratio': float('nan'),
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason,
        'z_at_open': 0.0, 'hold_minutes': hold_min, 'entry_sigma': 0.0,
        'regime_at_open': regime, 'regime_at_close': regime,
        'open_tg': float('nan'), 'open_iv_atm': float('nan'),
        'ssvi_active': False,
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


def _net_portfolio_delta(t, positions_str_s, positions_tail_s, positions_hdg_s) -> float:
    """组合净Delta（改进⑤：Call和Put行权价分离）"""
    net = 0.0
    for (K_call, K_put, del_m0), pos in positions_str_s.items():
        d_c = delta_lk.get((t, 'C', K_call, del_m0), 0.0)
        d_p = delta_lk.get((t, 'P', K_put,  del_m0), 0.0)
        net += (-d_c - d_p) * pos['lots']
    for (K, del_m0), pos in positions_tail_s.items():
        d_p = delta_lk.get((t, 'P', K, del_m0), 0.0)
        net += d_p * pos['lots']
    for (cp, K, del_m0), pos in positions_hdg_s.items():
        d = delta_lk.get((t, cp, K, del_m0), 0.0)
        net += (d if pos['direction'] == 'hedge_buy' else -d) * pos['lots']
    return net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环（多σ并行）
# ══════════════════════════════════════════════════════════════
print(f'[7/9] 执行回测 σ={ENTRY_SIGMA_LIST}...')

positions_str  = {s: {} for s in ENTRY_SIGMA_LIST}
positions_tail = {s: {} for s in ENTRY_SIGMA_LIST}
positions_hdg  = {s: {} for s in ENTRY_SIGMA_LIST}
closed_trades  = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all  = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used   = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_q     = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_cap_all  = {s: {} for s in ENTRY_SIGMA_LIST}
hedge_counter  = {s: 0 for s in ENTRY_SIGMA_LIST}
trend_cooldown = {s: pd.Timestamp('1970-01-01') for s in ENTRY_SIGMA_LIST}

stats = {s: {k: 0 for k in [
    'str_open', 'tail_open', 'hdg_open',
    'profit_exit', 'stop_exit', 'tg_exit', 'force_exit', 'maxhold_exit', 'ivspike_exit',
    'cap_skip', 'svi_half', 'trend_skip', 'monthly_skip', 'expiry_skip', 'ivpct_skip',
]} for s in ENTRY_SIGMA_LIST}


for sigma in ENTRY_SIGMA_LIST:
    positions_str_s  = positions_str[sigma]
    positions_tail_s = positions_tail[sigma]
    positions_hdg_s  = positions_hdg[sigma]
    closed_s     = closed_trades[sigma]
    daily_pnl_s  = daily_pnl_all[sigma]
    cash_ref     = [available_cash[sigma]]
    cap_ref      = [capital_used[sigma]]

    # 改进③：月度P&L控制
    monthly_pnl: dict[object, float] = {}    # pd.Period → float
    monthly_state: dict[object, str]  = {}   # 'normal' | 'profit_taken' | 'loss_limited'

    force_str_pending:   set = set()
    profit_str_pending:  set = set()
    stop_str_pending:    set = set()
    tg_str_pending:      set = set()
    maxhold_str_pending: set = set()
    ivspike_str_pending: set = set()

    force_tail_pending: set = set()
    force_hdg_pending:  set = set()

    print(f'\n  σ={sigma} 开始回测...')

    for mi, t in enumerate(all_minutes):
        if mi % 10000 == 0:
            print(f'    {t:%Y-%m-%d %H:%M}  持仓str={len(positions_str_s)} '
                  f'tail={len(positions_tail_s)} hdg={len(positions_hdg_s)}  '
                  f'现金={cash_ref[0]/1e4:.0f}万')

        t_date = t.normalize()
        try:
            ms = gb.get_group(t)
        except KeyError:
            continue

        cur_regime = _get_regime(t)
        rcfg = _regime_cfg(t)
        cur_period = t.to_period('M')
        daily_pnl_s.setdefault(t_date, 0.0)
        min_pnl = 0.0

        spot_now = (float(ms['index_close'].dropna().iloc[0])
                    if HAS_INDEX_CLOSE and ms['index_close'].notna().any() else 0.0)
        iv_atm_now = (float(ms[ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]['iv'].median())
                      if ms['kf'].between(KS_LO, KS_HI).any() else 0.0)

        # ── A. 扫描双卖持仓：标记退出 ──────────────────────────
        for pk, pos in list(positions_str_s.items()):
            K_call, K_put, del_m0 = pk
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

            if _is_force_close(t, del_m0_norm):
                force_str_pending.add(pk); continue

            hold_min = (t - pos['open_time']).total_seconds() / 60
            if hold_min >= STRANGLE_MAX_HOLD_MIN:
                maxhold_str_pending.add(pk); continue

            # 改进⑧：IV飙升退出
            if iv_atm_now > 0:
                open_iv = pos.get('open_iv_atm', 0.0)
                if open_iv > 0 and iv_atm_now / open_iv > IV_SPIKE_MULT:
                    ivspike_str_pending.add(pk); continue

            # 改进③：月度状态决定止盈目标
            cur_profit_target = (
                STRANGLE_PROFIT_TARGET_POST
                if monthly_state.get(cur_period, 'normal') == 'profit_taken'
                else STRANGLE_PROFIT_TARGET
            )

            curr_c = _get_mid(ms, 'C', K_call, del_m0)
            curr_p = _get_mid(ms, 'P', K_put,  del_m0)
            if not (np.isnan(curr_c) or np.isnan(curr_p)):
                curr_val = (curr_c + curr_p) * CONTRACT_MULT * pos['lots']
                open_val = pos['open_premium']
                if open_val > 0:
                    pnl_ratio = (open_val - curr_val) / open_val
                    if hold_min >= STRANGLE_MIN_HOLD_MIN and pnl_ratio >= cur_profit_target:
                        profit_str_pending.add(pk); continue
                    if pnl_ratio <= -STRANGLE_STOP_LOSS:
                        stop_str_pending.add(pk); continue

            if TG_ENABLED and spot_now > 0 and iv_atm_now > 0:
                tg = _tg_strangle(t, K_call, K_put, del_m0, spot_now, iv_atm_now)
                if not np.isnan(tg) and tg < EXIT_TG_SELL:
                    tg_str_pending.add(pk); continue

        # ── A2. 扫描对冲腿 ──────────────────────────────────────
        net_delta_now = _net_portfolio_delta(t, positions_str_s, positions_tail_s, positions_hdg_s)
        if abs(net_delta_now) < DELTA_HEDGE_EXIT_THR:
            for pk in list(positions_hdg_s.keys()):
                force_hdg_pending.add(pk)
        elif len(positions_hdg_s) > DELTA_HEDGE_MAX_POS:
            oldest_pk = min(positions_hdg_s.keys(),
                            key=lambda p: positions_hdg_s[p]['open_time'])
            force_hdg_pending.add(oldest_pk)

        # ── A3. 扫描尾部Put：改进②用M1到期日强平窗口判断 ───────
        for pk, pos in list(positions_tail_s.items()):
            K, del_m0 = pk
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)
            if _is_force_close(t, del_m0_norm):
                force_tail_pending.add(pk)

        # ── B. 执行平仓 ─────────────────────────────────────────
        exit_sets = [
            (force_str_pending,   'force_close',    'force_exit'),
            (stop_str_pending,    'stop_loss',       'stop_exit'),
            (ivspike_str_pending, 'iv_spike',        'ivspike_exit'),
            (tg_str_pending,      'tg_deteriorate',  'tg_exit'),
            (maxhold_str_pending, 'max_hold',        'maxhold_exit'),
            (profit_str_pending,  'profit_target',   'profit_exit'),
        ]
        for pk_set, reason, stat_key in exit_sets:
            for pk in list(pk_set):
                pos = positions_str_s.get(pk)
                if pos is None:
                    pk_set.discard(pk); continue
                K_call, K_put, del_m0 = pk
                px_c, _ = _exec_buy(ms, 'C', K_call, del_m0)
                px_p, _ = _exec_buy(ms, 'P', K_put,  del_m0)
                if px_c is None or px_p is None:
                    continue
                rec, net = _make_record_strangle(
                    pos, t, pk, px_c, px_p, reason, sigma, cur_regime, pos['open_premium'])
                closed_s.append(rec)
                cash_ref[0] += pos['capital_used'] + net
                cap_ref[0]  -= pos['capital_used']
                min_pnl += net
                del positions_str_s[pk]
                pk_set.discard(pk)
                stats[sigma][stat_key] += 1

        for pk in list(force_tail_pending):
            pos = positions_tail_s.get(pk)
            if pos is None:
                continue
            K, del_m0 = pk
            px, _ = _exec_sell(ms, 'P', K, del_m0)
            if px is None:
                continue
            rec, net = _make_record_tail(pos, t, pk, px, 'force_close', cur_regime)
            closed_s.append(rec)
            cash_ref[0] += pos['capital_used'] + net
            cap_ref[0]  -= pos['capital_used']
            min_pnl += net
            del positions_tail_s[pk]
        force_tail_pending.clear()

        for pk in list(force_hdg_pending):
            pos = positions_hdg_s.get(pk)
            if pos is None:
                continue
            cp, K, del_m0 = pk
            px, _ = (_exec_sell(ms, cp, K, del_m0) if pos['direction'] == 'hedge_buy'
                     else _exec_buy(ms, cp, K, del_m0))
            if px is None:
                continue
            rec, net = _make_record_hedge(pos, t, pk, px, 'delta_neutral', cur_regime)
            closed_s.append(rec)
            cash_ref[0] += pos['capital_used'] + net
            cap_ref[0]  -= pos['capital_used']
            min_pnl += net
            del positions_hdg_s[pk]
        force_hdg_pending.clear()

        # ── C. Delta对冲（改进④：频率1分钟，阈值0.5）───────────
        hedge_counter[sigma] += 1
        if (DELTA_HEDGE_ENABLED and HAS_DELTA
                and hedge_counter[sigma] % DELTA_HEDGE_INTERVAL == 0
                and len(positions_hdg_s) < DELTA_HEDGE_MAX_POS):
            net_delta = _net_portfolio_delta(t, positions_str_s, positions_tail_s, positions_hdg_s)
            if abs(net_delta) > DELTA_HEDGE_THRESHOLD:
                need_buy = (net_delta > 0)
                hedge_cp = 'P' if need_buy else 'C'
                cands = ms[
                    (ms['exp_slot'] == 1) & (ms['call_put'] == hedge_cp)
                    & ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()
                ]
                if not cands.empty:
                    h_row = cands.sort_values(by='kf', key=lambda x: abs(x - 1.0)).iloc[0]
                    h_K   = int(h_row['strike_price'])
                    h_del = h_row['delivery_date']
                    h_pk  = (hedge_cp, h_K, h_del)
                    h_delta = abs(delta_lk.get((t, hedge_cp, h_K, h_del), 0.5))
                    need_lots = max(1, min(DELTA_HEDGE_MAX_LOTS,
                                          int(abs(net_delta) / max(h_delta, 0.1))))
                    h_px, _ = (_exec_buy(ms, hedge_cp, h_K, h_del) if need_buy
                               else _exec_sell(ms, hedge_cp, h_K, h_del))
                    h_dir = 'hedge_buy' if need_buy else 'hedge_sell'
                    if h_px and h_px > 0 and h_pk not in positions_hdg_s:
                        h_cap = _capital_hedge(h_px) * need_lots
                        if cash_ref[0] >= h_cap:
                            positions_hdg_s[h_pk] = {
                                'open_time': t, 'direction': h_dir,
                                'open_px': h_px, 'lots': need_lots,
                                'capital_used': h_cap,
                            }
                            cash_ref[0] -= h_cap
                            cap_ref[0]  += h_cap
                            stats[sigma]['hdg_open'] += 1

        # ── D. 更新月度P&L & 检查月度状态（改进③）─────────────
        monthly_pnl[cur_period] = monthly_pnl.get(cur_period, 0.0) + min_pnl
        daily_pnl_s[t_date] = daily_pnl_s.get(t_date, 0.0) + min_pnl
        daily_cap_all[sigma][t_date] = cap_ref[0]

        cur_monthly = monthly_pnl.get(cur_period, 0.0)
        if monthly_state.get(cur_period, 'normal') == 'normal':
            if cur_monthly >= INITIAL_CAPITAL * MONTHLY_PROFIT_TARGET:
                monthly_state[cur_period] = 'profit_taken'
            elif cur_monthly <= -INITIAL_CAPITAL * MONTHLY_LOSS_LIMIT:
                monthly_state[cur_period] = 'loss_limited'

        # ── E. 冷却期 & 各项过滤 ────────────────────────────────
        while cooldown_q[sigma] and cooldown_q[sigma][0] <= t:
            cooldown_q[sigma].popleft()
        if cooldown_q[sigma]:
            continue

        # 月度暂停（改进③）
        if monthly_state.get(cur_period, 'normal') != 'normal':
            stats[sigma]['monthly_skip'] += 1
            continue

        # 趋势过滤（改进⑦）
        if _is_trending(t):
            if t > trend_cooldown[sigma]:
                trend_cooldown[sigma] = t + pd.Timedelta(minutes=TREND_COOLDOWN_MIN)
            stats[sigma]['trend_skip'] += 1
            continue
        if t <= trend_cooldown[sigma]:
            stats[sigma]['trend_skip'] += 1
            continue

        # ── E2. 信号检查 ─────────────────────────────────────────
        sig_c = signal_lk.get((t, 'C'))
        sig_p = signal_lk.get((t, 'P'))
        if sig_c is None and sig_p is None:
            continue

        eff_win_mult = rcfg['win_mult']
        eff_sigma    = sigma * rcfg['sigma_mult']

        z_c = _get_z(sig_c, eff_win_mult) if sig_c else float('nan')
        z_p = _get_z(sig_p, eff_win_mult) if sig_p else float('nan')
        z_vals = [v for v in [z_c, z_p] if not np.isnan(v)]
        if not z_vals:
            continue
        z_avg = float(np.mean(z_vals))
        if z_avg < eff_sigma:
            continue

        # 改进⑥：IV百分位过滤
        pct_c = sig_c.get('pct_iv_m0', float('nan')) if sig_c else float('nan')
        pct_p = sig_p.get('pct_iv_m0', float('nan')) if sig_p else float('nan')
        pct_vals = [v for v in [pct_c, pct_p] if not np.isnan(v)]
        if pct_vals and float(np.mean(pct_vals)) < IV_PCT_MIN:
            stats[sigma]['ivpct_skip'] += 1
            continue

        # ── E3. 行权价选择（改进⑤：微OTM）──────────────────────
        c_lo, c_hi = STRANGLE_CALL_KF - STRANGLE_KF_TOL, STRANGLE_CALL_KF + STRANGLE_KF_TOL
        p_lo, p_hi = STRANGLE_PUT_KF  - STRANGLE_KF_TOL, STRANGLE_PUT_KF  + STRANGLE_KF_TOL

        ms_m0_c = ms[
            (ms['exp_slot'] == 1) & (ms['call_put'] == 'C')
            & ms['kf'].between(c_lo, c_hi)
            & ms['iv'].notna() & (ms['iv'] > 0)
        ]
        ms_m0_p = ms[
            (ms['exp_slot'] == 1) & (ms['call_put'] == 'P')
            & ms['kf'].between(p_lo, p_hi)
            & ms['iv'].notna() & (ms['iv'] > 0)
        ]
        # 退化保护：若微OTM无行权价则回退到ATM范围
        if ms_m0_c.empty:
            ms_m0_c = ms[(ms['exp_slot'] == 1) & (ms['call_put'] == 'C')
                         & ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]
        if ms_m0_p.empty:
            ms_m0_p = ms[(ms['exp_slot'] == 1) & (ms['call_put'] == 'P')
                         & ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]
        if ms_m0_c.empty or ms_m0_p.empty:
            continue

        best_c = ms_m0_c.sort_values(by='kf', key=lambda x: abs(x - STRANGLE_CALL_KF)).iloc[0]
        best_p = ms_m0_p.sort_values(by='kf', key=lambda x: abs(x - STRANGLE_PUT_KF)).iloc[0]
        K_call = int(best_c['strike_price'])
        K_put  = int(best_p['strike_price'])

        del_m0 = sorted(ms_m0_c['delivery_date'].unique())[0]
        del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

        if _days_to_expiry(t_date, del_m0_norm) < NO_OPEN_DAYS:
            continue
        if _is_force_close(t, del_m0_norm):
            continue

        # 成交量检查
        vol_c = prev_vol_lk.get((t_date, 'C', K_call, del_m0), 0)
        vol_p = prev_vol_lk.get((t_date, 'P', K_put,  del_m0), 0)
        if vol_c < MIN_VOLUME_M0 or vol_p < MIN_VOLUME_M0:
            continue

        # 改进⑩：同一到期日仓位上限
        expiry_count = sum(1 for (kc, kp, dm) in positions_str_s if dm == del_m0)
        if expiry_count >= MAX_STRANGLE_PER_EXPIRY:
            stats[sigma]['expiry_skip'] += 1
            continue

        pk = (K_call, K_put, del_m0)
        if pk in positions_str_s:
            continue

        # SVI验证
        lm_c = lm_lk.get((t, 'C', K_call, del_m0))
        lm_p = lm_lk.get((t, 'P', K_put,  del_m0))
        ssvi_active = False
        lot_mult = 1.0
        if SSVI_ENABLED and lm_c and lm_p:
            mult_c = _svi_lot_mult(t_date, del_m0, 'C', lm_c[0], lm_c[1])
            mult_p = _svi_lot_mult(t_date, del_m0, 'P', lm_p[0], lm_p[1])
            lot_mult = min(mult_c, mult_p)
            ssvi_active = True
            if lot_mult < 1.0:
                stats[sigma]['svi_half'] += 1

        px_sc, _ = _exec_sell(ms, 'C', K_call, del_m0)
        px_sp, _ = _exec_sell(ms, 'P', K_put,  del_m0)
        if px_sc is None or px_sp is None:
            continue

        cap_per_lot = _capital_strangle(px_sc, px_sp)
        lots = max(1, int(_calc_lots(cap_per_lot, cash_ref[0]) * lot_mult))
        cap_need = cap_per_lot * lots

        # 改进⑨：HIGH体制下用降低后的上限
        max_cap = _max_cap_deployed(cur_regime)
        if cap_ref[0] + cap_need > max_cap:
            stats[sigma]['cap_skip'] += 1
            continue
        if cash_ref[0] < cap_need:
            stats[sigma]['cap_skip'] += 1
            continue

        open_premium = (px_sc + px_sp) * CONTRACT_MULT * lots
        open_tg = _tg_strangle(t, K_call, K_put, del_m0, spot_now, iv_atm_now)

        positions_str_s[pk] = {
            'open_time': t, 'lots': lots,
            'open_px_call': px_sc, 'open_px_put': px_sp,
            'open_premium': open_premium,
            'z_open': z_avg, 'regime_open': cur_regime,
            'ssvi_active': ssvi_active,
            'open_tg': open_tg,
            'open_iv_atm': iv_atm_now,   # 改进⑧：记录开仓时ATM IV
            'capital_used': cap_need,
        }
        cash_ref[0] -= cap_need
        cap_ref[0]  += cap_need
        stats[sigma]['str_open'] += 1
        cooldown_q[sigma].append(t + pd.Timedelta(minutes=COOLDOWN_MIN))

        # ── F. 尾部Put管理（改进①②：3%虚值，M1到期日）────────
        if TAIL_ENABLED and len(positions_str_s) >= TAIL_MIN_STRANGLES:
            target_tail  = max(1, len(positions_str_s) // TAIL_STRANGLES_PER_PUT)
            current_tail = len(positions_tail_s)
            if current_tail < target_tail and spot_now > 0:
                target_strike = spot_now * TAIL_PUT_MONEYNESS
                lo_mn = TAIL_PUT_MONEYNESS - TAIL_MONEYNESS_TOL
                hi_mn = TAIL_PUT_MONEYNESS + TAIL_MONEYNESS_TOL
                # 改进②：从 M1（exp_slot=2）选行权价
                tail_cands = ms[
                    (ms['exp_slot'] == 2) & (ms['call_put'] == 'P')
                    & (ms['kf'] >= lo_mn) & (ms['kf'] <= hi_mn)
                    & ms['iv'].notna() & (ms['iv'] > 0)
                ].copy()
                if not tail_cands.empty:
                    tail_cands['dist'] = (tail_cands['strike_price'] - target_strike).abs()
                    t_row = tail_cands.sort_values('dist').iloc[0]
                    t_K   = int(t_row['strike_price'])
                    t_del = t_row['delivery_date']
                    t_del_norm = pd.Timestamp(t_del.year, t_del.month, t_del.day)
                    t_pk = (t_K, t_del)
                    if (t_pk not in positions_tail_s
                            and _days_to_expiry(t_date, t_del_norm) >= NO_OPEN_DAYS
                            and not _is_force_close(t, t_del_norm)):
                        t_px, _ = _exec_buy(ms, 'P', t_K, t_del)
                        if t_px and t_px > 0:
                            t_cap = _capital_tail(t_px)
                            if cash_ref[0] >= t_cap:
                                positions_tail_s[t_pk] = {
                                    'open_time': t, 'lots': 1,
                                    'open_px': t_px, 'capital_used': t_cap,
                                    'regime_open': cur_regime,
                                }
                                cash_ref[0] -= t_cap
                                cap_ref[0]  += t_cap
                                stats[sigma]['tail_open'] += 1

    # 期末强平
    ms_last = gb.get_group(all_minutes[-1]) if all_minutes[-1] in gb.groups else None
    if ms_last is not None:
        for pk, pos in list(positions_str_s.items()):
            K_call, K_put, del_m0 = pk
            px_c, _ = _exec_buy(ms_last, 'C', K_call, del_m0)
            px_p, _ = _exec_buy(ms_last, 'P', K_put,  del_m0)
            if px_c is None or px_p is None:
                continue
            rec, net = _make_record_strangle(
                pos, all_minutes[-1], pk, px_c, px_p, 'end_of_data',
                sigma, 'MID', pos['open_premium'])
            closed_s.append(rec)
        for pk, pos in list(positions_tail_s.items()):
            K, del_m0 = pk
            px, _ = _exec_sell(ms_last, 'P', K, del_m0)
            if px is None:
                continue
            rec, net = _make_record_tail(pos, all_minutes[-1], pk, px, 'end_of_data', 'MID')
            closed_s.append(rec)

    available_cash[sigma] = cash_ref[0]
    capital_used[sigma]   = cap_ref[0]
    print(f'  σ={sigma} 完成：{len(closed_s)}笔  '
          f'净利={sum(r["pnl_net"] for r in closed_s):,.0f}  '
          f'双卖={stats[sigma]["str_open"]} 尾部={stats[sigma]["tail_open"]} '
          f'对冲={stats[sigma]["hdg_open"]}  '
          f'止盈={stats[sigma]["profit_exit"]} 止损={stats[sigma]["stop_exit"]} '
          f'IV飙={stats[sigma]["ivspike_exit"]} TG={stats[sigma]["tg_exit"]}  '
          f'月控={stats[sigma]["monthly_skip"]//240} 趋势={stats[sigma]["trend_skip"]//240} '
          f'IV分位={stats[sigma]["ivpct_skip"]} 到期分散={stats[sigma]["expiry_skip"]}')


# ══════════════════════════════════════════════════════════════
#  8. 整理输出
# ══════════════════════════════════════════════════════════════
print('[8/9] 整理结果...')

all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}
summary_rows   = []

for sigma in ENTRY_SIGMA_LIST:
    if not closed_trades[sigma]:
        continue
    df_t = pd.DataFrame(closed_trades[sigma])
    df_t['close_time'] = pd.to_datetime(df_t['close_time'])
    df_t['open_time']  = pd.to_datetime(df_t['open_time'])
    df_t = df_t.sort_values('close_time').reset_index(drop=True)
    all_trades_dfs[sigma] = df_t

    pnl_ts = pd.Series(
        {t: v for t, v in daily_pnl_all[sigma].items()}, dtype=float
    ).sort_index()
    cap_ts = pd.Series(
        {t: v for t, v in daily_cap_all[sigma].items()}, dtype=float
    ).sort_index()

    cum_pnl  = pnl_ts.cumsum()
    roll_max = cum_pnl.cummax()
    drawdown = cum_pnl - roll_max
    max_dd   = drawdown.min()

    total_pnl = df_t['pnl_net'].sum()
    n_days = max((df_t['close_time'].max() - df_t['open_time'].min()).days, 1)
    ann_ret = total_pnl / INITIAL_CAPITAL / n_days * 365
    sharpe  = (pnl_ts.mean() / pnl_ts.std() * np.sqrt(252)) if pnl_ts.std() > 0 else 0.0
    win_rate = (df_t['pnl_net'] > 0).mean()

    by_type = df_t.groupby('strat_type')['pnl_net'].agg(['sum', 'count', 'mean'])
    def _bt(t_): return by_type.loc[t_, 'sum'] if t_ in by_type.index else 0

    summary_rows.append({
        'sigma': sigma,
        'n_trades': len(df_t),
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'sharpe': sharpe,
        'ann_ret': ann_ret * 100,
        'max_drawdown': max_dd,
        'str_pnl':  _bt('strangle'),
        'tail_pnl': _bt('tail_put'),
        'hdg_pnl':  _bt('hedge'),
        'profit_exits':   stats[sigma]['profit_exit'],
        'stop_exits':     stats[sigma]['stop_exit'],
        'ivspike_exits':  stats[sigma]['ivspike_exit'],
        'tg_exits':       stats[sigma]['tg_exit'],
        'monthly_skips':  stats[sigma]['monthly_skip'],
        'trend_skips':    stats[sigma]['trend_skip'],
        'expiry_skips':   stats[sigma]['expiry_skip'],
        'ivpct_skips':    stats[sigma]['ivpct_skip'],
        'svi_halves':     stats[sigma]['svi_half'],
    })
    all_pnl_ts[sigma] = (pnl_ts, cum_pnl, drawdown, roll_max)
    all_cap_ts[sigma] = cap_ts

    df_t.to_csv(_out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig')
    print(f'  σ={sigma}: 净利={total_pnl:+,.0f}  胜率={win_rate:.1%}  '
          f'年化={ann_ret*100:.1f}%  Sharpe={sharpe:.3f}  最大回撤={max_dd:,.0f}  '
          f'双卖={_bt("strangle"):+,.0f}  '
          f'尾部Put={_bt("tail_put"):+,.0f}  '
          f'对冲={_bt("hedge"):+,.0f}')

if all_trades_dfs:
    pd.concat(all_trades_dfs.values()).to_csv(_out('trades_all.csv'), index=False, encoding='utf-8-sig')
if summary_rows:
    pd.DataFrame(summary_rows).to_csv(_out('summary.csv'), index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
#  9. 图表输出
# ══════════════════════════════════════════════════════════════
print('[9/9] 生成图表...')

C_GREEN, C_RED, C_DARK, C_GRAY = '#16a34a', '#dc2626', '#111827', '#6b7280'

n_panels = 4 + (1 if vov_series is not None else 0)
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                          facecolor='#f8f9fa', sharex=True)
fig1.suptitle(f'Backtest 5.1 | 微OTM双卖 + 3%虚值Tail(M1) + 月度控制 + 实时Delta | {RUN_TS}',
              fontsize=10, fontweight='bold', y=1.01)

ax_eq = axes[0]; ax_eq.set_facecolor('#fdfdfd')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    _, cum_pnl, _, _ = all_pnl_ts[sigma]
    ax_eq.plot(cum_pnl.index, cum_pnl.values / 1e4, lw=1.8,
               color=SIGMA_COLORS.get(sigma, 'gray'), label=f'σ={sigma}')
ax_eq.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
ax_eq.set_ylabel('累积盈亏（万元）')
ax_eq.legend(fontsize=9)
ax_eq.grid(True, alpha=0.2, ls='--')
ax_eq.set_title('(a) 累积净值曲线', fontsize=9)

ref_sigma = ENTRY_SIGMA_LIST[0]

ax_dd = axes[1]; ax_dd.set_facecolor('#fdfdfd')
if ref_sigma in all_pnl_ts:
    _, _, drawdown, _ = all_pnl_ts[ref_sigma]
    ax_dd.fill_between(drawdown.index, drawdown.values / 1e4, 0, color=C_RED, alpha=0.4)
    ax_dd.plot(drawdown.index, drawdown.values / 1e4, color=C_RED, lw=0.8)
ax_dd.set_ylabel('回撤（万元）')
ax_dd.set_title(f'(b) 回撤（σ={ref_sigma}）', fontsize=9)
ax_dd.grid(True, alpha=0.2, ls='--')

ax_mo = axes[2]; ax_mo.set_facecolor('#fdfdfd')
if ref_sigma in all_pnl_ts:
    mo_pnl = all_pnl_ts[ref_sigma][0].resample('ME').sum()
    ax_mo.bar(mo_pnl.index, mo_pnl.values / 1e4,
              color=[C_GREEN if v >= 0 else C_RED for v in mo_pnl.values], alpha=0.7, width=20)
    ax_mo.axhline(0, color='black', lw=0.8, ls='--')
ax_mo.set_ylabel('月度P&L（万元）')
ax_mo.set_title('(c) 月度P&L', fontsize=9)
ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[3]; ax_cap.set_facecolor('#fdfdfd')
if ref_sigma in all_cap_ts:
    cap = all_cap_ts[ref_sigma]
    ax_cap.fill_between(cap.index, cap.values / 1e4, 0, color='#2563eb', alpha=0.3)
    ax_cap.plot(cap.index, cap.values / 1e4, color='#2563eb', lw=1.0)
    ax_cap.axhline(MAX_CAPITAL_DEPLOYED / 1e4, color='red', lw=0.8, ls=':',
                   label=f'正常上限{MAX_CAPITAL_DEPLOYED/1e4:.0f}万')
    ax_cap.axhline(MAX_CAPITAL_DEPLOYED_HIGH / 1e4, color='orange', lw=0.8, ls=':',
                   label=f'HIGH上限{MAX_CAPITAL_DEPLOYED_HIGH/1e4:.0f}万')
    ax_cap.legend(fontsize=8)
ax_cap.set_ylabel('占用资金（万元）')
ax_cap.set_title('(d) 资金占用', fontsize=9)
ax_cap.grid(True, alpha=0.2, ls='--')

if vov_series is not None and n_panels > 4:
    ax_vov = axes[4]; ax_vov.set_facecolor('#fdfdfd')
    ax_vov.plot(vov_series.index, vov_series.values, color='#7c3aed', lw=0.8, alpha=0.7)
    ax_vov.axhline(vov_low_thr, color='#16a34a', lw=1.0, ls='--', alpha=0.8,
                   label=f'LOW≤{vov_low_thr:.4f}')
    ax_vov.axhline(vov_high_thr, color='#dc2626', lw=1.0, ls='--', alpha=0.8,
                   label=f'HIGH≥{vov_high_thr:.4f}')
    ax_vov.set_ylabel('Vol of Vol')
    ax_vov.legend(fontsize=8)
    ax_vov.set_title('(e) VoV Regime', fontsize=9)
    ax_vov.grid(True, alpha=0.2, ls='--')

for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
fig1.savefig(_out('pnl_overview.png'), bbox_inches='tight', dpi=150)
plt.close(fig1)

for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs:
        continue
    df_t = all_trades_dfs[sigma]
    _, cum_pnl, drawdown, _ = all_pnl_ts[sigma]
    r   = next((x for x in summary_rows if x['sigma'] == sigma), {})
    clr = SIGMA_COLORS.get(sigma, 'gray')

    fig2 = plt.figure(figsize=(20, 18)); fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.5, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    ax1 = fig2.add_subplot(gs[0, :]); ax1.set_facecolor('#fdfdfd')
    df_t['cum_pnl']  = df_t['pnl_net'].cumsum()
    df_t['trade_no'] = range(1, len(df_t) + 1)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] >= 0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] < 0, alpha=0.2, color=C_RED)
    ax1.plot(df_t['trade_no'], df_t['cum_pnl'], color=C_DARK, lw=2)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
    reason_markers = {
        'profit_target': 'o', 'stop_loss': 'X', 'force_close': '^',
        'tg_deteriorate': 's', 'max_hold': 'v', 'iv_spike': 'D',
        'end_of_data': 'x', 'delta_neutral': 'p',
    }
    type_colors = {'strangle': '#2563eb', 'tail_put': '#16a34a', 'hedge': '#f59e0b'}
    for _, row in df_t.iterrows():
        mc = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk = reason_markers.get(row['close_reason'], 'o')
        tc = type_colors.get(row['strat_type'], C_GRAY)
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc, marker=mk,
                    s=15, zorder=6, alpha=0.6, edgecolors=tc, linewidths=0.6)
    ax1.set_title(
        f'Backtest 5.1  σ={sigma} | '
        f'净利={r.get("total_pnl", 0):+,.0f}  胜率={r.get("win_rate", 0):.1%}  '
        f'年化={r.get("ann_ret", 0):.1f}%  Sharpe={r.get("sharpe", 0):.3f}\n'
        f'双卖={r.get("str_pnl", 0):+,.0f}  '
        f'尾部Put={r.get("tail_pnl", 0):+,.0f}  '
        f'对冲={r.get("hdg_pnl", 0):+,.0f}  '
        f'止盈={r.get("profit_exits", 0)} 止损={r.get("stop_exits", 0)} '
        f'IV飙={r.get("ivspike_exits", 0)} TG={r.get("tg_exits", 0)}',
        fontsize=8, fontweight='bold')
    ax1.set_xlabel('交易笔序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[
        mpatches.Patch(color='#2563eb', alpha=0.7, label='双卖'),
        mpatches.Patch(color='#16a34a', alpha=0.7, label='尾部Put'),
        mpatches.Patch(color='#f59e0b', alpha=0.7, label='对冲'),
    ], fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.2, ls='--')

    str_trades = df_t[df_t['strat_type'] == 'strangle']

    ax2 = fig2.add_subplot(gs[1, 0]); ax2.set_facecolor('#fdfdfd')
    if not str_trades.empty:
        ax2.hist(str_trades['hold_minutes'].clip(upper=25000), bins=40,
                 color=clr, alpha=0.7, edgecolor='white')
    ax2.set_title('双卖持仓时间分布', fontsize=9)
    ax2.set_xlabel('分钟'); ax2.grid(True, alpha=0.2, ls='--')

    ax3 = fig2.add_subplot(gs[1, 1]); ax3.set_facecolor('#fdfdfd')
    if not str_trades.empty:
        ax3.hist(str_trades['pnl_net'], bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax3.axvline(0, color='black', lw=1.2, ls='--')
    ax3.set_title('双卖单笔净P&L分布', fontsize=9)
    ax3.set_xlabel('元'); ax3.grid(True, alpha=0.2, ls='--')

    ax4 = fig2.add_subplot(gs[1, 2]); ax4.set_facecolor('#fdfdfd')
    if not str_trades.empty:
        reason_pnl = str_trades.groupby('close_reason')['pnl_net'].mean().sort_values()
        reason_cnt = str_trades['close_reason'].value_counts()
        ax4.barh(range(len(reason_pnl)), reason_pnl.values / 1e4,
                 color=[C_GREEN if v >= 0 else C_RED for v in reason_pnl.values], alpha=0.7)
        ax4.set_yticks(range(len(reason_pnl)))
        ax4.set_yticklabels([f'{k}(n={reason_cnt.get(k, 0)})' for k in reason_pnl.index],
                            fontsize=8)
        ax4.axvline(0, color='black', lw=1.0, ls='--')
    ax4.set_title('出场原因 × 平均P&L（万元）', fontsize=9)
    ax4.grid(True, alpha=0.2, ls='--')

    ax5 = fig2.add_subplot(gs[2, 0]); ax5.set_facecolor('#fdfdfd')
    if not str_trades.empty and 'open_tg' in str_trades.columns:
        valid = str_trades[str_trades['open_tg'].notna()
                           & (str_trades['open_tg'] > 0) & (str_trades['open_tg'] < 5)]
        if not valid.empty:
            ax5.scatter(valid['open_tg'], valid['pnl_net'],
                        c=[C_GREEN if v > 0 else C_RED for v in valid['pnl_net']],
                        s=12, alpha=0.5)
            ax5.axhline(0, color='gray', lw=0.8, ls='--')
            ax5.axvline(1.0, color='orange', lw=1.0, ls=':', label='BS均衡TG=1')
            ax5.axvline(EXIT_TG_SELL, color='red', lw=1.0, ls=':',
                        label=f'退出阈值={EXIT_TG_SELL}')
            ax5.legend(fontsize=7)
    ax5.set_title('TG vs 净P&L', fontsize=9)
    ax5.set_xlabel('TG'); ax5.set_ylabel('净P&L（元）')
    ax5.grid(True, alpha=0.2, ls='--')

    ax6 = fig2.add_subplot(gs[2, 1]); ax6.set_facecolor('#fdfdfd')
    if not str_trades.empty:
        for regime, rc in [('LOW', '#16a34a'), ('MID', '#2563eb'), ('HIGH', '#dc2626')]:
            sub = str_trades[str_trades['regime_at_open'] == regime]['pnl_net']
            if not sub.empty:
                ax6.hist(sub, bins=25, color=rc, alpha=0.6, edgecolor='white', label=regime)
    ax6.axvline(0, color='black', lw=1.2, ls='--')
    ax6.set_title('按Regime P&L分布', fontsize=9)
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.2, ls='--')

    ax7 = fig2.add_subplot(gs[2, 2]); ax7.set_facecolor('#fdfdfd')
    mo = df_t.set_index('close_time').resample('ME')['pnl_net'].sum()
    ax7.bar(range(len(mo)), mo.values / 1e4,
            color=[C_GREEN if v >= 0 else C_RED for v in mo.values], alpha=0.7)
    ax7.axhline(0, color='black', lw=0.8, ls='--')
    ax7.set_xticks(range(len(mo)))
    ax7.set_xticklabels([str(p)[:7] for p in mo.index], rotation=90, fontsize=6)
    ax7.set_title('月度P&L（万元）', fontsize=9)
    ax7.grid(True, alpha=0.2, ls='--')

    plt.suptitle(
        f'Backtest 5.1  σ={sigma}  '
        f'{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}',
        fontsize=10, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), bbox_inches='tight', dpi=150)
    plt.close(fig2)

print(f'\n[完成] 所有结果已输出到：{OUT_DIR}')
print('\n=== 汇总 ===')
for r in summary_rows:
    print(f"  σ={r['sigma']}: "
          f"净利={r['total_pnl']:+,.0f}  年化={r['ann_ret']:.1f}%  "
          f"Sharpe={r['sharpe']:.3f}  回撤={r['max_drawdown']:,.0f}  "
          f"双卖={r['str_pnl']:+,.0f}  尾部={r['tail_pnl']:+,.0f}  "
          f"对冲={r['hdg_pnl']:+,.0f}")
