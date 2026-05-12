#!/usr/bin/env python3
"""
Backtest 5.0 — 复刻因诺期权波动率套利策略
================================================================
目标：在主动穿越买卖价差（高摩擦）环境下，复刻因诺净值曲线形态。

【相对4.1的核心改动】

① 执行层
    买入 → ask1（直接穿越，无tick假设）
    卖出 → bid1（直接穿越，无tick假设）
    摩擦成本真实反映市价单撮合代价

② 信号窗口（恢复4.4意图，修正错误用法）
    HIGH体制 → 滚动窗口 × win_mult（缩短，信号更敏感）
    注：4.4用win_mult压缩窗口本意合理，但被当成仓位参数使用错误
    正确用法：仅影响z-score计算窗口，不影响手数

③ 仓位：资本量化（不固定手数）
    lots = floor(available_cash × LOT_CAPITAL_FRACTION / capital_per_lot)
    总占用资金上限 MAX_CAPITAL_DEPLOYED = 200万

④ 双卖模式（短跨式，straddle_sell）
    HIGH体制 + sell信号强度 ≥ STRADDLE_MIN_Z 时开启
    卖出近月M0 Call + 卖出近月M0 Put（同行权价，无远月对冲腿）
    Delta ≈ 0（ATM对称），Theta++，Gamma-- > 日历价差
    高摩擦下比日历更厚的theta收入，因诺主要收益来源之一

⑤ Delta对冲（纯期权，因诺无期货约束）
    每DELTA_HEDGE_INTERVAL分钟计算组合净Delta
    |净Delta| > DELTA_HEDGE_THRESHOLD时，用单腿期权再平衡
    对冲腿标记为hedge类型，Delta回归时自动平仓

⑥ TG比率（修正单位后重新启用）
    原4.4问题：theta(元/日) ÷ gamma(delta/点) 单位不匹配
    修正公式：
      theta_yuan = |theta_1d| × CONTRACT_MULT    [元/日]
      gamma_pnl  = 0.5 × |gamma| × (iv_ann/√252 × S)² × CONTRACT_MULT  [元/日]
      TG_corrected = theta_yuan / gamma_pnl
    BS均衡时TG_corrected ≈ 1.0
    卖方策略：TG>1好（theta补偿gamma），TG降至<EXIT_TG_SELL时退出

⑦ SVI曲面双重验证（保留4.1精妙设计）
    time-axis信号（IV ratio z-score）× strike-axis信号（SVI残差）正交确认
    双向确认 → 满仓；单向确认/SVI不可用 → 半仓（SSVI_HALF_LOT_MULT）

【不使用】
    VRP绝对值过滤（4.3x已证无效）
    win_mult作为仓位控制（错误用法）

【其余设计与4.1保持一致】
    IV ratio均值回归信号、EXIT_ZSCORE、ATM约束、流动性过滤、
    force_close、delta_drift、theta_expire出场逻辑全部沿用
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
from scipy.stats import norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数配置区
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN      = 1200      # 基础滚动窗口（分钟），约5交易日
MIN_PERIODS      = 1200      # 窗口必须完整才触发
ENTRY_SIGMA_LIST = [1.5, 2.0, 2.5]
EXIT_ZSCORE      = 0.3

# ── ATM筛选 ───────────────────────────────────────────────────
KS_LO = 0.97
KS_HI = 1.03

# ── 执行（直接穿越买卖价差）────────────────────────────────────
# v5.0: 买用ask1，卖用bid1，不假设tick优化
TICK_SIZE     = 0.2
CONTRACT_MULT = 100

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0    = 1000
NO_OPEN_DAYS     = 7
FORCE_CLOSE_DAYS = 3
FORCE_CLOSE_HOUR = 14
FORCE_CLOSE_MIN  = 1

# ── 资金管理（v5.0: 资本量化，非固定手数）──────────────────────
INITIAL_CAPITAL      = 2_000_000
MAX_CAPITAL_DEPLOYED = 2_000_000  # 最高总占用资金
MARGIN_RATIO         = 0.5        # 卖出腿保证金比例
LOT_CAPITAL_FRACTION = 0.08       # 单笔最多占用总资金的8%
MAX_LOTS_PER_TRADE   = 5          # 单笔手数硬上限
COMMISSION_PER_LEG   = 15
COOLDOWN_MIN         = 30

# ── Delta约束 ─────────────────────────────────────────────────
DELTA_DIFF_MAX = 0.1             # 日历开仓时两腿delta差

# ── Theta持仓时限 ─────────────────────────────────────────────
THETA_MAX_HOLD_DIR     = 'buy_near'
THETA_MAX_HOLD_MINUTES = 7200

# ── 市场Regime (VoV) ─────────────────────────────────────────
REGIME_ENABLED      = True
REGIME_WINDOW       = 240
VOV_WINDOW          = 1200
REGIME_VOV_LOW_PCT  = 33.3
REGIME_VOV_HIGH_PCT = 66.6

REGIME_LOW = {
    'sigma_mult': 0.8,     # z-score阈值乘数（LOW体制信号稍弱，降低阈值）
    'win_mult':   1.0,     # 滚动窗口乘数
}
REGIME_MID = {
    'sigma_mult': 1.0,
    'win_mult':   1.0,
}
REGIME_HIGH = {
    'sigma_mult': 1.0,
    'win_mult':   0.5,     # v5.0: HIGH体制缩短窗口至50%，信号更敏感
    # buy_near方向z阈值在主循环中单独上调
}
HIGH_BUY_SIGMA_MULT  = 1.25   # HIGH体制buy_near信号阈值额外上调
HIGH_BUY_LOT_MULT    = 0.5    # HIGH体制buy_near手数减半

# ── SVI曲面验证 ───────────────────────────────────────────────
SSVI_ENABLED         = True
SSVI_MODE            = 'confirm'
SSVI_MIN_POINTS      = 6
SSVI_MAX_RMSE        = 0.05
SSVI_ALIGN_THRESHOLD = 0.0
SSVI_WIDE_LO         = 0.88
SSVI_WIDE_HI         = 1.12
SSVI_HALF_LOT_MULT   = 0.5    # SVI不对齐时手数乘数

# ── 双卖模式（straddle_sell）─────────────────────────────────
STRADDLE_ENABLED   = True
STRADDLE_MIN_Z     = 2.5      # 开双卖的最小|z-score|（比日历要求更强）
STRADDLE_REGIME    = ['HIGH'] # 仅在以下体制开双卖
STRADDLE_MARGIN_RATIO = 0.12  # 双卖保证金估算：(C+P)权利金 × 此比例 × 安全系数2

# ── Delta对冲（纯期权）──────────────────────────────────────
DELTA_HEDGE_ENABLED   = True
DELTA_HEDGE_THRESHOLD = 3.0    # 组合净Delta超过此值时触发对冲（Delta单位：合约delta）
DELTA_HEDGE_TARGET    = 0.5    # 对冲目标：净Delta降至此值以内
DELTA_HEDGE_INTERVAL  = 5      # 每N分钟检查一次Delta
DELTA_HEDGE_MAX_LOTS  = 2      # 单次对冲最大手数
DELTA_HEDGE_EXIT_THR  = 1.0    # 对冲腿退出：净Delta回到此值以内

# ── TG比率（修正单位后启用）──────────────────────────────────
TG_ENABLED        = True
TG_DAILY_VOL_WIN  = 60        # 用近N分钟IV估算日化波动率（σ_daily=IV/√252）
EXIT_TG_SELL      = 0.6       # sell_near: TG低于此值（gamma侵蚀>theta）→平仓
EXIT_TG_BUY       = 2.0       # buy_near:  TG高于此值（theta消耗>gamma收益）→平仓

# ══════════════════════════════════════════════════════════════
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

SIGMA_COLORS = {1.5: '#2563eb', 2.0: '#16a34a', 2.5: '#dc2626'}


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SVI核心函数（与4.1完全相同）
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
            a, b, rho, m, sigma = res.x
            if a + b * sigma * np.sqrt(1 - rho ** 2) < -1e-6:
                continue
            if res.fun < best_loss:
                best_loss = res.fun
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
HAS_F     = 'F' in df.columns and df['F'].notna().any() and (df['F'] > 0).any()
HAS_T_YEAR = 'T_year' in df.columns and df['T_year'].notna().any()

_kf = df['strike_price'] / df['F']
df['kf'] = _kf
df['log_moneyness'] = np.where(
    df['F'].notna() & (df['F'] > 0) & _kf.between(0.5, 2.0),
    np.log(_kf.clip(0.5, 2.0)), np.nan)
df['kf_in_wide'] = _kf.between(SSVI_WIDE_LO, SSVI_WIDE_HI)
del _kf

print(f'  Greeks: delta={HAS_DELTA} gamma={HAS_GAMMA} theta={HAS_THETA} vega={HAS_VEGA}')

# ══════════════════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号（多窗口：满足win_mult需要）
# ══════════════════════════════════════════════════════════════
print(f'[2/9] 构建 IV Ratio 信号序列（多窗口：{ROLLING_WIN}min × win_mults）...')

atm = df[df['kf'].between(KS_LO, KS_HI) & df['iv'].notna() & (df['iv'] > 0)].copy()
iv_grp = atm.groupby(['minute', 'call_put', 'exp_slot'])['iv'].median().reset_index().rename(columns={'iv': 'iv_med'})
iv_m0 = iv_grp[iv_grp['exp_slot'] == 1][['minute', 'call_put', 'iv_med']].rename(columns={'iv_med': 'iv_m0'})
iv_m1 = iv_grp[iv_grp['exp_slot'] == 2][['minute', 'call_put', 'iv_med']].rename(columns={'iv_med': 'iv_m1'})
sig_df = iv_m0.merge(iv_m1, on=['minute', 'call_put'], how='inner')
sig_df['iv_ratio'] = sig_df['iv_m1'] / sig_df['iv_m0'].replace(0, np.nan)
sig_df = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df = sig_df.sort_values(['call_put', 'minute']).reset_index(drop=True)

# 预计算多个窗口的 z-score，供不同体制选用
WIN_MULT_UNIQUE = sorted({1.0, REGIME_HIGH['win_mult']})
for cp in ['C', 'P']:
    mask = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    for wm in WIN_MULT_UNIQUE:
        eff_win = max(int(ROLLING_WIN * wm), 30)
        eff_min = max(int(MIN_PERIODS * wm), 20)
        col_mean = f'roll_mean_{wm}'
        col_std  = f'roll_std_{wm}'
        sig_df.loc[mask, col_mean] = shifted.rolling(eff_win, min_periods=eff_min).mean()
        sig_df.loc[mask, col_std]  = shifted.rolling(eff_win, min_periods=eff_min).std()

    # 基准窗口z-score（用于信号字典）
    sig_df.loc[mask, 'z_base'] = (
        (sig_df.loc[mask, 'iv_ratio'] - sig_df.loc[mask, f'roll_mean_1.0'])
        / sig_df.loc[mask, f'roll_std_1.0'].replace(0, np.nan)
    )
    # iv_m0 rolling percentile（供双卖触发检查）
    shifted_m0 = sig_df.loc[mask, 'iv_m0'].shift(1)
    rm0_mean = shifted_m0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS // 4).mean()
    rm0_std  = shifted_m0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS // 4).std()
    z_m0 = (sig_df.loc[mask, 'iv_m0'] - rm0_mean) / rm0_std.replace(0, np.nan)
    sig_df.loc[mask, 'pct_iv_m0'] = norm.cdf(z_m0.values) * 100

sig_df = sig_df.dropna(subset=['z_base']).copy()

# 信号查找表
# 注：itertuples() 的 namedtuple 不允许含点的属性名（如 roll_mean_0.5），
# 改用 to_dict('records') 遍历，dict key 无此限制。
signal_lk: dict[tuple, dict] = {}
for row_dict in sig_df.to_dict('records'):
    entry = {
        'iv_ratio': row_dict['iv_ratio'],
        'iv_m0': row_dict['iv_m0'],
        'iv_m1': row_dict['iv_m1'],
        'z_base': row_dict['z_base'],
        'pct_iv_m0': row_dict.get('pct_iv_m0', float('nan')),
    }
    for wm in WIN_MULT_UNIQUE:
        entry[f'roll_mean_{wm}'] = row_dict[f'roll_mean_{wm}']
        entry[f'roll_std_{wm}']  = row_dict[f'roll_std_{wm}']
    signal_lk[(row_dict['minute'], row_dict['call_put'])] = entry

print(f'  信号分钟 C:{sum(1 for k in signal_lk if k[1]=="C"):,}  P:{sum(1 for k in signal_lk if k[1]=="P"):,}')


def _get_z(sig: dict, win_mult: float) -> float:
    """根据win_mult取对应窗口z-score。"""
    rm = sig.get(f'roll_mean_{win_mult}', sig.get('roll_mean_1.0'))
    rs = sig.get(f'roll_std_{win_mult}', sig.get('roll_std_1.0'))
    if rm is None or rs is None or pd.isna(rm) or pd.isna(rs) or rs <= 0:
        return float('nan')
    return (sig['iv_ratio'] - rm) / rs


# ══════════════════════════════════════════════════════════════
#  2.5 SVI 曲面（与4.1完全相同）
# ══════════════════════════════════════════════════════════════
print('[2.5/9] 构建每日 SVI 曲面（前日数据→当日应用）...')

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
    if not d: return None
    e = d.get(expiry)
    if not e: return None
    return e.get(cp)


def _svi_residual(date, expiry, cp, iv_market, log_k):
    params = _get_svi_params(date, expiry, cp)
    if params is None: return float('nan')
    T = (expiry - date).days / 365.0
    if T <= 0: return float('nan')
    iv_svi = svi_predict_iv(params, log_k, T)
    if np.isnan(iv_svi) or iv_svi <= 0: return float('nan')
    return float(iv_market - iv_svi)


def _svi_alignment(direction, res_near, res_far):
    if np.isnan(res_near) or np.isnan(res_far): return float('nan')
    return float((res_near - res_far) / 2.0) if direction == 'sell_near' else float((res_far - res_near) / 2.0)


# ══════════════════════════════════════════════════════════════
#  3. Regime 预计算
# ══════════════════════════════════════════════════════════════
print('[3/9] 预计算 VoV Regime...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None
vov_low_thr = vov_high_thr = 0.0

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    idx_ts = df[df['exp_slot'] == 1].groupby('minute')['index_close'].first().sort_index()
    idx_ts = idx_ts[idx_ts > 0].dropna()
    log_ret = np.log(idx_ts / idx_ts.shift(1))
    realized = log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW // 4)).std() * np.sqrt(240)
    vov_raw = realized.rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW // 4)).std().dropna()
    vov_shifted = vov_raw.shift(1).dropna()
    vov_low_thr = float(vov_shifted.quantile(REGIME_VOV_LOW_PCT / 100))
    vov_high_thr = float(vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100))

    def _classify(v):
        if v <= vov_low_thr: return 'LOW'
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


# ══════════════════════════════════════════════════════════════
#  4. Greeks & Delta 查找表
# ══════════════════════════════════════════════════════════════
print('[4/9] 构建 Greeks 查找表...')

delta_lk: dict[tuple, float] = {}
gamma_lk: dict[tuple, float] = {}
theta_lk: dict[tuple, float] = {}
vega_lk:  dict[tuple, float] = {}
lm_lk:    dict[tuple, tuple] = {}   # → (iv, log_moneyness)

greeks_cols = [c for c in ['delta', 'gamma', 'theta_1d', 'vega'] if c in df.columns and df[c].notna().any()]
for row in df[['minute', 'call_put', 'strike_price', 'delivery_date'] + greeks_cols +
               (['iv', 'log_moneyness'] if 'log_moneyness' in df.columns else [])
               ].itertuples(index=False):
    key = (row.minute, row.call_put, int(row.strike_price), row.delivery_date)
    if HAS_DELTA and hasattr(row, 'delta') and pd.notna(row.delta):
        delta_lk[key] = float(row.delta)
    if HAS_GAMMA and hasattr(row, 'gamma') and pd.notna(row.gamma):
        gamma_lk[key] = float(row.gamma)
    if HAS_THETA and hasattr(row, 'theta_1d') and pd.notna(row.theta_1d):
        theta_lk[key] = float(row.theta_1d)
    if HAS_VEGA and hasattr(row, 'vega') and pd.notna(row.vega):
        vega_lk[key]  = float(row.vega)
    if SSVI_ENABLED and hasattr(row, 'iv') and hasattr(row, 'log_moneyness'):
        if pd.notna(row.iv) and pd.notna(row.log_moneyness) and row.iv > 0:
            lm_lk[key] = (float(row.iv), float(row.log_moneyness))

print(f'  delta={len(delta_lk):,} gamma={len(gamma_lk):,} theta={len(theta_lk):,}')


def _tg_corrected(t, cp, K, del_m0, del_m1, direction, spot: float, iv_ann: float) -> float:
    """
    修正单位后的 TG 比率。
    theta_yuan = |theta_net| × CONTRACT_MULT           [元/日]
    gamma_pnl  = 0.5 × |gamma_net| × (σ_d × S)² × CM [元/日]
    σ_d = iv_ann / √252
    返回 TG_corrected = theta_yuan / gamma_pnl，=1 为BS均衡
    """
    if not (HAS_GAMMA and HAS_THETA) or spot <= 0 or iv_ann <= 0:
        return float('nan')
    key_m0 = (t, cp, K, del_m0)
    key_m1 = (t, cp, K, del_m1) if del_m1 else None
    g_m0 = gamma_lk.get(key_m0, 0.0)
    g_m1 = gamma_lk.get(key_m1, 0.0) if key_m1 else 0.0
    th_m0 = theta_lk.get(key_m0, 0.0)
    th_m1 = theta_lk.get(key_m1, 0.0) if key_m1 else 0.0

    if direction == 'sell_near':
        net_gamma = g_m1 - g_m0        # 负（空近多远）
        net_theta = th_m1 - th_m0      # 正（空近收theta）
    elif direction == 'buy_near':
        net_gamma = g_m0 - g_m1        # 正
        net_theta = th_m0 - th_m1      # 负
    else:  # straddle_sell：仅近月
        net_gamma = -g_m0
        net_theta = -th_m0             # 空近收theta（theta_1d本身为负，取负得正）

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
#  6. 交易日计数 & 强平窗口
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
    """v5.0: 买入用 ask1 直接穿越"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    px = r.get('ask1') if isinstance(r, dict) else r['ask1']
    if pd.notna(px) and px > 0:
        return float(px), 0
    mid = r.get('mid_price') if isinstance(r, dict) else r['mid_price']
    return (float(mid), 0) if pd.notna(mid) and mid > 0 else (None, 0)


def _exec_sell(ms, cp, K, del_d):
    """v5.0: 卖出用 bid1 直接穿越"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    px = r.get('bid1') if isinstance(r, dict) else r['bid1']
    if pd.notna(px) and px > 0:
        return float(px), 0
    mid = r.get('mid_price') if isinstance(r, dict) else r['mid_price']
    return (float(mid), 0) if pd.notna(mid) and mid > 0 else (None, 0)


def _capital_calendar(direction, px_m0, px_m1):
    """日历价差资金占用"""
    pm0 = px_m0 * CONTRACT_MULT
    pm1 = px_m1 * CONTRACT_MULT
    return (pm0 * MARGIN_RATIO + pm1) if direction == 'sell_near' else (pm0 + pm1 * MARGIN_RATIO)


def _capital_straddle(px_call, px_put):
    """双卖资金占用：(C+P)权利金 × 保证金系数 × 安全系数2"""
    return (px_call + px_put) * CONTRACT_MULT * STRADDLE_MARGIN_RATIO * 2.0


def _capital_hedge(px):
    """对冲单腿资金占用（买入期权，全额权利金）"""
    return px * CONTRACT_MULT


def _calc_lots(capital_per_lot: float, available_cash: float) -> int:
    if capital_per_lot <= 0 or available_cash <= 0:
        return 0
    max_by_fraction = max(1, int(INITIAL_CAPITAL * LOT_CAPITAL_FRACTION / capital_per_lot))
    max_by_cash = int(available_cash / capital_per_lot)
    return min(max_by_fraction, max_by_cash, MAX_LOTS_PER_TRADE)


def _days_to_expiry(t_date, del_norm):
    return _days_cache.get((t_date, del_norm), 9999)


def _is_force_close(t, del_norm):
    fc_start = fc_window_start.get(del_norm)
    return fc_start is not None and t >= fc_start


def _is_theta_expired(pos, t):
    if THETA_MAX_HOLD_MINUTES is None: return False
    if THETA_MAX_HOLD_DIR and pos['direction'] != THETA_MAX_HOLD_DIR: return False
    return (t - pos['open_time']).total_seconds() / 60 >= THETA_MAX_HOLD_MINUTES


def _make_record_calendar(pos, close_time, pk, px_m0, px_m1, reason, sigma, regime):
    cp, K, del_m0, del_m1 = pk
    lots = pos['lots']
    if pos['direction'] == 'sell_near':
        pnl_m0 = pos['open_px_m0'] - px_m0
        pnl_m1 = px_m1 - pos['open_px_m1']
    else:
        pnl_m0 = px_m0 - pos['open_px_m0']
        pnl_m1 = pos['open_px_m1'] - px_m1
    gross = (pnl_m0 + pnl_m1) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 4 * lots
    net = gross - comm
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'calendar',
        'call_put': cp, 'K': K,
        'del_m0': del_m0.date(), 'del_m1': del_m1.date(),
        'direction': pos['direction'], 'lots': lots,
        'open_px_m0': round(pos['open_px_m0'], 4), 'open_px_m1': round(pos['open_px_m1'], 4),
        'close_px_m0': round(px_m0, 4), 'close_px_m1': round(px_m1, 4),
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason, 'z_at_open': round(pos.get('z_open', 0), 4),
        'hold_minutes': int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma': sigma, 'regime_at_open': pos.get('regime_open', 'MID'), 'regime_at_close': regime,
        'ssvi_residual_m0': round(pos.get('ssvi_residual_m0', float('nan')), 6),
        'ssvi_active': pos.get('ssvi_active', False),
        'open_tg': round(pos.get('open_tg', float('nan')), 4),
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


def _make_record_straddle(pos, close_time, pk, px_call, px_put, reason, sigma, regime):
    K, del_m0 = pk
    lots = pos['lots']
    pnl_call = pos['open_px_call'] - px_call
    pnl_put  = pos['open_px_put']  - px_put
    gross = (pnl_call + pnl_put) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 4 * lots  # open:2腿 + close:2腿
    net = gross - comm
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'straddle',
        'call_put': 'C+P', 'K': K,
        'del_m0': del_m0.date(), 'del_m1': None,
        'direction': 'straddle_sell', 'lots': lots,
        'open_px_m0': round((pos['open_px_call'] + pos['open_px_put']) / 2, 4), 'open_px_m1': 0.0,
        'close_px_m0': round((px_call + px_put) / 2, 4), 'close_px_m1': 0.0,
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason, 'z_at_open': round(pos.get('z_open', 0), 4),
        'hold_minutes': int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma': sigma, 'regime_at_open': pos.get('regime_open', 'HIGH'), 'regime_at_close': regime,
        'ssvi_residual_m0': round(pos.get('ssvi_residual_m0', float('nan')), 6),
        'ssvi_active': pos.get('ssvi_active', False),
        'open_tg': round(pos.get('open_tg', float('nan')), 4),
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


def _make_record_hedge(pos, close_time, pk, px_close, reason, regime):
    cp, K, del_m0 = pk
    lots = pos['lots']
    direction_sign = 1 if pos['direction'] == 'hedge_buy' else -1
    gross = direction_sign * (px_close - pos['open_px']) * CONTRACT_MULT * lots
    comm = COMMISSION_PER_LEG * 2 * lots
    net = gross - comm
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'close_date': close_time.normalize(),
        'strat_type': 'hedge',
        'call_put': cp, 'K': K,
        'del_m0': del_m0.date(), 'del_m1': None,
        'direction': pos['direction'], 'lots': lots,
        'open_px_m0': round(pos['open_px'], 4), 'open_px_m1': 0.0,
        'close_px_m0': round(px_close, 4), 'close_px_m1': 0.0,
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason, 'z_at_open': 0.0,
        'hold_minutes': int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma': 0.0, 'regime_at_open': regime, 'regime_at_close': regime,
        'ssvi_residual_m0': float('nan'), 'ssvi_active': False, 'open_tg': float('nan'),
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环（多σ并行）
# ══════════════════════════════════════════════════════════════
print(f'[7/9] 执行回测 σ={ENTRY_SIGMA_LIST}...')

# 状态变量
positions_cal   = {s: {} for s in ENTRY_SIGMA_LIST}   # 日历仓位
positions_str   = {s: {} for s in ENTRY_SIGMA_LIST}   # 双卖仓位
positions_hdg   = {s: {} for s in ENTRY_SIGMA_LIST}   # 对冲腿仓位
closed_trades   = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all   = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash  = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used    = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_q      = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_cap_all   = {s: {} for s in ENTRY_SIGMA_LIST}
hedge_counter   = {s: 0 for s in ENTRY_SIGMA_LIST}  # 分钟计数器用于对冲频率

# 统计计数
stats = {s: {k: 0 for k in [
    'cal_open', 'str_open', 'hdg_open',
    'regime_skip', 'delta_skip', 'cap_skip', 'svi_half',
    'tg_exit', 'delta_exit', 'zrev_exit', 'force_exit',
]} for s in ENTRY_SIGMA_LIST}


def _net_portfolio_delta(t, positions_cal_s, positions_str_s, positions_hdg_s) -> float:
    """计算组合净Delta（delta单位：一手合约delta值）"""
    net = 0.0
    for pk, pos in positions_cal_s.items():
        cp, K, del_m0, del_m1 = pk
        d_m0 = delta_lk.get((t, cp, K, del_m0), 0.0)
        d_m1 = delta_lk.get((t, cp, K, del_m1), 0.0)
        lots = pos['lots']
        if pos['direction'] == 'sell_near':
            net += (-d_m0 + d_m1) * lots
        else:
            net += (d_m0 - d_m1) * lots
    for pk, pos in positions_str_s.items():
        K, del_m0 = pk
        d_c = delta_lk.get((t, 'C', K, del_m0), 0.0)
        d_p = delta_lk.get((t, 'P', K, del_m0), 0.0)
        lots = pos['lots']
        net += (-d_c - d_p) * lots  # 空两腿
    for pk, pos in positions_hdg_s.items():
        cp, K, del_m0 = pk
        d = delta_lk.get((t, cp, K, del_m0), 0.0)
        lots = pos['lots']
        net += (d if pos['direction'] == 'hedge_buy' else -d) * lots
    return net


def _do_close_calendar(pk_set, reason, positions_cal_s, ms, t, sigma, cur_regime, closed, cash_ref, cap_ref):
    total_net = 0.0
    for pk in list(pk_set):
        pos = positions_cal_s.get(pk)
        if pos is None: continue
        cp, K, del_m0, del_m1 = pk
        if pos['direction'] == 'sell_near':
            px0, _ = _exec_buy(ms, cp, K, del_m0)
            px1, _ = _exec_sell(ms, cp, K, del_m1)
        else:
            px0, _ = _exec_sell(ms, cp, K, del_m0)
            px1, _ = _exec_buy(ms, cp, K, del_m1)
        if px0 is None or px1 is None: continue
        rec, net = _make_record_calendar(pos, t, pk, px0, px1, reason, sigma, cur_regime)
        closed.append(rec)
        cash_ref[0] += pos['capital_used'] + net
        cap_ref[0] -= pos['capital_used']
        del positions_cal_s[pk]
        total_net += net
    pk_set.clear()
    return total_net


for sigma in ENTRY_SIGMA_LIST:
    positions_cal_s = positions_cal[sigma]
    positions_str_s = positions_str[sigma]
    positions_hdg_s = positions_hdg[sigma]
    closed_s = closed_trades[sigma]
    daily_pnl_s = daily_pnl_all[sigma]
    cash_ref = [available_cash[sigma]]
    cap_ref  = [capital_used[sigma]]

    force_pending: set = set()
    zrev_pending:  set = set()
    delta_pending: set = set()
    tg_pending:    set = set()
    theta_pending: set = set()

    force_str_pending: set = set()
    zrev_str_pending:  set = set()
    delta_str_pending: set = set()

    force_hdg_pending: set = set()

    print(f'\n  σ={sigma} 开始回测...')
    n_progress = len(all_minutes)

    for mi, t in enumerate(all_minutes):
        if mi % 10000 == 0:
            print(f'    {t:%Y-%m-%d %H:%M}  持仓cal={len(positions_cal_s)} str={len(positions_str_s)} hdg={len(positions_hdg_s)}  现金={cash_ref[0]/1e4:.0f}万')

        t_date = t.normalize()
        try:
            ms = gb.get_group(t)
        except KeyError:
            continue

        cur_regime = _get_regime(t)
        rcfg = _regime_cfg(t)
        daily_pnl_s.setdefault(t_date, 0.0)
        min_pnl = 0.0

        # ── 获取当前spot & iv用于TG计算 ──
        spot_now = float(ms['index_close'].dropna().iloc[0]) if HAS_INDEX_CLOSE and ms['index_close'].notna().any() else 0.0
        iv_atm_now = float(ms[ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]['iv'].median()) if ms['kf'].between(KS_LO, KS_HI).any() else 0.0

        # ── A. 扫描现有日历持仓：判断退出 ──────────────────────
        for pk, pos in list(positions_cal_s.items()):
            cp, K, del_m0, del_m1 = pk
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

            if _is_force_close(t, del_m0_norm):
                force_pending.add(pk); continue

            if _is_theta_expired(pos, t):
                theta_pending.add(pk); continue

            sig_cur = signal_lk.get((t, cp))
            if sig_cur:
                z_cur = _get_z(sig_cur, rcfg['win_mult'])
                if not np.isnan(z_cur) and abs(z_cur) < EXIT_ZSCORE:
                    zrev_pending.add(pk); continue

            if HAS_DELTA:
                d_cur = delta_lk.get((t, cp, K, del_m0), None)
                d_open = pos.get('open_delta_m0')
                if d_cur is not None and d_open is not None and abs(d_cur - d_open) > 0.15:
                    delta_pending.add(pk); continue

            if TG_ENABLED and HAS_GAMMA and HAS_THETA and spot_now > 0 and iv_atm_now > 0:
                tg = _tg_corrected(t, cp, K, del_m0, del_m1, pos['direction'], spot_now, iv_atm_now)
                if not np.isnan(tg):
                    if pos['direction'] == 'sell_near' and tg < EXIT_TG_SELL:
                        tg_pending.add(pk); continue
                    if pos['direction'] == 'buy_near' and tg > EXIT_TG_BUY:
                        tg_pending.add(pk); continue

        # ── A2. 扫描双卖持仓 ──────────────────────────────────
        for pk, pos in list(positions_str_s.items()):
            K, del_m0 = pk
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)
            if _is_force_close(t, del_m0_norm):
                force_str_pending.add(pk); continue
            if HAS_DELTA:
                d_c = delta_lk.get((t, 'C', K, del_m0), 0.0)
                d_p = delta_lk.get((t, 'P', K, del_m0), 0.0)
                net_d = (-d_c - d_p) * pos['lots']
                if abs(net_d) > 0.3:
                    delta_str_pending.add(pk); continue

        # ── A3. 扫描对冲持仓 ──────────────────────────────────
        net_delta = _net_portfolio_delta(t, positions_cal_s, positions_str_s, positions_hdg_s)
        for pk in list(positions_hdg_s.keys()):
            if abs(net_delta) < DELTA_HEDGE_EXIT_THR:
                force_hdg_pending.add(pk)

        # ── B. 执行平仓 ────────────────────────────────────────
        for pk_set, reason in [
            (force_pending, 'force_close'),
            (zrev_pending, 'signal_revert'),
            (delta_pending, 'delta_drift'),
            (tg_pending, 'tg_deteriorate'),
            (theta_pending, 'theta_expire'),
        ]:
            for pk in list(pk_set):
                pos = positions_cal_s.get(pk)
                if pos is None: pk_set.discard(pk); continue
                cp, K, del_m0, del_m1 = pk
                if pos['direction'] == 'sell_near':
                    px0, _ = _exec_buy(ms, cp, K, del_m0)
                    px1, _ = _exec_sell(ms, cp, K, del_m1)
                else:
                    px0, _ = _exec_sell(ms, cp, K, del_m0)
                    px1, _ = _exec_buy(ms, cp, K, del_m1)
                if px0 is None or px1 is None: continue
                rec, net = _make_record_calendar(pos, t, pk, px0, px1, reason, sigma, cur_regime)
                closed_s.append(rec)
                cash_ref[0] += pos['capital_used'] + net
                cap_ref[0]  -= pos['capital_used']
                min_pnl += net
                del positions_cal_s[pk]
                pk_set.discard(pk)
                if reason in ('tg_deteriorate',): stats[sigma]['tg_exit'] += 1
                if reason == 'delta_drift': stats[sigma]['delta_exit'] += 1
                if reason == 'signal_revert': stats[sigma]['zrev_exit'] += 1
                if reason == 'force_close': stats[sigma]['force_exit'] += 1

        # 平仓双卖
        for pk in list(force_str_pending | delta_str_pending):
            pos = positions_str_s.get(pk)
            if pos is None: continue
            K, del_m0 = pk
            reason = 'force_close' if pk in force_str_pending else 'delta_drift'
            px_c, _ = _exec_buy(ms, 'C', K, del_m0)
            px_p, _ = _exec_buy(ms, 'P', K, del_m0)
            if px_c is None or px_p is None: continue
            rec, net = _make_record_straddle(pos, t, pk, px_c, px_p, reason, sigma, cur_regime)
            closed_s.append(rec)
            cash_ref[0] += pos['capital_used'] + net
            cap_ref[0]  -= pos['capital_used']
            min_pnl += net
            del positions_str_s[pk]
        force_str_pending.clear(); delta_str_pending.clear()

        # 平仓对冲腿
        for pk in list(force_hdg_pending):
            pos = positions_hdg_s.get(pk)
            if pos is None: continue
            cp, K, del_m0 = pk
            if pos['direction'] == 'hedge_buy':
                px, _ = _exec_sell(ms, cp, K, del_m0)
            else:
                px, _ = _exec_buy(ms, cp, K, del_m0)
            if px is None: continue
            rec, net = _make_record_hedge(pos, t, pk, px, 'delta_neutral', cur_regime)
            closed_s.append(rec)
            cash_ref[0] += pos['capital_used'] + net
            cap_ref[0]  -= pos['capital_used']
            min_pnl += net
            del positions_hdg_s[pk]
        force_hdg_pending.clear()

        # ── C. Delta对冲 ───────────────────────────────────────
        hedge_counter[sigma] += 1
        if DELTA_HEDGE_ENABLED and HAS_DELTA and hedge_counter[sigma] % DELTA_HEDGE_INTERVAL == 0:
            net_delta = _net_portfolio_delta(t, positions_cal_s, positions_str_s, positions_hdg_s)
            if abs(net_delta) > DELTA_HEDGE_THRESHOLD:
                # 找最近ATM期权对冲
                need_buy = (net_delta > 0)  # 正Delta→买Put或卖Call，简化：买Put减少delta
                hedge_cp = 'P' if need_buy else 'C'
                atm_candidates = ms[
                    (ms['exp_slot'] == 1) & (ms['call_put'] == hedge_cp)
                    & ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()
                ]
                if not atm_candidates.empty:
                    h_row = atm_candidates.sort_values(by='kf', key=lambda x: abs(x - 1.0)).iloc[0]
                    h_K = int(h_row['strike_price'])
                    h_del = h_row['delivery_date']
                    h_pk = (hedge_cp, h_K, h_del)
                    # 估算需要多少手来对冲
                    h_delta = abs(delta_lk.get((t, hedge_cp, h_K, h_del), 0.5))
                    need_lots = max(1, min(DELTA_HEDGE_MAX_LOTS, int(abs(net_delta) / max(h_delta * 1, 0.1))))
                    if need_buy:
                        h_px, _ = _exec_buy(ms, hedge_cp, h_K, h_del)
                        h_dir = 'hedge_buy'
                    else:
                        h_px, _ = _exec_sell(ms, hedge_cp, h_K, h_del)
                        h_dir = 'hedge_sell'
                    if h_px and h_px > 0:
                        h_cap = _capital_hedge(h_px) * need_lots
                        if cash_ref[0] >= h_cap and h_pk not in positions_hdg_s:
                            positions_hdg_s[h_pk] = {
                                'open_time': t, 'direction': h_dir,
                                'open_px': h_px, 'lots': need_lots,
                                'capital_used': h_cap,
                            }
                            cash_ref[0] -= h_cap
                            cap_ref[0]  += h_cap
                            stats[sigma]['hdg_open'] += 1

        # ── D. 冷却期处理 ──────────────────────────────────────
        while cooldown_q[sigma] and cooldown_q[sigma][0] <= t:
            cooldown_q[sigma].popleft()

        # ── E. 开新仓 ──────────────────────────────────────────
        eff_win_mult = rcfg['win_mult']

        for cp in ['C', 'P']:
            sig_base = signal_lk.get((t, cp))
            if sig_base is None: continue

            z = _get_z(sig_base, eff_win_mult)
            if np.isnan(z): continue

            iv_m0_sig = sig_base.get('iv_m0', 0.0)
            iv_m1_sig = sig_base.get('iv_m1', 0.0)

            direction = 'buy_near' if z > 0 else 'sell_near'
            eff_sigma = sigma * rcfg['sigma_mult']

            # HIGH+buy_near 额外上调阈值
            if cur_regime == 'HIGH' and direction == 'buy_near':
                eff_sigma *= HIGH_BUY_SIGMA_MULT

            if abs(z) < eff_sigma: continue

            # ── E1. 日历价差 ────────────────────────────────────
            ms_m0_all = ms[
                (ms['exp_slot'] == 1) & (ms['call_put'] == cp)
                & ms['kf'].between(KS_LO, KS_HI)
                & ms['iv'].notna() & (ms['iv'] > 0)
            ]
            if ms_m0_all.empty: continue

            del_m0 = sorted(ms_m0_all['delivery_date'].unique())[0]
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

            if _days_to_expiry(t_date, del_m0_norm) < NO_OPEN_DAYS: continue
            if _is_force_close(t, del_m0_norm): continue

            # 成交量
            best_m0 = ms_m0_all.sort_values(by='kf', key=lambda x: abs(x - 1.0)).iloc[0]
            K = int(best_m0['strike_price'])
            if prev_vol_lk.get((t_date, cp, K, del_m0), 0) < MIN_VOLUME_M0: continue

            ms_m1_all = ms[
                (ms['exp_slot'] == 2) & (ms['call_put'] == cp)
                & (ms['strike_price'] == K) & ms['iv'].notna() & (ms['iv'] > 0)
            ]
            if ms_m1_all.empty: continue
            del_m1 = sorted(ms_m1_all['delivery_date'].unique())[0]

            pk = (cp, K, del_m0, del_m1)
            if pk in positions_cal_s: continue
            if pk in cooldown_q[sigma]: continue

            # Delta约束
            d_m0 = delta_lk.get((t, cp, K, del_m0))
            d_m1 = delta_lk.get((t, cp, K, del_m1))
            if d_m0 is not None and d_m1 is not None and abs(d_m0 - d_m1) > DELTA_DIFF_MAX:
                stats[sigma]['delta_skip'] += 1; continue

            # SVI验证
            lm_m0_v = lm_lk.get((t, cp, K, del_m0))
            lm_m1_v = lm_lk.get((t, cp, K, del_m1))
            ssvi_active = False
            ssvi_residual_m0 = float('nan')
            lot_mult = 1.0
            if SSVI_ENABLED and lm_m0_v and lm_m1_v:
                res_near = _svi_residual(t_date, del_m0, cp, lm_m0_v[0], lm_m0_v[1])
                res_far  = _svi_residual(t_date, del_m1, cp, lm_m1_v[0], lm_m1_v[1])
                align = _svi_alignment(direction, res_near, res_far)
                ssvi_residual_m0 = res_near
                if not np.isnan(align):
                    ssvi_active = True
                    if align < SSVI_ALIGN_THRESHOLD:
                        lot_mult = SSVI_HALF_LOT_MULT
                        stats[sigma]['svi_half'] += 1

            # HIGH+buy_near 进一步减手数
            if cur_regime == 'HIGH' and direction == 'buy_near':
                lot_mult *= HIGH_BUY_LOT_MULT

            # 执行价
            if direction == 'sell_near':
                px_m0, _ = _exec_sell(ms, cp, K, del_m0)
                px_m1, _ = _exec_buy(ms, cp, K, del_m1)
            else:
                px_m0, _ = _exec_buy(ms, cp, K, del_m0)
                px_m1, _ = _exec_sell(ms, cp, K, del_m1)
            if px_m0 is None or px_m1 is None: continue

            cap_per_lot = _capital_calendar(direction, px_m0, px_m1)
            lots = max(1, int(_calc_lots(cap_per_lot, cash_ref[0]) * lot_mult))
            cap_need = cap_per_lot * lots

            if cap_ref[0] + cap_need > MAX_CAPITAL_DEPLOYED:
                stats[sigma]['cap_skip'] += 1; continue
            if cash_ref[0] < cap_need:
                stats[sigma]['cap_skip'] += 1; continue

            # TG开仓评估
            open_tg = _tg_corrected(t, cp, K, del_m0, del_m1, direction, spot_now, iv_atm_now)

            positions_cal_s[pk] = {
                'open_time': t, 'direction': direction, 'lots': lots,
                'open_px_m0': px_m0, 'open_px_m1': px_m1,
                'open_delta_m0': d_m0, 'z_open': z,
                'ssvi_residual_m0': ssvi_residual_m0, 'ssvi_active': ssvi_active,
                'open_tg': open_tg, 'regime_open': cur_regime,
                'capital_used': cap_need,
            }
            cash_ref[0] -= cap_need
            cap_ref[0]  += cap_need
            stats[sigma]['cal_open'] += 1

            # ── E2. 双卖模式 ──────────────────────────────────
            if (STRADDLE_ENABLED and cur_regime in STRADDLE_REGIME
                    and abs(z) >= STRADDLE_MIN_Z
                    and direction == 'sell_near'
                    and cp == 'C'):   # 只在C端触发一次，P端自动配对
                str_pk = (K, del_m0)
                if str_pk not in positions_str_s:
                    px_sc, _ = _exec_sell(ms, 'C', K, del_m0)
                    px_sp, _ = _exec_sell(ms, 'P', K, del_m0)
                    if px_sc and px_sp:
                        str_cap = _capital_straddle(px_sc, px_sp)
                        str_lots = max(1, min(MAX_LOTS_PER_TRADE // 2,
                                              int(cash_ref[0] * LOT_CAPITAL_FRACTION / max(str_cap, 1))))
                        str_cap_need = str_cap * str_lots
                        if (cap_ref[0] + str_cap_need <= MAX_CAPITAL_DEPLOYED
                                and cash_ref[0] >= str_cap_need):
                            positions_str_s[str_pk] = {
                                'open_time': t, 'lots': str_lots,
                                'open_px_call': px_sc, 'open_px_put': px_sp,
                                'z_open': z, 'regime_open': cur_regime,
                                'ssvi_residual_m0': ssvi_residual_m0,
                                'ssvi_active': ssvi_active,
                                'open_tg': open_tg,
                                'capital_used': str_cap_need,
                            }
                            cash_ref[0] -= str_cap_need
                            cap_ref[0]  += str_cap_need
                            stats[sigma]['str_open'] += 1

        daily_pnl_s[t_date] = daily_pnl_s.get(t_date, 0.0) + min_pnl
        daily_cap_all[sigma][t_date] = cap_ref[0]

    # 期末强平所有剩余仓位
    ms_last = gb.get_group(all_minutes[-1]) if all_minutes[-1] in gb.groups else None
    if ms_last is not None:
        for pk, pos in list(positions_cal_s.items()):
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px0, _ = _exec_buy(ms_last, cp, K, del_m0)
                px1, _ = _exec_sell(ms_last, cp, K, del_m1)
            else:
                px0, _ = _exec_sell(ms_last, cp, K, del_m0)
                px1, _ = _exec_buy(ms_last, cp, K, del_m1)
            if px0 is None or px1 is None: continue
            rec, net = _make_record_calendar(pos, all_minutes[-1], pk, px0, px1, 'end_of_data', sigma, 'MID')
            closed_s.append(rec)
        for pk, pos in list(positions_str_s.items()):
            K, del_m0 = pk
            px_c, _ = _exec_buy(ms_last, 'C', K, del_m0)
            px_p, _ = _exec_buy(ms_last, 'P', K, del_m0)
            if px_c is None or px_p is None: continue
            rec, net = _make_record_straddle(pos, all_minutes[-1], pk, px_c, px_p, 'end_of_data', sigma, 'MID')
            closed_s.append(rec)

    available_cash[sigma] = cash_ref[0]
    capital_used[sigma]   = cap_ref[0]
    print(f'  σ={sigma} 完成：{len(closed_s)}笔  净利={sum(r["pnl_net"] for r in closed_s):,.0f}  '
          f'开仓cal={stats[sigma]["cal_open"]} str={stats[sigma]["str_open"]} hdg={stats[sigma]["hdg_open"]}  '
          f'TG退出={stats[sigma]["tg_exit"]}')


# ══════════════════════════════════════════════════════════════
#  8. 整理输出
# ══════════════════════════════════════════════════════════════
print('[8/9] 整理结果...')

all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}
summary_rows   = []

for sigma in ENTRY_SIGMA_LIST:
    if not closed_trades[sigma]: continue
    df_t = pd.DataFrame(closed_trades[sigma])
    df_t['close_time'] = pd.to_datetime(df_t['close_time'])
    df_t['open_time']  = pd.to_datetime(df_t['open_time'])
    df_t = df_t.sort_values('close_time').reset_index(drop=True)
    all_trades_dfs[sigma] = df_t

    pnl_ts = pd.Series(
        {t: v for t, v in daily_pnl_all[sigma].items()},
        dtype=float
    ).sort_index()
    cap_ts = pd.Series(
        {t: v for t, v in daily_cap_all[sigma].items()},
        dtype=float
    ).sort_index()

    cum_pnl = pnl_ts.cumsum()
    roll_max = cum_pnl.cummax()
    drawdown = cum_pnl - roll_max
    max_dd = drawdown.min()

    total_pnl = df_t['pnl_net'].sum()
    n_days = max((df_t['close_time'].max() - df_t['open_time'].min()).days, 1)
    ann_ret = total_pnl / INITIAL_CAPITAL / n_days * 365
    sharpe = (pnl_ts.mean() / pnl_ts.std() * np.sqrt(252)) if pnl_ts.std() > 0 else 0
    win_rate = (df_t['pnl_net'] > 0).mean()

    by_type = df_t.groupby('strat_type')['pnl_net'].agg(['sum', 'count', 'mean'])

    summary_rows.append({
        'sigma': sigma,
        'n_trades': len(df_t),
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'sharpe': sharpe,
        'ann_ret': ann_ret * 100,
        'max_drawdown': max_dd,
        'cal_pnl': by_type.get('calendar', pd.Series({'sum': 0}))['sum'] if 'calendar' in by_type.index else 0,
        'str_pnl': by_type.get('straddle', pd.Series({'sum': 0}))['sum'] if 'straddle' in by_type.index else 0,
        'hdg_pnl': by_type.get('hedge', pd.Series({'sum': 0}))['sum'] if 'hedge' in by_type.index else 0,
        'tg_exits': stats[sigma]['tg_exit'],
        'svi_halves': stats[sigma]['svi_half'],
    })
    all_pnl_ts[sigma] = (pnl_ts, cum_pnl, drawdown, roll_max)
    all_cap_ts[sigma] = cap_ts

    df_t.to_csv(_out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig')
    print(f'  σ={sigma}: 净利={total_pnl:+,.0f}  胜率={win_rate:.1%}  年化={ann_ret*100:.1f}%  Sharpe={sharpe:.3f}  最大回撤={max_dd:,.0f}')

# ── 合并所有sigma trades ──
if all_trades_dfs:
    all_df = pd.concat(all_trades_dfs.values())
    all_df.to_csv(_out('trades_all.csv'), index=False, encoding='utf-8-sig')

if summary_rows:
    pd.DataFrame(summary_rows).to_csv(_out('summary.csv'), index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
#  9. 图表输出
# ══════════════════════════════════════════════════════════════
print('[9/9] 生成图表...')

C_GREEN, C_RED, C_DARK, C_GRAY = '#16a34a', '#dc2626', '#111827', '#6b7280'

# ── 图1：净值曲线总览 ──
ref_sigma = ENTRY_SIGMA_LIST[0]
n_panels = 4 + (1 if vov_series is not None else 0)
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                           facecolor='#f8f9fa', sharex=True)
fig1.suptitle(f'Backtest 5.0 | {RUN_TS} | ask1/bid1穿越 | 最高{MAX_CAPITAL_DEPLOYED/1e4:.0f}万', fontsize=11, fontweight='bold', y=1.01)

ax_eq = axes[0]; ax_eq.set_facecolor('#fdfdfd')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts: continue
    _, cum_pnl, _, _ = all_pnl_ts[sigma]
    clr = SIGMA_COLORS.get(sigma, 'gray')
    ax_eq.plot(cum_pnl.index, cum_pnl.values / 1e4, lw=1.8, color=clr, label=f'σ={sigma}')
ax_eq.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
ax_eq.set_ylabel('累积盈亏（万元）'); ax_eq.legend(fontsize=9); ax_eq.grid(True, alpha=0.2, ls='--')
ax_eq.set_title('(a) 累积净值曲线（所有σ）', fontsize=9)

ax_dd = axes[1]; ax_dd.set_facecolor('#fdfdfd')
if ref_sigma in all_pnl_ts:
    _, _, drawdown, _ = all_pnl_ts[ref_sigma]
    ax_dd.fill_between(drawdown.index, drawdown.values / 1e4, 0, color=C_RED, alpha=0.4)
    ax_dd.plot(drawdown.index, drawdown.values / 1e4, color=C_RED, lw=0.8)
ax_dd.set_ylabel('回撤（万元）'); ax_dd.set_title(f'(b) 回撤（σ={ref_sigma}）', fontsize=9)
ax_dd.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m')); ax_dd.tick_params(axis='x', rotation=30)
ax_dd.grid(True, alpha=0.2, ls='--')

ax_mo = axes[2]; ax_mo.set_facecolor('#fdfdfd')
if ref_sigma in all_pnl_ts:
    mo_pnl = all_pnl_ts[ref_sigma][0].resample('ME').sum()
    colors_mo = [C_GREEN if v >= 0 else C_RED for v in mo_pnl.values]
    ax_mo.bar(mo_pnl.index, mo_pnl.values / 1e4, color=colors_mo, alpha=0.7, width=20)
    ax_mo.axhline(0, color='black', lw=0.8, ls='--')
ax_mo.set_ylabel('月度P&L（万元）'); ax_mo.set_title('(c) 月度P&L', fontsize=9)
ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[3]; ax_cap.set_facecolor('#fdfdfd')
if ref_sigma in all_cap_ts:
    cap = all_cap_ts[ref_sigma]
    ax_cap.fill_between(cap.index, cap.values / 1e4, 0, color='#2563eb', alpha=0.3)
    ax_cap.plot(cap.index, cap.values / 1e4, color='#2563eb', lw=1.0)
    ax_cap.axhline(MAX_CAPITAL_DEPLOYED / 1e4, color='red', lw=0.8, ls=':', label=f'上限{MAX_CAPITAL_DEPLOYED/1e4:.0f}万')
    ax_cap.legend(fontsize=8)
ax_cap.set_ylabel('占用资金（万元）'); ax_cap.set_title('(d) 资金占用', fontsize=9)
ax_cap.grid(True, alpha=0.2, ls='--')

if vov_series is not None and n_panels > 4:
    ax_vov = axes[4]; ax_vov.set_facecolor('#fdfdfd')
    ax_vov.plot(vov_series.index, vov_series.values, color='#7c3aed', lw=0.8, alpha=0.7)
    ax_vov.axhline(vov_low_thr, color='#16a34a', lw=1.0, ls='--', alpha=0.8, label=f'LOW≤{vov_low_thr:.4f}')
    ax_vov.axhline(vov_high_thr, color='#dc2626', lw=1.0, ls='--', alpha=0.8, label=f'HIGH≥{vov_high_thr:.4f}')
    ax_vov.set_ylabel('Vol of Vol'); ax_vov.legend(fontsize=8)
    ax_vov.set_title('(e) VoV Regime', fontsize=9); ax_vov.grid(True, alpha=0.2, ls='--')

plt.tight_layout()
fig1.savefig(_out('pnl_overview.png'), bbox_inches='tight', dpi=150)
plt.close(fig1)

# ── 图2：各sigma详细分析 ──
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs: continue
    df_t = all_trades_dfs[sigma]
    _, cum_pnl, drawdown, _ = all_pnl_ts[sigma]
    r = next((x for x in summary_rows if x['sigma'] == sigma), {})
    clr = SIGMA_COLORS.get(sigma, 'gray')

    fig2 = plt.figure(figsize=(20, 18)); fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.5, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    ax1 = fig2.add_subplot(gs[0, :]); ax1.set_facecolor('#fdfdfd')
    df_t['cum_pnl'] = df_t['pnl_net'].cumsum()
    df_t['trade_no'] = range(1, len(df_t) + 1)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] >= 0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] < 0, alpha=0.2, color=C_RED)
    ax1.plot(df_t['trade_no'], df_t['cum_pnl'], color=C_DARK, lw=2)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)

    type_colors = {'calendar': '#2563eb', 'straddle': '#dc2626', 'hedge': '#f59e0b'}
    reason_markers = {'signal_revert': 'o', 'force_close': '^', 'delta_drift': 'D',
                      'tg_deteriorate': 's', 'theta_expire': 'v', 'end_of_data': 'x', 'delta_neutral': 'p'}
    for _, row in df_t.iterrows():
        mc = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk = reason_markers.get(row['close_reason'], 'o')
        tc = type_colors.get(row['strat_type'], C_GRAY)
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc, marker=mk, s=15, zorder=6, alpha=0.6,
                    edgecolors=tc, linewidths=0.6)
    ax1.set_title(
        f'Backtest 5.0 σ={sigma} | 净利={r.get("total_pnl", 0):+,.0f}元  '
        f'胜率={r.get("win_rate", 0):.1%}  年化={r.get("ann_ret", 0):.1f}%  Sharpe={r.get("sharpe", 0):.3f}\n'
        f'日历P&L={r.get("cal_pnl", 0):+,.0f}  双卖P&L={r.get("str_pnl", 0):+,.0f}  对冲P&L={r.get("hdg_pnl", 0):+,.0f}  '
        f'TG退出={r.get("tg_exits", 0)}  SVI半仓={r.get("svi_halves", 0)}',
        fontsize=8, fontweight='bold')
    ax1.set_xlabel('交易笔序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[
        mpatches.Patch(color='#2563eb', alpha=0.7, label='日历'),
        mpatches.Patch(color='#dc2626', alpha=0.7, label='双卖'),
        mpatches.Patch(color='#f59e0b', alpha=0.7, label='对冲'),
    ], fontsize=8, loc='upper left')

    ax2 = fig2.add_subplot(gs[1, 0]); ax2.set_facecolor('#fdfdfd')
    ax2.hist(df_t['hold_minutes'].clip(upper=5000), bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax2.set_title('持仓时间分布', fontsize=9); ax2.set_xlabel('分钟'); ax2.grid(True, alpha=0.2, ls='--')

    ax3 = fig2.add_subplot(gs[1, 1]); ax3.set_facecolor('#fdfdfd')
    ax3.hist(df_t['pnl_net'], bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax3.axvline(0, color='black', lw=1.2, ls='--')
    ax3.set_title('单笔净P&L分布', fontsize=9); ax3.set_xlabel('元'); ax3.grid(True, alpha=0.2, ls='--')

    ax4 = fig2.add_subplot(gs[1, 2]); ax4.set_facecolor('#fdfdfd')
    for st, sc in type_colors.items():
        sub = df_t[df_t['strat_type'] == st]['pnl_net']
        if not sub.empty:
            ax4.hist(sub, bins=25, color=sc, alpha=0.6, edgecolor='white', label=st)
    ax4.axvline(0, color='black', lw=1.2, ls='--')
    ax4.set_title('按策略类型P&L分布', fontsize=9); ax4.legend(fontsize=8); ax4.grid(True, alpha=0.2, ls='--')

    ax5 = fig2.add_subplot(gs[2, 0]); ax5.set_facecolor('#fdfdfd')
    if 'open_tg' in df_t.columns:
        valid = df_t[df_t['open_tg'].notna() & (df_t['open_tg'] < 5) & (df_t['open_tg'] > 0)]
        ax5.scatter(valid['open_tg'], valid['pnl_net'],
                    c=[C_GREEN if v > 0 else C_RED for v in valid['pnl_net']], s=10, alpha=0.5)
        ax5.axhline(0, color='gray', lw=0.8, ls='--')
        ax5.axvline(1.0, color='orange', lw=1.0, ls=':', label='BS均衡TG=1')
        ax5.axvline(EXIT_TG_SELL, color='red', lw=1.0, ls=':', label=f'退出阈值={EXIT_TG_SELL}')
        ax5.legend(fontsize=7)
    ax5.set_title('TG_corrected vs 净P&L', fontsize=9); ax5.set_xlabel('TG_corrected（修正单位）')
    ax5.set_ylabel('净P&L（元）'); ax5.grid(True, alpha=0.2, ls='--')

    ax6 = fig2.add_subplot(gs[2, 1]); ax6.set_facecolor('#fdfdfd')
    for regime, rc in [('LOW', '#16a34a'), ('MID', '#2563eb'), ('HIGH', '#dc2626')]:
        sub = df_t[df_t['regime_at_open'] == regime]['pnl_net']
        if not sub.empty:
            ax6.hist(sub, bins=25, color=rc, alpha=0.6, edgecolor='white', label=regime)
    ax6.axvline(0, color='black', lw=1.2, ls='--')
    ax6.set_title('按Regime P&L分布', fontsize=9); ax6.legend(fontsize=8); ax6.grid(True, alpha=0.2, ls='--')

    ax7 = fig2.add_subplot(gs[2, 2]); ax7.set_facecolor('#fdfdfd')
    mo = df_t.set_index('close_time').resample('ME')['pnl_net'].sum()
    ax7.bar(range(len(mo)), mo.values / 1e4,
            color=[C_GREEN if v >= 0 else C_RED for v in mo.values], alpha=0.7)
    ax7.axhline(0, color='black', lw=0.8, ls='--')
    ax7.set_xticks(range(len(mo)))
    ax7.set_xticklabels([str(p)[:7] for p in mo.index], rotation=90, fontsize=6)
    ax7.set_title('月度P&L（万元）', fontsize=9); ax7.grid(True, alpha=0.2, ls='--')

    plt.suptitle(f'Backtest 5.0  σ={sigma}  {all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}',
                 fontsize=10, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), bbox_inches='tight', dpi=150)
    plt.close(fig2)

print(f'\n[完成] 所有结果已输出到：{OUT_DIR}')
print('\n=== 汇总 ===')
for r in summary_rows:
    print(f"  σ={r['sigma']}: 净利={r['total_pnl']:+,.0f}  年化={r['ann_ret']:.1f}%  Sharpe={r['sharpe']:.3f}  "
          f"回撤={r['max_drawdown']:,.0f}  日历={r['cal_pnl']:+,.0f}  双卖={r['str_pnl']:+,.0f}")