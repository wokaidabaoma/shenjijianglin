#!/usr/bin/env python3
"""
Backtest 4.4 — IV Ratio 均值回归 + Greeks 质量过滤 + Gamma 预算
================================================================
在 4.2（SVI辅助判断）基础上，替换 SVI 模块为完整的 Greeks 过滤流程。

【核心信号筛选流程】

Short Near（卖近）:
  信号触发: IV_M1/IV_M0 < 均值-2σ（近月IV偏高）
    │
    ▼
  Greeks质量检查
    ├── |theta_1d_net| / gamma_net > SELL_TG_MIN（theta收集效率）
    ├── K/F 在 0.95-1.05（ATM约束）
    └── 预期Slope P&L > 摩擦成本 × FRICTION_MULT
    │
  Call/Put独立评估
    ├── Call端：IV倒挂深度（iv_m0_call > iv_m1_call）处于历史高分位
    └── Put端：IV正斜率扩张深度（iv_m0_put/iv_m1_put）处于历史高分位
    │
  Gamma预算 → 最大手数（负Gamma组合）

Buy Near（买近）:
  信号触发: IV_M1/IV_M0 > 均值+2σ（近月IV偏低）
    │
    ▼
  Greeks质量检查
    ├── |theta_1d_net| / gamma_net < BUY_TG_MAX（避免过高theta消耗）
    ├── K/F 在 0.95-1.05（ATM约束）
    └── 预期Slope P&L > 摩擦成本
    │
  Call/Put独立评估
    ├── Call端：iv_m0_call < 历史BUY_M0_PCT_CALL分位（近月Call IV不偏高）
    │            且 Slope P&L > SLOPE_PNL_POINTS_MIN × vega × 100
    └── Put端：iv_m0_put < 历史BUY_M0_PCT_PUT分位（近月不贵）
               且 iv_m1_put < 历史BUY_M1_PCT_PUT分位（远月不过贵）
    │
  Theta日预算 → 最大手数（正Gamma组合，无硬止损）

持仓监控（每分钟扫描）:
  ├── |theta_1d_net| / gamma_net 退化 > EXIT_TG_RATIO → 平仓
  ├── |delta_m0 - delta_m0_open| > DELTA_DRIFT_EXIT → 平仓
  └── |z_exit| < EXIT_ZSCORE → IV回归正常平仓

执行方式:
  买入 → ask1（主动穿越买卖价差）
  卖出 → bid1（主动穿越买卖价差）
  均无额外tick惩罚（直接用bid/ask）

【相比 4.2 的变化】
  - 删除 SVI 曲面拟合模块（约200行）
  - 新增 Greeks 查找表（theta_1d, gamma, vega）
  - 新增 IV 分位数滚动计算（按 call_put 分别统计 iv_m0, iv_m1 的历史分位）
  - 新增 Greeks 质量过滤函数（_greeks_quality_check）
  - 新增 Call/Put 独立评估函数（_call_put_eval）
  - 新增 Gamma预算 / Theta预算 检查
  - 新增 Theta/Gamma退化 & Delta漂移 持仓退出条件
  - 执行函数改为直接使用 bid1/ask1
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
from scipy.stats import norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  ██  参数配置区  ██  所有参数集中在此，调参无需修改代码逻辑
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN          = 1200      # 基础滚动窗口（分钟），约5交易日
MIN_PERIODS          = 1200      # 窗口必须完整才触发信号
ENTRY_SIGMA_LIST     = [2.0, 2.5, 3.0]
EXIT_ZSCORE          = 0.3

# ── ATM 筛选 ──────────────────────────────────────────────────
KS_LO                = 0.97       # K/F 下限
KS_HI                = 1.03

# ── 执行价格（bid/ask直接穿越） ────────────────────────────────
TICK_SIZE            = 0.2
CONTRACT_MULT        = 100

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

# ── ② Theta 持仓时限（buy_near方向） ─────────────────────────
THETA_MAX_HOLD_DIR     = 'buy_near'
THETA_MAX_HOLD_MINUTES = 72000

# ── ③ 市场 Regime 分档（Vol of Vol）─────────────────────────
REGIME_ENABLED        = True
REGIME_WINDOW         = 240
VOV_WINDOW            = 1200
REGIME_VOV_LOW_PCT    = 33.3
REGIME_VOV_HIGH_PCT   = 66.6

REGIME_LOW = {
    'sigma_mult':      0.8,
    'win_mult':        1.0,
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

# ── ④ Greeks 质量过滤 ─────────────────────────────────────────
# Theta/Gamma效率比（net）阈值
#   sell_near：期望净theta收益高于净gamma风险 → 比率越高越好
#   buy_near：期望gamma收益值得支付theta → 比率越低越好
SELL_TG_MIN          = 0.5        # sell_near：|theta_net|/gamma_net 最低值（太低=theta不够）
BUY_TG_MAX           = 8.0        # buy_near：|theta_net|/gamma_net 最高值（太高=theta损耗过大）

# 预期Slope P&L 最低阈值（元/手），需大于摩擦成本
#   预期Slope P&L ≈ |iv_m0 - iv_m0_fair| × vega_m0 × CONTRACT_MULT
#   iv_m0_fair = iv_m1 / roll_mean_iv_ratio
SLOPE_PNL_MIN        = 150        # 最低预期Slope P&L（元），固定摩擦成本约240元(4腿×15+tick)

# IV分位数过滤窗口（分钟，与主窗口相同）
IV_HIST_WINDOW       = 1200

# sell_near Call端：IV_M0比IV_M1高的幅度（倒挂/扩张）需高于历史分位
SELL_CALL_SLOPE_PCT  = 60.0       # iv_m0_call/iv_m1_call 比率历史分位下限

# sell_near Put端：IV正斜率扩张（iv_m0_put/iv_m1_put高）历史分位下限
SELL_PUT_SLOPE_PCT   = 60.0       # iv_m0_put/iv_m1_put 比率历史分位下限

# buy_near Call端：近月Call IV不能偏高（否则买太贵）
BUY_CALL_M0_PCT_MAX  = 60.0       # iv_m0_call 历史分位上限

# buy_near Put端：双重检查
BUY_PUT_M0_PCT_MAX   = 50.0       # iv_m0_put 历史分位上限（不在高分位）
BUY_PUT_M1_PCT_MAX   = 70.0       # iv_m1_put 历史分位上限（防空贵远月put）

# buy_near Slope P&L最低点数（IV点差换算收益下限）
SLOPE_PNL_POINTS_MIN = 1.0        # IV_M1 - IV_M0 的绝对差（百分比点）

# ── ⑤ Gamma预算 & Theta日预算 ────────────────────────────────
GAMMA_MOVE_ASSUMPTION = 30.0      # 假设日内标的波动幅度（指数点），用于计算Gamma损失
GAMMA_BUDGET_DAILY    = 30_000.0  # sell_near：日内最大Gamma损失容忍（元），超出不开新仓
THETA_BUDGET_DAILY    = 5_000.0   # buy_near：日内最大Theta消耗（元/日），超出不开新仓

# ── ⑥ 持仓监控退出条件 ──────────────────────────────────────
EXIT_TG_RATIO        = 12.0       # 持仓中净theta/gamma退化超过此阈值 → 平仓
DELTA_DRIFT_EXIT     = 0.15       # 近月delta漂移超过此值（绝对值）→ 平仓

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
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta', 'gamma', 'theta_1d', 'vega',
    'index_close',
    'F',
    'T_year',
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

for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv', 'moneyness',
            'delta', 'gamma', 'theta_1d', 'vega', 'index_close', 'F', 'T_year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA       = 'delta'     in df.columns and df['delta'].notna().any()
HAS_GAMMA       = 'gamma'     in df.columns and df['gamma'].notna().any()
HAS_THETA       = 'theta_1d'  in df.columns and df['theta_1d'].notna().any()
HAS_VEGA        = 'vega'      in df.columns and df['vega'].notna().any()
HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()
HAS_F           = 'F'         in df.columns and df['F'].notna().any() and (df['F'] > 0).any()
HAS_T_YEAR      = 'T_year'    in df.columns and df['T_year'].notna().any()

print(f'  Greeks: delta={HAS_DELTA} gamma={HAS_GAMMA} theta={HAS_THETA} vega={HAS_VEGA}')
print(f'  F列: {"有效" if HAS_F else "缺失"}  T_year: {"有效" if HAS_T_YEAR else "缺失"}')

# ── K/F & kf 列 ───────────────────────────────────────────────
_kf         = df['strike_price'] / df['F']
df['kf']    = _kf
del _kf
print(f'  kf 有效行：{df["kf"].between(0.5,2.0).mean():.1%}')

# ══════════════════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号序列 + IV分位数
# ══════════════════════════════════════════════════════════════
print(f'[2/8] 构建 IV Ratio 信号序列 + IV分位数（窗口={ROLLING_WIN}min）...')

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

for cp in ['C', 'P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    sig_df.loc[mask, 'roll_mean_base'] = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).mean()
    sig_df.loc[mask, 'roll_std_base']  = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).std()

    # IV_M0 分位数（基于历史窗口的正态近似分位数）
    shifted_m0 = sig_df.loc[mask, 'iv_m0'].shift(1)
    rm0_mean   = shifted_m0.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).mean()
    rm0_std    = shifted_m0.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).std()
    z_m0       = (sig_df.loc[mask, 'iv_m0'] - rm0_mean) / rm0_std.replace(0, np.nan)
    sig_df.loc[mask, 'pct_iv_m0'] = norm.cdf(z_m0.values) * 100

    # IV_M1 分位数
    shifted_m1 = sig_df.loc[mask, 'iv_m1'].shift(1)
    rm1_mean   = shifted_m1.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).mean()
    rm1_std    = shifted_m1.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).std()
    z_m1       = (sig_df.loc[mask, 'iv_m1'] - rm1_mean) / rm1_std.replace(0, np.nan)
    sig_df.loc[mask, 'pct_iv_m1'] = norm.cdf(z_m1.values) * 100

    # IV Slope = iv_m0 / iv_m1 的分位数（用于 sell_near 评估）
    slope_series = sig_df.loc[mask, 'iv_m0'] / sig_df.loc[mask, 'iv_m1'].replace(0, np.nan)
    shifted_slope = slope_series.shift(1)
    rs_mean  = shifted_slope.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).mean()
    rs_std   = shifted_slope.rolling(IV_HIST_WINDOW, min_periods=IV_HIST_WINDOW//4).std()
    z_slope  = (slope_series - rs_mean) / rs_std.replace(0, np.nan)
    sig_df.loc[mask, 'pct_slope'] = norm.cdf(z_slope.values) * 100

sig_df['z_base'] = (
    (sig_df['iv_ratio'] - sig_df['roll_mean_base'])
    / sig_df['roll_std_base'].replace(0, np.nan)
)
sig_df = sig_df.dropna(subset=['z_base']).copy()

# 信号查找表：(minute, call_put) → 信号指标
signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_ratio':       row.iv_ratio,
        'iv_m0':          row.iv_m0,
        'iv_m1':          row.iv_m1,
        'roll_mean_base': row.roll_mean_base,
        'roll_std_base':  row.roll_std_base,
        'z_base':         row.z_base,
        'pct_iv_m0':      getattr(row, 'pct_iv_m0', float('nan')),
        'pct_iv_m1':      getattr(row, 'pct_iv_m1', float('nan')),
        'pct_slope':      getattr(row, 'pct_slope', float('nan')),
    }
    for row in sig_df.itertuples()
}
print(f'  有效信号分钟：C {sum(1 for k in signal_lk if k[1]=="C"):,}  '
      f'P {sum(1 for k in signal_lk if k[1]=="P"):,}')

# ══════════════════════════════════════════════════════════════
#  3. Greeks 查找表预构建
# ══════════════════════════════════════════════════════════════
print('[3/8] 构建 Greeks 查找表（gamma, theta_1d, vega, delta）...')

delta_lk: dict[tuple, float] = {}
gamma_lk: dict[tuple, float] = {}
theta_lk: dict[tuple, float] = {}
vega_lk:  dict[tuple, float] = {}

greeks_cols = []
if HAS_DELTA:   greeks_cols.append('delta')
if HAS_GAMMA:   greeks_cols.append('gamma')
if HAS_THETA:   greeks_cols.append('theta_1d')
if HAS_VEGA:    greeks_cols.append('vega')

if greeks_cols:
    for row in df[['minute','call_put','strike_price','delivery_date'] + greeks_cols
                  ].itertuples(index=False):
        key = (row.minute, row.call_put, int(row.strike_price), row.delivery_date)
        if HAS_DELTA and pd.notna(row.delta):
            delta_lk[key] = float(row.delta)
        if HAS_GAMMA and pd.notna(row.gamma):
            gamma_lk[key] = float(row.gamma)
        if HAS_THETA and pd.notna(row.theta_1d):
            theta_lk[key] = float(row.theta_1d)
        if HAS_VEGA and pd.notna(row.vega):
            vega_lk[key]  = float(row.vega)

print(f'  delta={len(delta_lk):,}  gamma={len(gamma_lk):,}  '
      f'theta={len(theta_lk):,}  vega={len(vega_lk):,}')

# ══════════════════════════════════════════════════════════════
#  4. Regime 预计算（Vol of Vol）
# ══════════════════════════════════════════════════════════════
print('[4/8] 预计算市场 Regime（Vol of Vol）...')

regime_lk: dict[pd.Timestamp, str] = {}
vov_series = None
vov_low_thr  = 0.0
vov_high_thr = 0.0

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    idx_ts = (
        df[df['exp_slot']==1]
        .groupby('minute')['index_close'].first()
        .sort_index()
    )
    idx_ts   = idx_ts[idx_ts > 0].dropna()
    log_ret  = np.log(idx_ts / idx_ts.shift(1))
    realized = log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW//4)).std() * np.sqrt(240)
    vov_raw  = realized.rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW//4)).std().dropna()

    vov_shifted  = vov_raw.shift(1).dropna()
    vov_low_thr  = float(vov_shifted.quantile(REGIME_VOV_LOW_PCT  / 100))
    vov_high_thr = float(vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100))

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
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[_get_regime(t)]


# ══════════════════════════════════════════════════════════════
#  5. 分钟索引 & 前日成交量
# ══════════════════════════════════════════════════════════════
print('[5/8] 建立分钟索引 & 前日成交量...')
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
print('[6/8] 预计算交易日 & 强平窗口...')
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
#  辅助函数
# ══════════════════════════════════════════════════════════════

def _get_row(ms: pd.DataFrame, cp, K, del_d):
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms: pd.DataFrame, cp, K, del_d):
    """买入：主动吃卖1（ask1），全部主动穿越价差"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    ask = r['ask1'] if 'ask1' in r.index else np.nan
    if pd.notna(ask) and ask > 0:
        mid = r['mid_price']
        tks = int(round((ask - mid) / TICK_SIZE)) if (pd.notna(mid) and mid > 0) else 1
        return float(ask), max(tks, 0)
    # fallback: mid + 1 tick
    mid = r['mid_price']
    if pd.notna(mid) and mid > 0:
        return float(mid) + TICK_SIZE, 1
    return None, 0


def _exec_sell(ms: pd.DataFrame, cp, K, del_d):
    """卖出：主动吃买1（bid1），全部主动穿越价差"""
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None, 0
    bid = r['bid1'] if 'bid1' in r.index else np.nan
    if pd.notna(bid) and bid > 0:
        mid = r['mid_price']
        tks = int(round((mid - bid) / TICK_SIZE)) if (pd.notna(mid) and mid > 0) else 1
        return float(bid), max(tks, 0)
    # fallback: mid - 1 tick
    mid = r['mid_price']
    if pd.notna(mid) and mid > 0:
        return max(float(mid) - TICK_SIZE, 0.01), 1
    return None, 0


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


def _net_greeks(t: pd.Timestamp, cp: str, K: int,
                del_m0: pd.Timestamp, del_m1: pd.Timestamp,
                direction: str) -> dict:
    """返回净Greeks（近月-远月，正负取决于方向）"""
    key_m0 = (t, cp, K, del_m0)
    key_m1 = (t, cp, K, del_m1)
    g_m0  = gamma_lk.get(key_m0, 0.0)
    g_m1  = gamma_lk.get(key_m1, 0.0)
    th_m0 = theta_lk.get(key_m0, 0.0)
    th_m1 = theta_lk.get(key_m1, 0.0)
    v_m0  = vega_lk.get(key_m0, 0.0)
    # 净greek = 近月 - 远月（同方向腿），用于spread P&L分析
    # sell_near: 近月short (−)、远月long (+)  → 净gamma = g_m1 - g_m0（负净gamma）
    # buy_near:  近月long (+)、远月short (−) → 净gamma = g_m0 - g_m1（正净gamma）
    if direction == 'sell_near':
        net_gamma = g_m1 - g_m0      # 负或接近零
        net_theta = th_m1 - th_m0    # theta_1d为负，sell_near: 近月short获得正theta，远月long失去theta
    else:
        net_gamma = g_m0 - g_m1      # 正净gamma
        net_theta = th_m0 - th_m1    # buy_near: 近月long承担更多theta损失
    return {
        'g_m0': g_m0, 'g_m1': g_m1,
        'th_m0': th_m0, 'th_m1': th_m1,
        'v_m0': v_m0,
        'net_gamma': net_gamma,
        'net_theta': net_theta,
    }


def _theta_gamma_ratio(g: dict) -> float:
    """净|theta| / 净|gamma|，值越大表示每单位Gamma成本的Theta越多"""
    ng = abs(g['net_gamma'])
    nt = abs(g['net_theta'])
    if ng < 1e-10: return float('inf')
    return nt / ng


def _expected_slope_pnl(sig: dict, g: dict, direction: str) -> float:
    """
    预期Slope P&L（元/手）
    当IV_ratio回归均值时，近月IV变化量 × vega × CONTRACT_MULT
    iv_m0_fair = iv_m1 / roll_mean（若以iv_m1/iv_m0为ratio）
    """
    iv_m0       = sig.get('iv_m0', 0.0)
    iv_m1       = sig.get('iv_m1', 0.0)
    roll_mean   = sig.get('roll_mean_base', 1.0)
    v_m0        = g['v_m0']
    if roll_mean <= 0 or iv_m1 <= 0 or v_m0 <= 0:
        return 0.0
    # iv_m0_fair（当ratio恢复均值时的合理近月IV）
    # iv_ratio = iv_m1 / iv_m0 → iv_m0_fair = iv_m1 / roll_mean
    iv_m0_fair  = iv_m1 / roll_mean
    iv_change   = abs(iv_m0 - iv_m0_fair)
    return iv_change * v_m0 * CONTRACT_MULT


def _greeks_quality_check(direction: str, sig: dict, g: dict) -> tuple[bool, str]:
    """
    Greeks质量检查。返回 (通过, 拒绝原因)。
    已假设ATM约束在主循环中已检查（K/F ∈ [KS_LO, KS_HI]）。
    """
    if not (HAS_GAMMA and HAS_THETA and HAS_VEGA):
        return True, ''   # 缺列时不过滤

    tg = _theta_gamma_ratio(g)
    ep = _expected_slope_pnl(sig, g, direction)

    # 1. Theta/Gamma效率比
    if direction == 'sell_near':
        if abs(g['net_gamma']) > 1e-10 and tg < SELL_TG_MIN:
            return False, f'sell_TG_low({tg:.2f}<{SELL_TG_MIN})'
    else:  # buy_near
        if abs(g['net_gamma']) > 1e-10 and tg > BUY_TG_MAX:
            return False, f'buy_TG_high({tg:.2f}>{BUY_TG_MAX})'

    # 2. 预期Slope P&L > 摩擦成本阈值
    if ep < SLOPE_PNL_MIN:
        return False, f'slope_pnl_low({ep:.0f}<{SLOPE_PNL_MIN})'

    return True, ''


def _call_put_eval(direction: str, cp: str, sig: dict, g: dict) -> tuple[bool, str]:
    """
    Call/Put独立评估。根据方向和期权类型检查IV结构条件。
    """
    pct_m0    = sig.get('pct_iv_m0', float('nan'))
    pct_m1    = sig.get('pct_iv_m1', float('nan'))
    pct_slope = sig.get('pct_slope', float('nan'))
    iv_m0     = sig.get('iv_m0', 0.0)
    iv_m1     = sig.get('iv_m1', 0.0)

    if direction == 'sell_near':
        # sell_near：近月IV偏高（相对远月），需确认不是小概率噪声
        # iv_slope = iv_m0 / iv_m1；pct_slope = iv_m0/iv_m1的历史分位
        if not np.isnan(pct_slope):
            if cp == 'C':
                # Call端：确认IV倒挂（近高远低）处于历史高分位
                if pct_slope < SELL_CALL_SLOPE_PCT:
                    return False, f'sell_C_slope_pct_low({pct_slope:.1f}<{SELL_CALL_SLOPE_PCT})'
            else:  # Put
                # Put端：确认IV正斜率扩张处于历史高分位（put iv_m0通常>iv_m1，扩张更大）
                if pct_slope < SELL_PUT_SLOPE_PCT:
                    return False, f'sell_P_slope_pct_low({pct_slope:.1f}<{SELL_PUT_SLOPE_PCT})'

    else:  # buy_near
        # buy_near：近月IV偏低，需确认M0不处于历史高位（否则近月实际上贵）
        if cp == 'C':
            if not np.isnan(pct_m0) and pct_m0 > BUY_CALL_M0_PCT_MAX:
                return False, f'buy_C_m0_pct_high({pct_m0:.1f}>{BUY_CALL_M0_PCT_MAX})'
            # Slope P&L点数检查（IV差需足够覆盖成本）
            iv_diff = abs(iv_m1 - iv_m0)
            if iv_diff < SLOPE_PNL_POINTS_MIN / 100.0:   # 转换为小数
                return False, f'buy_C_iv_diff_small({iv_diff*100:.2f}%<{SLOPE_PNL_POINTS_MIN}bp)'

        else:  # Put
            # M0 Put IV 分位检查（不能偏高）
            if not np.isnan(pct_m0) and pct_m0 > BUY_PUT_M0_PCT_MAX:
                return False, f'buy_P_m0_pct_high({pct_m0:.1f}>{BUY_PUT_M0_PCT_MAX})'
            # M1 Put IV 分位检查（防空贵远月put风险）
            if not np.isnan(pct_m1) and pct_m1 > BUY_PUT_M1_PCT_MAX:
                return False, f'buy_P_m1_pct_high({pct_m1:.1f}>{BUY_PUT_M1_PCT_MAX})'

    return True, ''


def _check_gamma_budget(positions: dict, t: pd.Timestamp,
                        cp: str, K: int,
                        del_m0: pd.Timestamp, del_m1: pd.Timestamp,
                        direction: str) -> bool:
    """
    检查新仓位加入后是否超出日内Gamma损失预算（sell_near）
    或日内Theta消耗预算（buy_near）。
    """
    if direction == 'sell_near':
        # 当前组合净Gamma风险（元）
        total_gamma = 0.0
        for pk, pos in positions.items():
            pcp, pK, pdel_m0, pdel_m1 = pk
            if pos['direction'] != 'sell_near': continue
            gk_m0 = (t, pcp, pK, pdel_m0)
            gk_m1 = (t, pcp, pK, pdel_m1)
            pg_m0 = gamma_lk.get(gk_m0, 0.0)
            pg_m1 = gamma_lk.get(gk_m1, 0.0)
            net_g = abs(pg_m1 - pg_m0)
            total_gamma += net_g
        # 新仓净Gamma
        new_g_m0 = gamma_lk.get((t, cp, K, del_m0), 0.0)
        new_g_m1 = gamma_lk.get((t, cp, K, del_m1), 0.0)
        new_g    = abs(new_g_m1 - new_g_m0)
        gamma_loss = (total_gamma + new_g) * (GAMMA_MOVE_ASSUMPTION**2) / 2 * CONTRACT_MULT
        return gamma_loss <= GAMMA_BUDGET_DAILY

    else:  # buy_near：检查Theta日预算
        total_theta = 0.0
        for pk, pos in positions.items():
            pcp, pK, pdel_m0, pdel_m1 = pk
            if pos['direction'] != 'buy_near': continue
            gk_m0 = (t, pcp, pK, pdel_m0)
            gk_m1 = (t, pcp, pK, pdel_m1)
            th_m0 = abs(theta_lk.get(gk_m0, 0.0))
            th_m1 = abs(theta_lk.get(gk_m1, 0.0))
            total_theta += abs(th_m0 - th_m1) * CONTRACT_MULT
        new_th_m0 = abs(theta_lk.get((t, cp, K, del_m0), 0.0))
        new_th_m1 = abs(theta_lk.get((t, cp, K, del_m1), 0.0))
        new_theta = abs(new_th_m0 - new_th_m1) * CONTRACT_MULT
        return (total_theta + new_theta) <= THETA_BUDGET_DAILY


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
    rec   = {
        'open_time':            pos['open_time'],
        'close_time':           close_time,
        'close_date':           close_time.normalize(),
        'call_put':             cp,
        'K':                    K,
        'del_m0':               del_m0.date(),
        'del_m1':               del_m1.date(),
        'direction':            pos['direction'],
        'open_px_m0':           round(pos['open_px_m0'], 4),
        'open_px_m1':           round(pos['open_px_m1'], 4),
        'close_px_m0':          round(px_m0, 4),
        'close_px_m1':          round(px_m1, 4),
        'pnl_m0':               round(pnl_m0, 4),
        'pnl_m1':               round(pnl_m1, 4),
        'pnl_gross':            round(gross, 2),
        'commission':           comm,
        'pnl_net':              round(net, 2),
        'close_reason':         reason,
        'z_at_open':            round(pos['z_open'], 4),
        'iv_ratio_open':        round(pos['iv_ratio_open'], 6),
        'roll_mean_open':       round(pos['roll_mean_open'], 6),
        'roll_std_open':        round(pos['roll_std_open'], 6),
        'hold_minutes':         int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma':          sigma,
        'regime_at_open':       pos.get('regime_at_open', 'MID'),
        'regime_at_close':      regime,
        'open_delta_diff':      round(pos.get('open_delta_diff', float('nan')), 4),
        'capital_used':         round(pos['capital_used'], 2),
        'open_ticks_m0':        pos.get('open_ticks_m0', 0),
        'open_ticks_m1':        pos.get('open_ticks_m1', 0),
        'close_ticks_m0':       tk0,
        'close_ticks_m1':       tk1,
        # Greeks at open
        'open_gamma_m0':        round(pos.get('open_gamma_m0', float('nan')), 6),
        'open_gamma_m1':        round(pos.get('open_gamma_m1', float('nan')), 6),
        'open_theta_m0':        round(pos.get('open_theta_m0', float('nan')), 6),
        'open_vega_m0':         round(pos.get('open_vega_m0', float('nan')), 6),
        'open_tg_ratio':        round(pos.get('open_tg_ratio', float('nan')), 4),
        'open_exp_slope_pnl':   round(pos.get('open_exp_slope_pnl', float('nan')), 2),
        'open_pct_iv_m0':       round(pos.get('open_pct_iv_m0', float('nan')), 2),
        'open_pct_iv_m1':       round(pos.get('open_pct_iv_m1', float('nan')), 2),
        'open_pct_slope':       round(pos.get('open_pct_slope', float('nan')), 2),
        'greeks_filter_reason': pos.get('greeks_filter_reason', ''),
    }
    return rec, net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环（多σ并行）
# ══════════════════════════════════════════════════════════════
print(f'[7/8] 执行回测（σ={ENTRY_SIGMA_LIST}）...')

positions_all        = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all    = {s: set() for s in ENTRY_SIGMA_LIST}
theta_pending_all    = {s: set() for s in ENTRY_SIGMA_LIST}
tg_exit_pending_all  = {s: set() for s in ENTRY_SIGMA_LIST}   # theta/gamma退化
dd_exit_pending_all  = {s: set() for s in ENTRY_SIGMA_LIST}   # delta漂移
no_open_dates_all    = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all    = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all        = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash       = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used_all     = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_queue       = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_capital_all    = {s: {} for s in ENTRY_SIGMA_LIST}

regime_skip_count    = {s: {'HIGH': 0, 'MID': 0, 'LOW': 0} for s in ENTRY_SIGMA_LIST}
delta_skip_count     = {s: 0 for s in ENTRY_SIGMA_LIST}
greeks_skip_count    = {s: 0 for s in ENTRY_SIGMA_LIST}   # Greeks质量过滤拒绝
cp_eval_skip_count   = {s: 0 for s in ENTRY_SIGMA_LIST}   # Call/Put评估拒绝
gamma_budget_skip    = {s: 0 for s in ENTRY_SIGMA_LIST}   # Gamma预算拒绝
tg_exit_count        = {s: 0 for s in ENTRY_SIGMA_LIST}   # Theta/Gamma退化平仓
dd_exit_count        = {s: 0 for s in ENTRY_SIGMA_LIST}   # Delta漂移平仓


def _do_close(pk_set, reason_label, *,
              positions, cq, closed_trades, sigma, ms, t, cur_regime):
    """平仓一批持仓，返回批次净 PnL。"""
    done = []
    for pk in list(pk_set):
        if pk not in positions:
            pk_set.discard(pk); continue
        pos2 = positions[pk]
        cp2, K2, del_m0_2, del_m1_2 = pk
        if pos2['direction'] == 'sell_near':
            px0, tk0_ = _exec_buy(ms, cp2, K2, del_m0_2)
            px1, tk1_ = _exec_sell(ms, cp2, K2, del_m1_2)
        else:
            px0, tk0_ = _exec_sell(ms, cp2, K2, del_m0_2)
            px1, tk1_ = _exec_buy(ms, cp2, K2, del_m1_2)
        if px0 is not None and px1 is not None:
            done.append((pk, px0, px1, tk0_, tk1_, reason_label))

    batch_pnl = 0.0
    for pk, px0, px1, tk0_, tk1_, rr in done:
        pos2 = positions.pop(pk)
        pk_set.discard(pk)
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
        tg_pending    = tg_exit_pending_all[sigma]
        dd_pending    = dd_exit_pending_all[sigma]
        no_open_dates = no_open_dates_all[sigma]
        closed_trades = closed_trades_all[sigma]
        daily_pnl     = daily_pnl_all[sigma]
        cq            = cooldown_queue[sigma]
        min_pnl       = 0.0

        # ── 0: 解锁冷却资金 ──────────────────────────────
        while cq and cq[0][0] <= t:
            _, amt = cq.popleft()
            available_cash[sigma] += amt

        # ── A: 标记强平 / Theta时限 / Greeks退出条件 ────
        for pk, pos in positions.items():
            cp_pk, K_pk, del_m0_pk, del_m1_pk = pk

            # 强平窗口
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk)
                no_open_dates.add(dd_norm)

            # Theta时限
            if _is_theta_expired(pos, t):
                theta_pending.add(pk)

            # Theta/Gamma退化监控（仅当Greeks数据可用）
            if HAS_GAMMA and HAS_THETA and pk not in force_pending and pk not in theta_pending:
                g_now = _net_greeks(t, cp_pk, K_pk, del_m0_pk, del_m1_pk, pos['direction'])
                tg_now = _theta_gamma_ratio(g_now)
                if abs(g_now['net_gamma']) > 1e-10 and tg_now > EXIT_TG_RATIO:
                    tg_pending.add(pk)

            # Delta漂移监控
            if HAS_DELTA and pk not in force_pending and pk not in theta_pending:
                d_now = delta_lk.get((t, cp_pk, K_pk, del_m0_pk), float('nan'))
                d_open = pos.get('open_delta_m0', float('nan'))
                if not np.isnan(d_now) and not np.isnan(d_open):
                    if abs(d_now - d_open) > DELTA_DRIFT_EXIT:
                        dd_pending.add(pk)

        # ── B: 各种平仓 ─────────────────────────────────
        close_kwargs = dict(positions=positions, cq=cq,
                            closed_trades=closed_trades,
                            sigma=sigma, ms=ms, t=t, cur_regime=cur_regime)
        min_pnl += _do_close(force_pending, 'force_close', **close_kwargs)
        min_pnl += _do_close(theta_pending, 'theta_expire', **close_kwargs)

        # Theta/Gamma退化平仓（记录计数）
        tg_n_before = len(tg_pending)
        min_pnl += _do_close(tg_pending, 'tg_deteriorate', **close_kwargs)
        tg_exit_count[sigma] += tg_n_before - len(tg_pending)

        # Delta漂移平仓
        dd_n_before = len(dd_pending)
        min_pnl += _do_close(dd_pending, 'delta_drift', **close_kwargs)
        dd_exit_count[sigma] += dd_n_before - len(dd_pending)

        # ── C: 信号平仓（IV回归） ────────────────────────
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending or pk in theta_pending: continue
            if pk in tg_pending or pk in dd_pending: continue
            cp  = pk[0]
            sig = signal_lk.get((t, cp))
            if sig is None: continue
            z_exit = (sig['iv_ratio'] - sig['roll_mean_base']) / sig['roll_std_base']
            if abs(z_exit) <= EXIT_ZSCORE:
                sig_close.append(pk)

        for pk in sig_close:
            pos = positions.pop(pk)
            force_pending.discard(pk); theta_pending.discard(pk)
            tg_pending.discard(pk);    dd_pending.discard(pk)
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px_m0, tk0 = _exec_buy(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 0
                px_m1, tk1 = _exec_sell(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 0
            else:
                px_m0, tk0 = _exec_sell(ms, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 0
                px_m1, tk1 = _exec_buy(ms, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 0
            imm, cool = _capital_close_delta(pos, px_m0, px_m1)
            capital_used_all[sigma] -= pos['capital_used']
            available_cash[sigma]   += imm
            if cool > 0 and COOLDOWN_MIN > 0:
                cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
            else:
                available_cash[sigma] += cool
            rec, net = _make_record(pos, t, pk, px_m0, px_m1,
                                    'signal_revert', sigma, tk0, tk1, cur_regime)
            closed_trades.append(rec)
            min_pnl += net

        # ── D: 新开仓 ─────────────────────────────────────
        if not rcfg['open_allowed']:
            daily_pnl[t_date]                = daily_pnl.get(t_date, 0.0) + min_pnl
            daily_capital_all[sigma][t_date] = capital_used_all[sigma]
            continue

        eff_sigma = sigma * rcfg['sigma_mult']

        for cp in ['C', 'P']:
            sig_base = signal_lk.get((t, cp))
            if sig_base is None: continue
            z_raw = sig_base['z_base']
            if abs(z_raw) < eff_sigma: continue

            direction = 'buy_near' if z_raw > 0 else 'sell_near'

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

                # ── ① Delta 差值过滤 ───────────────────
                delta_diff = float('nan')
                d_m0       = float('nan')
                if DELTA_DIFF_MAX is not None and HAS_DELTA:
                    d_m0 = delta_lk.get((t, cp, K, del_m0), float('nan'))
                    d_m1 = delta_lk.get((t, cp, K, del_m1), float('nan'))
                    if not (np.isnan(d_m0) or np.isnan(d_m1)):
                        delta_diff = abs(d_m1 - d_m0)
                        if delta_diff > DELTA_DIFF_MAX:
                            delta_skip_count[sigma] += 1; continue

                # ── ② Greeks 质量检查 ──────────────────
                g = _net_greeks(t, cp, K, del_m0, del_m1, direction)
                gq_ok, gq_reason = _greeks_quality_check(direction, sig_base, g)
                if not gq_ok:
                    greeks_skip_count[sigma] += 1; continue

                # ── ③ Call/Put 独立评估 ────────────────
                cp_ok, cp_reason = _call_put_eval(direction, cp, sig_base, g)
                if not cp_ok:
                    cp_eval_skip_count[sigma] += 1; continue

                # ── ④ Gamma/Theta 预算检查 ─────────────
                if not _check_gamma_budget(positions, t, cp, K, del_m0, del_m1, direction):
                    gamma_budget_skip[sigma] += 1; continue

                # ── 执行价格 ─────────────────────────────
                if direction == 'sell_near':
                    px_m0, tk0 = _exec_sell(ms, cp, K, del_m0)
                    px_m1, tk1 = _exec_buy(ms, cp, K, del_m1)
                else:
                    px_m0, tk0 = _exec_buy(ms, cp, K, del_m0)
                    px_m1, tk1 = _exec_sell(ms, cp, K, del_m1)

                if px_m0 is None or px_m1 is None: continue

                # ── 资金约束 ─────────────────────────────
                cap_needed = _capital_open(direction, px_m0, px_m1)
                if cap_needed > available_cash[sigma]: continue

                available_cash[sigma]   -= cap_needed
                capital_used_all[sigma] += cap_needed

                tg_open = _theta_gamma_ratio(g)
                ep_open = _expected_slope_pnl(sig_base, g, direction)

                positions[pk] = {
                    'direction':          direction,
                    'open_time':          t,
                    'del_m0':             del_m0,
                    'del_m1':             del_m1,
                    'open_px_m0':         px_m0,
                    'open_px_m1':         px_m1,
                    'z_open':             z_raw,
                    'iv_ratio_open':      sig_base['iv_ratio'],
                    'roll_mean_open':     sig_base['roll_mean_base'],
                    'roll_std_open':      sig_base['roll_std_base'],
                    'open_ticks_m0':      tk0,
                    'open_ticks_m1':      tk1,
                    'capital_used':       cap_needed,
                    'regime_at_open':     cur_regime,
                    'open_delta_diff':    delta_diff,
                    'open_delta_m0':      d_m0,        # 用于Delta漂移监控
                    # Greeks at open
                    'open_gamma_m0':      g['g_m0'],
                    'open_gamma_m1':      g['g_m1'],
                    'open_theta_m0':      g['th_m0'],
                    'open_vega_m0':       g['v_m0'],
                    'open_tg_ratio':      tg_open,
                    'open_exp_slope_pnl': ep_open,
                    'open_pct_iv_m0':     sig_base.get('pct_iv_m0', float('nan')),
                    'open_pct_iv_m1':     sig_base.get('pct_iv_m1', float('nan')),
                    'open_pct_slope':     sig_base.get('pct_slope', float('nan')),
                    'greeks_filter_reason': '',  # passed all checks
                }
                break

        daily_pnl[t_date]                = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_capital_all[sigma][t_date] = capital_used_all[sigma]


# ── 期末清仓 ──────────────────────────────────────────────────
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    if not positions_all[sigma]: continue
    print(f'  ⚠ σ={sigma}: 期末 {len(positions_all[sigma])} 笔未平仓，强制清仓')
    for pk, pos in list(positions_all[sigma].items()):
        cp, K, del_m0, del_m1 = pk
        if pos['direction'] == 'sell_near':
            px0, tk0 = _exec_buy(ms_last, cp, K, del_m0)
            if px0 is None: px0, tk0 = pos['open_px_m0'], 0
            px1, tk1 = _exec_sell(ms_last, cp, K, del_m1)
            if px1 is None: px1, tk1 = pos['open_px_m1'], 0
        else:
            px0, tk0 = _exec_sell(ms_last, cp, K, del_m0)
            if px0 is None: px0, tk0 = pos['open_px_m0'], 0
            px1, tk1 = _exec_buy(ms_last, cp, K, del_m1)
            if px1 is None: px1, tk1 = pos['open_px_m1'], 0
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
    print(f'  σ={sigma}: '
          f'Delta跳过={delta_skip_count[sigma]}  '
          f'Greeks质量={greeks_skip_count[sigma]}  '
          f'CP评估={cp_eval_skip_count[sigma]}  '
          f'Gamma预算={gamma_budget_skip[sigma]}  '
          f'Regime(H/M/L)=({regime_skip_count[sigma]["HIGH"]}/'
          f'{regime_skip_count[sigma]["MID"]}/{regime_skip_count[sigma]["LOW"]})  '
          f'TG退化平仓={tg_exit_count[sigma]}  '
          f'Delta漂移平仓={dd_exit_count[sigma]}')


# ══════════════════════════════════════════════════════════════
#  8. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[8/8] 统计与输出...')

SIGMA_COLORS = {1.0: '#7c3aed', 1.5: '#2563eb', 2.0: '#16a34a',
                2.5: '#16a34a', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows   = []
all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}

params_snap = {
    'ROLLING_WIN': ROLLING_WIN, 'MIN_PERIODS': MIN_PERIODS,
    'ENTRY_SIGMA_LIST': str(ENTRY_SIGMA_LIST), 'EXIT_ZSCORE': EXIT_ZSCORE,
    'KS_LO': KS_LO, 'KS_HI': KS_HI,
    'TICK_SIZE': TICK_SIZE, 'CONTRACT_MULT': CONTRACT_MULT,
    'MIN_VOLUME_M0': MIN_VOLUME_M0, 'NO_OPEN_DAYS': NO_OPEN_DAYS,
    'FORCE_CLOSE_DAYS': FORCE_CLOSE_DAYS,
    'MAX_POSITIONS': MAX_POSITIONS, 'COMMISSION_PER_LEG': COMMISSION_PER_LEG,
    'INITIAL_CAPITAL': INITIAL_CAPITAL, 'MARGIN_RATIO': MARGIN_RATIO,
    'COOLDOWN_MIN': COOLDOWN_MIN,
    'DELTA_DIFF_MAX': DELTA_DIFF_MAX,
    'THETA_MAX_HOLD_DIR': THETA_MAX_HOLD_DIR,
    'THETA_MAX_HOLD_MINUTES': THETA_MAX_HOLD_MINUTES,
    'REGIME_ENABLED': REGIME_ENABLED,
    # Greeks filters
    'SELL_TG_MIN': SELL_TG_MIN, 'BUY_TG_MAX': BUY_TG_MAX,
    'SLOPE_PNL_MIN': SLOPE_PNL_MIN,
    'IV_HIST_WINDOW': IV_HIST_WINDOW,
    'SELL_CALL_SLOPE_PCT': SELL_CALL_SLOPE_PCT,
    'SELL_PUT_SLOPE_PCT': SELL_PUT_SLOPE_PCT,
    'BUY_CALL_M0_PCT_MAX': BUY_CALL_M0_PCT_MAX,
    'BUY_PUT_M0_PCT_MAX': BUY_PUT_M0_PCT_MAX,
    'BUY_PUT_M1_PCT_MAX': BUY_PUT_M1_PCT_MAX,
    'SLOPE_PNL_POINTS_MIN': SLOPE_PNL_POINTS_MIN,
    'GAMMA_MOVE_ASSUMPTION': GAMMA_MOVE_ASSUMPTION,
    'GAMMA_BUDGET_DAILY': GAMMA_BUDGET_DAILY,
    'THETA_BUDGET_DAILY': THETA_BUDGET_DAILY,
    'EXIT_TG_RATIO': EXIT_TG_RATIO,
    'DELTA_DRIFT_EXIT': DELTA_DRIFT_EXIT,
    'execution': 'bid1/ask1 直接穿越（买用ask1，卖用bid1）',
    'run_ts':    RUN_TS,
    'data_dir':  str(DATA_DIR),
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
    drawdown = cum_pnl - cum_pnl.cummax()
    max_dd   = drawdown.min()
    non_zero = pnl_ts[pnl_ts != 0]
    sharpe   = (non_zero.mean() / non_zero.std() * np.sqrt(252)
                if len(non_zero) > 1 and non_zero.std() > 0 else 0)

    cap_ts  = (pd.Series(daily_capital_all[sigma]).sort_index()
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

    # 按平仓原因统计
    reason_stat = trades_df.groupby('close_reason')['pnl_net'].agg(['count','sum',
                  lambda x: (x>0).mean()]).rename(columns={'<lambda_0>':'wr'})

    all_trades_dfs[sigma] = trades_df
    all_pnl_ts[sigma]     = (pnl_ts, cum_pnl, drawdown, cum_pnl.cummax())
    all_cap_ts[sigma]     = cap_ts

    summary_rows.append({
        'sigma': sigma, 'n_trades': len(trades_df),
        'total_pnl': total_pnl, 'win_rate': win_rate,
        'sharpe': sharpe, 'max_dd': max_dd, 'max_cap': max_cap,
        'ann_ret_cap': ann_ret_cap, 'ann_ret_init': ann_ret_init,
        'tick_cost': tick_cost,
        'delta_skip': delta_skip_count[sigma],
        'greeks_skip': greeks_skip_count[sigma],
        'cp_eval_skip': cp_eval_skip_count[sigma],
        'gamma_budget_skip': gamma_budget_skip[sigma],
        'tg_exit': tg_exit_count[sigma],
        'dd_exit': dd_exit_count[sigma],
    })

    sep = '=' * 72
    print(f'\n{sep}')
    print(f' Backtest 4.4  |  σ={sigma}  |  run={RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  Margin折扣{MARGIN_RATIO}  冷却{COOLDOWN_MIN}min')
    print(f'  执行：买用ask1，卖用bid1（全主动穿越）')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} P{(trades_df["call_put"]=="P").sum()})  '
          f'(买近{(trades_df["direction"]=="buy_near").sum()} 卖近{(trades_df["direction"]=="sell_near").sum()})')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}  tick：{tick_cost:,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}（{max_cap/INITIAL_CAPITAL*100:.1f}%）  '
          f'年化(峰)：{ann_ret_cap:.1f}%  年化(初)：{ann_ret_init:.2f}%')
    print(f'  过滤：Delta={delta_skip_count[sigma]}  '
          f'Greeks质量={greeks_skip_count[sigma]}  '
          f'CP评估={cp_eval_skip_count[sigma]}  '
          f'Gamma预算={gamma_budget_skip[sigma]}')
    print(f'  持仓退出：TG退化={tg_exit_count[sigma]}  Delta漂移={dd_exit_count[sigma]}')
    print('\n  按平仓原因：')
    print(reason_stat.to_string())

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

    col_order = [
        'open_time','close_time','close_date','call_put','K','direction',
        'del_m0','del_m1','hold_minutes','close_reason',
        'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
        'pnl_m0','pnl_m1','pnl_gross','commission','pnl_net',
        'z_at_open','iv_ratio_open','roll_mean_open','roll_std_open',
        'entry_sigma','regime_at_open','regime_at_close',
        'open_delta_diff','capital_used',
        'open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1',
        'open_gamma_m0','open_gamma_m1','open_theta_m0','open_vega_m0',
        'open_tg_ratio','open_exp_slope_pnl',
        'open_pct_iv_m0','open_pct_iv_m1','open_pct_slope',
        'greeks_filter_reason',
    ]
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values('open_time').to_csv(
        _out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig'
    )
    cap_df                    = cap_ts.reset_index()
    cap_df.columns            = ['date','capital_used']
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
#  图1：净值曲线 + IV Ratio + Greeks分析 + Regime
# ══════════════════════════════════════════════════════════════
n_panels = 6 if (REGIME_ENABLED and vov_series is not None) else 5
heights  = [3, 1.5, 1.2, 1.2, 1.2] if n_panels == 5 else [3, 1.5, 1.2, 1.2, 1.0, 1.2]
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                           gridspec_kw={'height_ratios': heights})
fig1.suptitle(
    f'Backtest 4.4  |  IV Ratio均值回归 + Greeks过滤 + Gamma预算  |  {RUN_TS}\n'
    f'执行:bid/ask直接穿越  Gamma预算:{GAMMA_BUDGET_DAILY/1e4:.1f}万  '
    f'Theta预算:{THETA_BUDGET_DAILY/1e4:.1f}万  σ={ENTRY_SIGMA_LIST}',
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
    pnl_ts_, *_ = all_pnl_ts[sigma]
    mo = pnl_ts_.resample('ME').sum() / 1e4
    ax_mo.plot(mo.index, mo.values, color=SIGMA_COLORS.get(sigma,'gray'),
               lw=1.2, marker='o', markersize=3)
ax_mo.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_mo.set_ylabel('月度P&L（万）'); ax_mo.set_title('(b) 月度P&L', fontsize=10)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30); ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[2]; ax_cap.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_cap_ts: continue
    cap = all_cap_ts[sigma]
    ax_cap.fill_between(cap.index, 0, cap.values/1e4, alpha=0.2, color=SIGMA_COLORS.get(sigma,'gray'))
    ax_cap.plot(cap.index, cap.values/1e4, color=SIGMA_COLORS.get(sigma,'gray'), lw=1.0)
ax_cap.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.6)
ax_cap.set_ylabel('资金占用（万）'); ax_cap.set_title('(c) 资金占用', fontsize=10)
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

# Greeks面板：Theta/Gamma比率（开仓时）
ax_tg = axes[4]; ax_tg.set_facecolor('#f9fafb')
ref_sigma = ENTRY_SIGMA_LIST[0]
if ref_sigma in all_trades_dfs:
    tdf = all_trades_dfs[ref_sigma]
    if 'open_tg_ratio' in tdf.columns:
        buy_n  = tdf[tdf['direction']=='buy_near']
        sell_n = tdf[tdf['direction']=='sell_near']
        if not buy_n.empty:
            ax_tg.scatter(buy_n['open_time'], buy_n['open_tg_ratio'],
                          c='#2563eb', s=10, alpha=0.5, label='买近开仓TG比率')
        if not sell_n.empty:
            ax_tg.scatter(sell_n['open_time'], sell_n['open_tg_ratio'],
                          c='#dc2626', s=10, alpha=0.5, label='卖近开仓TG比率')
        ax_tg.axhline(BUY_TG_MAX,  color='#2563eb', lw=1.0, ls=':',
                      label=f'买近阈值={BUY_TG_MAX}')
        ax_tg.axhline(SELL_TG_MIN, color='#dc2626', lw=1.0, ls=':',
                      label=f'卖近阈值={SELL_TG_MIN}')
        ax_tg.axhline(EXIT_TG_RATIO, color='#e67e22', lw=1.0, ls='--',
                      label=f'退出阈值={EXIT_TG_RATIO}')
ax_tg.set_ylabel('|θ_net|/γ_net'); ax_tg.legend(fontsize=8)
ax_tg.set_title(f'(e) 开仓Theta/Gamma效率比（σ={ref_sigma}）', fontsize=9)
ax_tg.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_tg.tick_params(axis='x', rotation=30); ax_tg.grid(True, alpha=0.2, ls='--')
ax_tg.set_ylim(bottom=0)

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
#  图2：多维度分析（每个σ）
# ══════════════════════════════════════════════════════════════
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs: continue
    trades_df = all_trades_dfs[sigma].sort_values('close_time').reset_index(drop=True)
    trades_df['cum_pnl']  = trades_df['pnl_net'].cumsum()
    trades_df['trade_no'] = range(1, len(trades_df)+1)
    pnl_ts_, cum_pnl, drawdown, roll_max = all_pnl_ts[sigma]
    cap_ts = all_cap_ts[sigma]
    r      = next((x for x in summary_rows if x['sigma']==sigma), {})
    clr    = SIGMA_COLORS.get(sigma, 'gray')

    fig2 = plt.figure(figsize=(22, 22))
    fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(4, 3, figure=fig2, hspace=0.5, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.05)
    regime_colors = {'LOW':'#16a34a','MID':'#2563eb','HIGH':'#dc2626'}
    dir_colors    = {'buy_near':'#2563eb','sell_near':'#dc2626'}

    # ① 累积净值（按平仓原因标色）
    ax1 = fig2.add_subplot(gs[0, :]); ax1.set_facecolor('#fdfdfd')
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']>=0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']<0, alpha=0.2, color=C_RED)
    ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
    reason_markers = {
        'signal_revert': 'o', 'force_close': '^',
        'theta_expire': 's', 'tg_deteriorate': 'D',
        'delta_drift': 'P', 'end_of_data': 'x'
    }
    for _, row in trades_df.iterrows():
        mc  = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk  = reason_markers.get(row['close_reason'], 'o')
        rc  = dir_colors.get(row.get('direction', 'sell_near'), C_GRAY)
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc, marker=mk,
                    s=18, zorder=6, alpha=0.65, edgecolors=rc, linewidths=0.8)
    ax1.set_title(
        f'Backtest 4.4 σ={sigma} | 净利={r.get("total_pnl",0):+,.0f}元  '
        f'胜率={r.get("win_rate",0):.1%}  Sharpe={r.get("sharpe",0):.3f}  '
        f'年化(峰)={r.get("ann_ret_cap",0):.1f}%\n'
        f'Greeks过滤={r.get("greeks_skip",0)}  CP评估={r.get("cp_eval_skip",0)}  '
        f'Gamma预算={r.get("gamma_budget_skip",0)}  '
        f'TG退化={r.get("tg_exit",0)}  Delta漂移={r.get("dd_exit",0)}',
        fontsize=9, fontweight='bold')
    ax1.set_xlabel('交易笔序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[
        mpatches.Patch(color=C_GREEN,   alpha=0.7, label='盈'),
        mpatches.Patch(color=C_RED,     alpha=0.7, label='亏'),
        plt.scatter([],[],marker='o',c=C_GRAY,s=14,label='信号平仓'),
        plt.scatter([],[],marker='^',c=C_GRAY,s=25,label='强平'),
        plt.scatter([],[],marker='D',c=C_GRAY,s=20,label='TG退化'),
        plt.scatter([],[],marker='P',c=C_GRAY,s=20,label='Delta漂移'),
        mpatches.Patch(color='#2563eb', alpha=0.7, label='买近'),
        mpatches.Patch(color='#dc2626', alpha=0.7, label='卖近'),
    ], fontsize=8, loc='upper left')

    # ② 持仓时间分布
    ax2 = fig2.add_subplot(gs[1, 0]); ax2.set_facecolor('#fdfdfd')
    ax2.hist(trades_df['hold_minutes'], bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax2.set_title('持仓时间分布（分钟）', fontsize=9)
    ax2.set_xlabel('持仓分钟数'); ax2.set_ylabel('笔数')
    ax2.grid(True, alpha=0.2, ls='--')

    # ③ 单笔P&L分布
    ax3 = fig2.add_subplot(gs[1, 1]); ax3.set_facecolor('#fdfdfd')
    ax3.hist(trades_df['pnl_net'], bins=40, color=clr, alpha=0.7, edgecolor='white')
    ax3.axvline(0, color='black', lw=1.2, ls='--')
    ax3.set_title('单笔净P&L分布', fontsize=9)
    ax3.set_xlabel('净P&L（元）'); ax3.set_ylabel('笔数')
    ax3.grid(True, alpha=0.2, ls='--')

    # ④ 按方向 P&L 分布
    ax4 = fig2.add_subplot(gs[1, 2]); ax4.set_facecolor('#fdfdfd')
    for d, c_d in [('buy_near','#2563eb'), ('sell_near','#dc2626')]:
        sub = trades_df[trades_df['direction']==d]['pnl_net']
        if not sub.empty:
            ax4.hist(sub, bins=30, color=c_d, alpha=0.6, edgecolor='white', label=d)
    ax4.axvline(0, color='black', lw=1.2, ls='--')
    ax4.set_title('买近 vs 卖近 P&L分布', fontsize=9)
    ax4.set_xlabel('净P&L（元）'); ax4.set_ylabel('笔数')
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.2, ls='--')

    # ⑤ 开仓TG比率 vs P&L
    ax5 = fig2.add_subplot(gs[2, 0]); ax5.set_facecolor('#fdfdfd')
    if 'open_tg_ratio' in trades_df.columns:
        valid = trades_df[trades_df['open_tg_ratio'].notna() & (trades_df['open_tg_ratio'] < 50)]
        colors_tg = [C_GREEN if v > 0 else C_RED for v in valid['pnl_net']]
        ax5.scatter(valid['open_tg_ratio'], valid['pnl_net'],
                    c=colors_tg, s=12, alpha=0.5)
        ax5.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
        ax5.axvline(EXIT_TG_RATIO, color='#e67e22', lw=1.0, ls=':', alpha=0.8,
                    label=f'退出线={EXIT_TG_RATIO}')
    ax5.set_title('开仓TG比率 vs 净P&L', fontsize=9)
    ax5.set_xlabel('|θ_net|/γ_net（开仓时）'); ax5.set_ylabel('净P&L（元）')
    ax5.legend(fontsize=8); ax5.grid(True, alpha=0.2, ls='--')

    # ⑥ 预期Slope P&L vs 实际P&L
    ax6 = fig2.add_subplot(gs[2, 1]); ax6.set_facecolor('#fdfdfd')
    if 'open_exp_slope_pnl' in trades_df.columns:
        valid = trades_df[trades_df['open_exp_slope_pnl'].notna()]
        ax6.scatter(valid['open_exp_slope_pnl'], valid['pnl_net'],
                    c=[C_GREEN if v > 0 else C_RED for v in valid['pnl_net']],
                    s=12, alpha=0.5)
        ax6.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
        ax6.axvline(SLOPE_PNL_MIN, color='#e67e22', lw=1.0, ls=':',
                    label=f'入场门槛={SLOPE_PNL_MIN}元')
        mn = valid['open_exp_slope_pnl'].min()
        mx = valid['open_exp_slope_pnl'].max()
        ax6.plot([mn, mx], [mn, mx], color='gray', lw=0.8, ls='--', alpha=0.4, label='1:1线')
    ax6.set_title('预期Slope P&L vs 实际P&L', fontsize=9)
    ax6.set_xlabel('预期Slope P&L（元，开仓时）'); ax6.set_ylabel('实际净P&L（元）')
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.2, ls='--')

    # ⑦ IV分位数 vs P&L（M0）
    ax7 = fig2.add_subplot(gs[2, 2]); ax7.set_facecolor('#fdfdfd')
    if 'open_pct_iv_m0' in trades_df.columns:
        valid = trades_df[trades_df['open_pct_iv_m0'].notna()]
        for d, c_d in [('buy_near','#2563eb'), ('sell_near','#dc2626')]:
            sub = valid[valid['direction']==d]
            if not sub.empty:
                ax7.scatter(sub['open_pct_iv_m0'], sub['pnl_net'],
                            c=c_d, s=12, alpha=0.45, label=d)
        ax7.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax7.set_title('M0 IV分位数 vs 净P&L', fontsize=9)
    ax7.set_xlabel('M0 IV历史分位(%，正态近似)'); ax7.set_ylabel('净P&L（元）')
    ax7.legend(fontsize=8); ax7.grid(True, alpha=0.2, ls='--')

    # ⑧ 回撤时序
    ax8 = fig2.add_subplot(gs[3, :2]); ax8.set_facecolor('#fdfdfd')
    ax8.fill_between(drawdown.index, drawdown.values/1e4, 0, color=C_RED, alpha=0.4)
    ax8.plot(drawdown.index, drawdown.values/1e4, color=C_RED, lw=1.0)
    ax8.set_ylabel('回撤（万元）'); ax8.set_title('(h) 日度回撤曲线', fontsize=9)
    ax8.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax8.tick_params(axis='x', rotation=30); ax8.grid(True, alpha=0.2, ls='--')

    # ⑨ 按月盈亏热力图
    ax9 = fig2.add_subplot(gs[3, 2]); ax9.set_facecolor('#fdfdfd')
    mo_pnl = pnl_ts_.resample('ME').sum()
    mo_vals = mo_pnl.values / 1e4
    colors_mo = [C_GREEN if v >= 0 else C_RED for v in mo_vals]
    ax9.bar(range(len(mo_vals)), mo_vals, color=colors_mo, alpha=0.7)
    ax9.axhline(0, color='black', lw=0.8, ls='--')
    ax9.set_title('月度P&L（万元）', fontsize=9); ax9.set_ylabel('万元')
    ax9.set_xticks(range(len(mo_vals)))
    ax9.set_xticklabels([str(p)[:7] for p in mo_pnl.index], rotation=90, fontsize=6)
    ax9.grid(True, alpha=0.2, ls='--')

    plt.suptitle(
        f'Backtest 4.4  σ={sigma}  |  {all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}  '
        f'|  {RUN_TS}',
        fontsize=10, fontweight='bold', y=0.995
    )
    plt.tight_layout()
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), bbox_inches='tight', dpi=150)
    plt.close(fig2)
    print(f'  → {_out(f"analysis_{sigma}sigma.png").name}')

# 汇总表
if summary_rows:
    pd.DataFrame(summary_rows).to_csv(_out('summary.csv'), index=False, encoding='utf-8-sig')
    print(f'\n  → {_out("summary.csv").name}')

print(f'\n[完成] 所有结果已输出到：{OUT_DIR}')
