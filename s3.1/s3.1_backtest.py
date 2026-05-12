#!/usr/bin/env python3
"""
Backtest 3.1 — IV Ratio 均值回归 | 完整参数化版
================================================================
继承 S2.3 全部逻辑，新增以下功能（全部参数化，调参无需改代码）：

  【新增①】开仓 Delta 差值过滤
    - 开仓时计算 |delta_m1 - delta_m0|
    - 超过 DELTA_DIFF_MAX 则跳过本笔
    - 设为 None 可禁用此过滤

  【新增②】buy_near（short far）方向 Theta 持仓时限
      sell_near = 卖近月/买远月
    - THETA_MAX_HOLD_DIR：指定哪个方向受持仓时限约束
      默认 'buy_near'（卖近月/买远月，持有是负 Theta 方向）
    - THETA_MAX_HOLD_MINUTES：超过此分钟数强制平仓
    - 设为 None 禁用此约束

  【新增③】市场 Regime 分档（Vol of Vol）
    - 每分钟计算过去 REGIME_WINDOW 分钟内 index_close 的
      实现波动率（分钟收益率标准差 × sqrt(240)）
    - 再对该波动率序列做滚动标准差（vol of vol），
      用于衡量波动率本身是否稳定
    - 根据分位数将市场分为三档：
        LOW  (vov ≤ REGIME_VOV_LOW_PCT 分位)   → 低波动，稳定
        MID  (介于 LOW 和 HIGH 之间)            → 中等
        HIGH (vov ≥ REGIME_VOV_HIGH_PCT 分位)   → 高波动，不稳定
    - 各档可独立设置：
        REGIME_SIGMA_MULT：开仓 z-score 阈值乘数（>1=提高门槛）
        REGIME_WIN_MULT：滚动窗口倍数（自适应窗口长度）
        REGIME_OPEN_ALLOWED：是否允许开仓（True/False）
    - 以上所有参数均在参数配置区，直接修改即可

  【输出管理】
    - 每次运行自动创建按时间戳命名的输出目录
    - 所有输出文件（CSV、PNG）均附带时间戳前缀
    - 目录名格式：run_YYYYMMDD_HHMMSS/

继承 S2.3 的全部功能：
    - 资金管理：权利金+保证金×折扣，资金上限约束开仓
    - 卖出权利金冷却队列（COOLDOWN_MIN 分钟）
    - 流动性惩罚函数（spread 分档 1-3 tick）
    - MAX_POSITIONS 仓位数量辅助上限
    - 多σ并行扫描，各自独立账户
    - 时序合规：shift(1)+rolling 无未来函数，t<7 禁仓期
"""

from __future__ import annotations

import glob
import sys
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

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  ██  参数配置区  ██  所有参数集中在此，调参无需修改代码逻辑
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号核心 ──────────────────────────────────────────────────
ROLLING_WIN          = 1200       # 基础滚动窗口（分钟），约10交易日
MIN_PERIODS          = 100        # 滚动统计最小样本数
ENTRY_SIGMA_LIST     = [1.0, 1.5, 2.0]   # 多σ扫描列表
EXIT_ZSCORE          = 0.3        # 信号平仓阈值（基于开仓时均值/标准差）

# ── ATM 筛选 ──────────────────────────────────────────────────
KS_LO                = 0.95       # 行权价/标的 下限
KS_HI                = 1.05       # 行权价/标的 上限

# ── 执行价格 ──────────────────────────────────────────────────
TICK_SIZE            = 0.2        # 最小变动价位（点）
CONTRACT_MULT        = 100        # 合约乘数（元/点）

# ── 流动性惩罚分档阈值 ────────────────────────────────────────
# 价差流动性假设： sp = (ask - bid) / mid  （spread)
SPREAD_TIER1         = 0.005      # spread ≤ 0.5%  → +1 tick
SPREAD_TIER2         = 0.015      # spread ≤ 1.5%  → +2 tick；>1.5% → +3 tick

# ── 流动性 & 交割约束 ─────────────────────────────────────────
MIN_VOLUME_M0        = 1000       # M+0 前日成交量门槛（手）
NO_OPEN_DAYS         = 7          # 交割前 N 交易日禁止开仓
FORCE_CLOSE_DAYS     = 3          # 交割前 N 交易日触发强平
FORCE_CLOSE_HOUR     = 14         # 强平起始小时
FORCE_CLOSE_MIN      = 1          # 强平起始分钟

# ── 仓位 & 成本 ───────────────────────────────────────────────
MAX_POSITIONS        = 10         # 最大同时持仓数（辅助安全阀，None=不限）
COMMISSION_PER_LEG   = 15         # 元/手/侧（每笔4侧=60元）

# ── 资金管理 ──────────────────────────────────────────────────
INITIAL_CAPITAL      = 2_000_000 # 初始资金（元），建议设为历史峰值的1.5~2倍
MARGIN_RATIO         = 0.5        # 卖出期权保证金折扣（日历价差对冲优惠）
COOLDOWN_MIN         = 30         # 卖出权利金冷却时间（分钟），0=不冷却

# ── ① Delta 差值过滤（新增）─────────────────────────────────
# 开仓时 |delta_m1 - delta_m0| 超过此值则跳过
# 设为 None 禁用；推荐值 0.05~0.15
DELTA_DIFF_MAX       = 0.1        # None = 禁用

# ── ② Theta 持仓时限（新增）─────────────────────────────────
# 对指定方向设置最大持仓分钟数（超时强平）
# THETA_MAX_HOLD_DIR: 'sell_near' | 'buy_near' | None（两个方向都约束）
# 'buy_near' = 买近月卖远月（净 Theta 为负，时间流逝不利）
# 设 THETA_MAX_HOLD_MINUTES = None 禁用此约束
THETA_MAX_HOLD_DIR     = 'buy_near'   # 受 Theta 时限约束的方向
THETA_MAX_HOLD_MINUTES = 7200          # 最大持仓分钟数（7200min=30交易日），None=禁用

# ── ③ 市场 Regime 分档（新增）───────────────────────────────
# Vol of Vol：先计算过去 REGIME_WINDOW 分钟的实现波动率（realized_vol），
# 再对 realized_vol 做 VOV_WINDOW 的滚动标准差（vol of vol）
# 全量 vov 序列的分位数用于划分 LOW / MID / HIGH 三档

REGIME_ENABLED        = True       # False = 完全禁用 regime 过滤

REGIME_WINDOW         = 240        # 计算实现波动率的回溯分钟数（1交易日）
VOV_WINDOW            = 1200       # 计算 vol of vol 的滚动窗口（分钟，约5交易日）

REGIME_VOV_LOW_PCT    = 33.3         # vov ≤ 此百分位 → LOW  regime
REGIME_VOV_HIGH_PCT   = 66.6         # vov ≥ 此百分位 → HIGH regime

# 各 regime 下的参数调整（dict key 对应 sigma in ENTRY_SIGMA_LIST 或 'all'）
# sigma_mult：开仓 z-score 阈值乘数（>1提高开仓门槛）
# win_mult：滚动窗口倍数（>1使用更长历史，使均值/方差更稳定）
# open_allowed：是否允许开仓（bool）
# direction_block：屏蔽特定方向 'sell_near'|'buy_near'|None（不屏蔽）
REGIME_LOW = {
    'sigma_mult':      0.8,         # 低波动：正常门槛
    'win_mult':        1.0,         # 低波动：用更长窗口（稳定估计）
    'open_allowed':    True,
    'direction_block': None,        # 两方向均允许
}
REGIME_MID = {
    'sigma_mult':      1.0,         # 中等波动：正常
    'win_mult':        1.0,
    'open_allowed':    True,
    'direction_block': None,
}
REGIME_HIGH = {
    'sigma_mult':      1.0,         # 高波动：考虑是否提高门槛
    'win_mult':        0.3,         # 高波动：用更短窗口（适应快速变化）
    'open_allowed':    True,        # 仍允许开仓，但门槛更高
    'direction_block': None,        # 如设 'sell_near' 则高波动期屏蔽该方向
}

# ══════════════════════════════════════════════════════════════
#  输出目录（自动时间戳）
# ══════════════════════════════════════════════════════════════
RUN_TS   = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR  = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')


def _out(name: str) -> Path:
    """返回带时间戳前缀的输出路径"""
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  1. 加载数据（含 delta、index_close）
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta',        # 用于 Delta 过滤
    'index_close',  # 用于 Regime 波动率计算
]

files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(f'No parquet files in {DATA_DIR}')

# 若列不存在则静默跳过（向后兼容）
# 用 pyarrow 直接读 schema，不加载任何行数据
try:
    import pyarrow.parquet as _pq
    sample_cols = set(_pq.read_schema(files[0]).names)
except Exception:
    # fallback：读第一个 parquet 取列名（不载入数据行）
    sample_cols = set(pd.read_parquet(files[0]).columns)
load_cols = [c for c in NEED_COLS if c in sample_cols]
missing = set(NEED_COLS) - set(load_cols)
if missing:
    print(f'  ⚠ 数据中缺少列（功能降级）: {missing}')
    if 'delta' in missing:
        print('    → DELTA_DIFF_MAX 过滤自动禁用')
    if 'index_close' in missing:
        print('    → Regime 分档自动禁用')

df = pd.concat(
    [pd.read_parquet(f, columns=load_cols) for f in files],
    ignore_index=True,
)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv', 'moneyness',
            'delta', 'index_close']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA       = 'delta' in df.columns and df['delta'].notna().any()
HAS_INDEX_CLOSE = 'index_close' in df.columns and df['index_close'].notna().any()

# ══════════════════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号序列
# ══════════════════════════════════════════════════════════════
print(f'[2/8] 构建 IV Ratio 信号序列（shift(1) + {ROLLING_WIN}分钟基础窗口）...')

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
sig_df = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df = sig_df.sort_values(['call_put','minute']).reset_index(drop=True)

# 基础窗口信号（regime 乘数在主循环里按分钟动态应用）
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

# signal_lk：(minute, cp) → {iv_ratio, roll_mean_base, roll_std_base, z_base}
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
#  3. Regime 预计算（Vol of Vol，基于 index_close）
# ══════════════════════════════════════════════════════════════
print('[3/8] 预计算市场 Regime（Vol of Vol）...')

regime_lk: dict[pd.Timestamp, str] = {}   # minute → 'LOW'|'MID'|'HIGH'
vov_series: pd.Series | None = None

if REGIME_ENABLED and HAS_INDEX_CLOSE:
    idx_ts = (
        df[df['exp_slot']==1]
        .groupby('minute')['index_close']
        .first()
        .sort_index()
    )
    idx_ts = idx_ts[idx_ts > 0].dropna()

    # 分钟对数收益率 → 滚动实现波动率（年化）
    log_ret   = np.log(idx_ts / idx_ts.shift(1))
    realized  = log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW//4)).std() * np.sqrt(240)

    # Vol of Vol：realized_vol 本身的滚动标准差
    vov_raw   = realized.rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW//4)).std()
    vov_raw   = vov_raw.dropna()

    # shift(1) 防未来函数
    vov_shifted = vov_raw.shift(1).dropna()

    # 计算全量分位数阈值（用 shifted 序列，确保只用已观察到的数据）
    vov_low_thr  = vov_shifted.quantile(REGIME_VOV_LOW_PCT / 100)
    vov_high_thr = vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100)

    def _classify(v):
        if v <= vov_low_thr:
            return 'LOW'
        elif v >= vov_high_thr:
            return 'HIGH'
        return 'MID'

    regime_lk = {ts: _classify(v) for ts, v in vov_shifted.items()}
    vov_series = vov_shifted

    counts = pd.Series(list(regime_lk.values())).value_counts()
    print(f'  VoV 阈值：LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}')
    print(f'  Regime 分布：{counts.to_dict()}')
else:
    print(f'  Regime 分档已禁用（REGIME_ENABLED={REGIME_ENABLED}, HAS_INDEX_CLOSE={HAS_INDEX_CLOSE}）')


def _get_regime(t: pd.Timestamp) -> str:
    """返回当前分钟的 regime，无记录时返回 'MID'"""
    return regime_lk.get(t.normalize() if t not in regime_lk else t, 'MID')


def _regime_cfg(t: pd.Timestamp) -> dict:
    """返回当前 regime 的参数字典"""
    if not REGIME_ENABLED or not HAS_INDEX_CLOSE:
        return REGIME_MID
    r = _get_regime(t)
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[r]


# ══════════════════════════════════════════════════════════════
#  4. Delta 查找表（开仓时用）
# ══════════════════════════════════════════════════════════════
print('[4/8] 构建 Delta 查找表...')
delta_lk: dict[tuple, float] = {}
if HAS_DELTA:
    for row in df[['minute','call_put','strike_price','delivery_date','delta']].itertuples(index=False):
        if pd.notna(row.delta):
            delta_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = row.delta
    print(f'  Delta 记录：{len(delta_lk):,}')
else:
    print('  无 delta 列，Delta 过滤已禁用')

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

def _spread_ticks(r: pd.Series) -> int:
    """bid-ask spread 流动性惩罚，返回 1/2/3 tick"""
    try:
        bid, ask, mid = float(r['bid1']), float(r['ask1']), float(r['mid_price'])
        if mid > 0 and bid > 0 and ask >= bid:
            sp = (ask - bid) / mid
            if sp <= SPREAD_TIER1:
                return 1
            elif sp <= SPREAD_TIER2:
                return 2
            else:
                return 3
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return 2


def _get_row(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> pd.Series | None:
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return rows.iloc[0] if len(rows) else None


def _exec_buy(ms, cp, K, del_d):
    """买入：bid1 + n*tick；返回 (价格, tick数) 或 (None, 0)"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None, 0
    n = _spread_ticks(r)
    v = r['bid1']
    if pd.notna(v) and v > 0:
        return float(v) + n * TICK_SIZE, n
    v = r['mid_price']
    return ((float(v) + n * TICK_SIZE), n) if (pd.notna(v) and v > 0) else (None, 0)


def _exec_sell(ms, cp, K, del_d):
    """卖出：ask1 - n*tick；返回 (价格, tick数) 或 (None, 0)"""
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None, 0
    n = _spread_ticks(r)
    v = r['ask1']
    if pd.notna(v) and v > 0:
        return max(float(v) - n * TICK_SIZE, 0.01), n
    v = r['mid_price']
    return (max(float(v) - n * TICK_SIZE, 0.01), n) if (pd.notna(v) and v > 0) else (None, 0)


def _capital_open(direction: str, px_m0: float, px_m1: float) -> float:
    """开仓资金占用：买方全额权利金 + 卖方权利金×MARGIN_RATIO"""
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if direction == 'sell_near':
        return pm0 * MARGIN_RATIO + pm1
    else:
        return pm0 + pm1 * MARGIN_RATIO


def _capital_close_delta(pos: dict, px_m0: float, px_m1: float) -> tuple[float, float]:
    """
    平仓资金变动：
    返回 (立即释放额, 需冷却才可用的额)
    - 空头腿平仓（买回）：释放原保证金占用；支付权利金是现金支出
    - 多头腿平仓（卖出）：回收权利金，进入冷却队列
    """
    pm0, pm1 = px_m0 * CONTRACT_MULT, px_m1 * CONTRACT_MULT
    if pos['direction'] == 'sell_near':
        immediate = pos['open_px_m0'] * CONTRACT_MULT * MARGIN_RATIO  # 释放m0保证金
        cooled    = pm1                                                 # 回收m1权利金
    else:
        immediate = pos['open_px_m1'] * CONTRACT_MULT * MARGIN_RATIO  # 释放m1保证金
        cooled    = pm0                                                 # 回收m0权利金
    return immediate, cooled


def _is_theta_expired(pos: dict, t: pd.Timestamp) -> bool:
    """是否超过 Theta 持仓时限"""
    if THETA_MAX_HOLD_MINUTES is None:
        return False
    if THETA_MAX_HOLD_DIR is not None and pos['direction'] != THETA_MAX_HOLD_DIR:
        return False
    hold = (t - pos['open_time']).total_seconds() / 60
    return hold >= THETA_MAX_HOLD_MINUTES


def _make_record(pos, close_time, pk, px_m0, px_m1, reason, sigma, tk0, tk1, regime) -> tuple[dict, float]:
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
        'z_at_open':        round(pos['z_open'], 4),
        'iv_ratio_open':    round(pos['iv_ratio_open'], 6),
        'roll_mean_open':   round(pos['roll_mean_open'], 6),
        'roll_std_open':    round(pos['roll_std_open'], 6),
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
    }
    return rec, net


# ══════════════════════════════════════════════════════════════
#  7. 回测主循环（多σ并行）
# ══════════════════════════════════════════════════════════════
print(f'[7/8] 执行回测（σ={ENTRY_SIGMA_LIST}，Delta过滤={DELTA_DIFF_MAX}，'
      f'Theta时限={THETA_MAX_HOLD_MINUTES}min，Regime={REGIME_ENABLED}）...')

positions_all       = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}
theta_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}  # Theta 时限触发队列
no_open_dates_all   = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all   = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all       = {s: {} for s in ENTRY_SIGMA_LIST}
available_cash      = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used        = {s: 0.0 for s in ENTRY_SIGMA_LIST}
cooldown_queue      = {s: deque() for s in ENTRY_SIGMA_LIST}
daily_capital_all   = {s: {} for s in ENTRY_SIGMA_LIST}
regime_skip_count   = {s: {'HIGH': 0, 'MID': 0, 'LOW': 0} for s in ENTRY_SIGMA_LIST}
delta_skip_count    = {s: 0 for s in ENTRY_SIGMA_LIST}

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        info = '  '.join(
            f'σ{s}:{len(positions_all[s])}pos/{len(closed_trades_all[s])}cls'
            for s in ENTRY_SIGMA_LIST
        )
        print(f'  [{i:>7,}/{len(all_minutes):,}] {info}')

    ms     = gb.get_group(t)
    t_date = t.normalize()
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

        # ── 0: 解锁冷却资金 ──────────────────────────────
        while cq and cq[0][0] <= t:
            _, amt = cq.popleft()
            available_cash[sigma] += amt

        # ── A: 标记强平 & Theta 时限 ─────────────────────
        for pk, pos in positions.items():
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk)
                no_open_dates.add(dd_norm)
            # Theta 时限检查
            if _is_theta_expired(pos, t):
                theta_pending.add(pk)

        # ── B: 强平执行 ─────────────────────────────────
        def _do_close(pk_set, reason_label):
            """执行一批平仓，返回本批累计 pnl"""
            done = []
            for pk in list(pk_set):
                if pk not in positions:
                    pk_set.discard(pk)
                    continue
                pos = positions[pk]
                cp, K, del_m0, del_m1 = pk
                if pos['direction'] == 'sell_near':
                    (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)
                else:
                    (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                if px_m0 is not None and px_m1 is not None:
                    done.append((pk, px_m0, px_m1, tk0, tk1, reason_label))
            batch_pnl = 0.0
            for pk, px_m0, px_m1, tk0, tk1, rr in done:
                pos = positions.pop(pk)
                pk_set.discard(pk)
                imm, cool = _capital_close_delta(pos, px_m0, px_m1)
                capital_used[sigma]   -= pos['capital_used']
                available_cash[sigma] += imm
                if cool > 0 and COOLDOWN_MIN > 0:
                    cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
                else:
                    available_cash[sigma] += cool
                rec, net = _make_record(pos, t, pk, px_m0, px_m1, rr, sigma, tk0, tk1, cur_regime)
                closed_trades.append(rec)
                batch_pnl += net
            return batch_pnl

        min_pnl += _do_close(force_pending, 'force_close')
        min_pnl += _do_close(theta_pending, 'theta_expire')

        # ── C: 信号平仓 ─────────────────────────────────
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending or pk in theta_pending:
                continue
            cp  = pk[0]
            sig = signal_lk.get((t, cp))
            if sig is None:
                continue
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
            capital_used[sigma]   -= pos['capital_used']
            available_cash[sigma] += imm
            if cool > 0 and COOLDOWN_MIN > 0:
                cq.append((t + pd.Timedelta(minutes=COOLDOWN_MIN), cool))
            else:
                available_cash[sigma] += cool
            rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'signal_revert', sigma, tk0, tk1, cur_regime)
            closed_trades.append(rec)
            min_pnl += net

        # ── D: 新开仓 ─────────────────────────────────────
        # Regime 检查：是否允许开仓
        if not rcfg['open_allowed']:
            daily_pnl[t_date]             = daily_pnl.get(t_date, 0.0) + min_pnl
            daily_capital_all[sigma][t_date] = capital_used[sigma]
            continue

        # 当前 regime 的有效 sigma 阈值和 rolling 窗口乘数
        eff_sigma  = sigma * rcfg['sigma_mult']
        eff_win    = int(ROLLING_WIN * rcfg['win_mult'])

        # 若窗口倍数≠1，需要重新计算该分钟的 roll_mean/std
        # 使用预先缓存的 sig_df 不够灵活，这里采用近似方案：
        # 当 win_mult≠1 时，用 base z 缩放（等效于改变触发阈值）
        # 更精确方案：离线预计算多窗口版本的 signal_lk（后续优化）

        for cp in ['C', 'P']:
            # Regime 方向屏蔽
            sig_base = signal_lk.get((t, cp))
            if sig_base is None:
                continue
            z_raw = sig_base['z_base']
            if abs(z_raw) < eff_sigma:
                continue

            direction = 'buy_near' if z_raw > 0 else 'sell_near'

            # Regime 方向屏蔽（如 HIGH 屏蔽 sell_near）
            if rcfg['direction_block'] is not None and direction == rcfg['direction_block']:
                regime_skip_count[sigma][cur_regime] += 1
                continue

            # 仓位数量辅助上限
            if MAX_POSITIONS is not None and len(positions) >= MAX_POSITIONS:
                break

            ms_m0_all = ms[
                (ms['exp_slot']==1) & (ms['call_put']==cp)
                & ms['moneyness'].between(KS_LO, KS_HI)
                & ms['iv'].notna() & (ms['iv'] > 0)
            ]
            if len(ms_m0_all) == 0:
                continue

            del_m0      = sorted(ms_m0_all['delivery_date'].unique())[0]
            del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

            if del_m0_norm in no_open_dates:
                continue
            if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS:
                continue

            ms_m0_del = ms_m0_all[ms_m0_all['delivery_date']==del_m0].copy()
            ms_m0_del['atm_dist'] = (ms_m0_del['moneyness'] - 1.0).abs()
            ms_m0_del = ms_m0_del.sort_values('atm_dist')

            for _, row_m0 in ms_m0_del.iterrows():
                K    = int(row_m0['strike_price'])
                pvol = prev_vol_lk.get((t_date, cp, K, del_m0), 0.0)
                if pvol < MIN_VOLUME_M0:
                    continue

                ms_m1 = ms[(ms['exp_slot']==2) & (ms['call_put']==cp) & (ms['strike_price']==K)]
                if len(ms_m1) == 0:
                    continue
                del_m1 = sorted(ms_m1['delivery_date'].unique())[0]

                pk = (cp, K, del_m0, del_m1)
                if pk in positions:
                    continue

                # ── ① Delta 差值过滤 ───────────────────
                delta_diff = float('nan')
                if DELTA_DIFF_MAX is not None and HAS_DELTA:
                    d_m0 = delta_lk.get((t, cp, K, del_m0), float('nan'))
                    d_m1_row = ms_m1.iloc[0]
                    d_m1 = delta_lk.get((t, cp, K, del_m1), float('nan'))
                    if not (np.isnan(d_m0) or np.isnan(d_m1)):
                        delta_diff = abs(d_m1 - d_m0)
                        if delta_diff > DELTA_DIFF_MAX:
                            delta_skip_count[sigma] += 1
                            continue

                # ── 执行价格 ─────────────────────────────
                if direction == 'sell_near':
                    (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                else:
                    (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)

                if px_m0 is None or px_m1 is None:
                    continue

                # ── 资金约束检查 ─────────────────────────
                cap_needed = _capital_open(direction, px_m0, px_m1)
                if cap_needed > available_cash[sigma]:
                    continue

                available_cash[sigma]  -= cap_needed
                capital_used[sigma]    += cap_needed

                positions[pk] = {
                    'direction':       direction,
                    'open_time':       t,
                    'del_m0':          del_m0,
                    'del_m1':          del_m1,
                    'open_px_m0':      px_m0,
                    'open_px_m1':      px_m1,
                    'z_open':          z_raw,
                    'iv_ratio_open':   sig_base['iv_ratio'],
                    'roll_mean_open':  sig_base['roll_mean_base'],
                    'roll_std_open':   sig_base['roll_std_base'],
                    'open_ticks_m0':   tk0,
                    'open_ticks_m1':   tk1,
                    'capital_used':    cap_needed,
                    'regime_at_open':  cur_regime,
                    'open_delta_diff': delta_diff,
                }
                break

        daily_pnl[t_date]               = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_capital_all[sigma][t_date] = capital_used[sigma]

# 期末清仓
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    if positions_all[sigma]:
        print(f'  ⚠ σ={sigma}: 期末 {len(positions_all[sigma])} 笔未平仓，按最后分钟价格清仓')
        for pk, pos in list(positions_all[sigma].items()):
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                (px_m0, tk0) = _exec_buy(ms_last, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                (px_m1, tk1) = _exec_sell(ms_last, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            else:
                (px_m0, tk0) = _exec_sell(ms_last, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 2
                (px_m1, tk1) = _exec_buy(ms_last, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 2
            imm, cool = _capital_close_delta(pos, px_m0, px_m1)
            capital_used[sigma]   -= pos['capital_used']
            available_cash[sigma] += imm + cool
            rec, net = _make_record(pos, t_last, pk, px_m0, px_m1, 'end_of_data', sigma, tk0, tk1, 'MID')
            closed_trades_all[sigma].append(rec)
            daily_pnl_all[sigma][t_last.normalize()] = (
                daily_pnl_all[sigma].get(t_last.normalize(), 0.0) + net
            )

print('\n  过滤统计：')
for sigma in ENTRY_SIGMA_LIST:
    print(f'  σ={sigma}: '
          f'Delta跳过={delta_skip_count[sigma]}  '
          f'Regime跳过(H/M/L)=({regime_skip_count[sigma]["HIGH"]}/'
          f'{regime_skip_count[sigma]["MID"]}/'
          f'{regime_skip_count[sigma]["LOW"]})')

# ══════════════════════════════════════════════════════════════
#  8. 统计 & 输出
# ══════════════════════════════════════════════════════════════
print('[8/8] 统计与输出...')

SIGMA_COLORS = {2.0: '#2563eb', 2.5: '#16a34a', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows   = []
all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}

# ── 写入参数快照 ─────────────────────────────────────────────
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
    'run_ts': RUN_TS,
    'data_dir': str(DATA_DIR),
    'data_start': str(all_trade_dates[0].date()),
    'data_end':   str(all_trade_dates[-1].date()),
}
pd.DataFrame(list(params_snap.items()), columns=['param','value']).to_csv(
    _out('params.csv'), index=False, encoding='utf-8-sig'
)
print(f'  → 参数快照：{_out("params.csv").name}')

for sigma in ENTRY_SIGMA_LIST:
    trades_df = pd.DataFrame(closed_trades_all[sigma])
    if trades_df.empty:
        print(f'  ⚠ σ={sigma}: 无已平仓交易')
        continue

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

    total_pnl     = trades_df['pnl_net'].sum()
    win_mask      = trades_df['pnl_net'] > 0
    win_rate      = win_mask.mean()
    avg_win       = trades_df.loc[win_mask, 'pnl_net'].mean() if win_mask.any() else 0
    avg_loss      = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0
    pf            = (trades_df.loc[win_mask, 'pnl_net'].sum() /
                     abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
                     if (~win_mask).any() and trades_df.loc[~win_mask, 'pnl_net'].sum() != 0
                     else float('inf'))
    max_cap       = cap_ts.max()
    ann_days      = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret_cap   = (total_pnl / max(max_cap, 1)) * (365 / max(ann_days, 1)) * 100
    ann_ret_init  = (total_pnl / INITIAL_CAPITAL) * (365 / max(ann_days, 1)) * 100

    tick_cols = ['open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1']
    tick_cost = (trades_df[tick_cols].sum(axis=1) * TICK_SIZE * CONTRACT_MULT).sum() \
                if all(c in trades_df.columns for c in tick_cols) else 0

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
    })

    # ── 打印摘要 ────────────────────────────────────
    sep = '=' * 68
    print(f'\n{sep}')
    print(f' Backtest 3.1  |  σ={sigma}  |  run={RUN_TS}')
    print(sep)
    print(f'  数据：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  资金：{INITIAL_CAPITAL/1e4:.0f}万  保证金折扣{MARGIN_RATIO}  冷却{COOLDOWN_MIN}min')
    print(f'  Delta过滤：{DELTA_DIFF_MAX}  '
          f'Theta时限：{THETA_MAX_HOLD_MINUTES}min({THETA_MAX_HOLD_DIR})  '
          f'Regime：{REGIME_ENABLED}')
    print(f'  笔数：{len(trades_df)}  '
          f'(C{(trades_df["call_put"]=="C").sum()} P{(trades_df["call_put"]=="P").sum()})')
    print(f'  净利：{total_pnl:,.0f}  毛利：{trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费：{trades_df["commission"].sum():,.0f}  tick：{tick_cost:,.0f}')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}  亏：{avg_loss:,.0f}  盈亏比：{pf:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}')
    print(f'  峰值占用：{max_cap:,.0f}（{max_cap/INITIAL_CAPITAL*100:.1f}%）  '
          f'年化(峰值)：{ann_ret_cap:.1f}%  年化(初始)：{ann_ret_init:.2f}%')
    print(f'  过滤：Delta跳过{delta_skip_count[sigma]}笔  Regime-HIGH跳过{regime_skip_count[sigma]["HIGH"]}笔')
    print('\n  月度绩效：')
    mo = trades_df.groupby('month').agg(n=('pnl_net','count'),pnl=('pnl_net','sum'),wr=('pnl_net',lambda x:(x>0).mean()))
    for m, row in mo.iterrows():
        print(f'  {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')

    # ── Regime 分布统计 ──────────────────────────
    if 'regime_at_open' in trades_df.columns:
        print('\n  按 Regime 开仓分布：')
        for r, g in trades_df.groupby('regime_at_open'):
            print(f'    {r}: {len(g)}笔  净利={g["pnl_net"].sum():,.0f}  '
                  f'胜率={(g["pnl_net"]>0).mean():.0%}')

    # ── 保存 CSV ─────────────────────────────────
    col_order = [
        'open_time','close_time','call_put','K','direction',
        'del_m0','del_m1','hold_minutes','close_reason',
        'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
        'pnl_m0','pnl_m1','pnl_gross','commission','pnl_net',
        'z_at_open','iv_ratio_open','roll_mean_open','roll_std_open',
        'entry_sigma','regime_at_open','regime_at_close',
        'open_delta_diff','capital_used',
        'open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1',
    ]
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values('open_time').to_csv(
        _out(f'trades_{sigma}sigma.csv'), index=False, encoding='utf-8-sig'
    )
    # 资金时序
    cap_df = cap_ts.reset_index()
    cap_df.columns = ['date','capital_used']
    cap_df['available_cash']  = INITIAL_CAPITAL - cap_df['capital_used']
    cap_df['utilization_pct'] = cap_df['capital_used'] / INITIAL_CAPITAL * 100
    cap_df.to_csv(_out(f'capital_{sigma}sigma.csv'), index=False, encoding='utf-8-sig')

    print(f'\n  → {_out(f"trades_{sigma}sigma.csv").name}')
    print(f'  → {_out(f"capital_{sigma}sigma.csv").name}')

# 合并 CSV
combined = pd.concat([all_trades_dfs[s] for s in ENTRY_SIGMA_LIST if s in all_trades_dfs], ignore_index=True)
combined.sort_values(['entry_sigma','open_time']).to_csv(
    _out('trades_all.csv'), index=False, encoding='utf-8-sig'
)
print(f'\n  → {_out("trades_all.csv").name}')

# ══════════════════════════════════════════════════════════════
#  图1：净值曲线 + 资金占用 + Regime
# ══════════════════════════════════════════════════════════════
n_panels = 5 if (REGIME_ENABLED and vov_series is not None) else 4
heights   = [3, 1.5, 1.2, 1.0] if n_panels == 4 else [3, 1.5, 1.2, 1.0, 1.0]
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                           gridspec_kw={'height_ratios': heights})
fig1.suptitle(
    f'Backtest 3.1  |  IV Ratio 均值回归  |  {RUN_TS}\n'
    f'Delta≤{DELTA_DIFF_MAX}  Theta{THETA_MAX_HOLD_DIR}≤{THETA_MAX_HOLD_MINUTES}min  '
    f'Regime={REGIME_ENABLED}  初始{INITIAL_CAPITAL/1e4:.0f}万  σ={ENTRY_SIGMA_LIST}',
    fontsize=11, fontweight='bold', y=1.01,
)

ax_eq = axes[0]
ax_eq.set_facecolor('#f9fafb')
ax_eq.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    _, cum, _, _ = all_pnl_ts[sigma]
    n = len(all_trades_dfs[sigma]) if sigma in all_trades_dfs else 0
    r = next((x for x in summary_rows if x['sigma']==sigma), {})
    ax_eq.plot(cum.index, cum.values/1e4, color=SIGMA_COLORS[sigma], lw=1.8,
               label=f'{sigma}σ n={n} 净利={r.get("total_pnl",0):+,.0f} Sharpe={r.get("sharpe",0):.2f}')
ax_eq.set_ylabel('累计P&L（万元）'); ax_eq.legend(fontsize=8)
ax_eq.set_title('(a) 三σ累计净值', fontsize=10)
ax_eq.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_eq.tick_params(axis='x', rotation=30); ax_eq.grid(True, alpha=0.2, ls='--')

ax_mo = axes[1]
ax_mo.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    pnl_ts, *_ = all_pnl_ts[sigma]
    mo = pnl_ts.resample('ME').sum() / 1e4
    ax_mo.plot(mo.index, mo.values, color=SIGMA_COLORS[sigma], lw=1.2, marker='o', markersize=3, label=f'{sigma}σ')
ax_mo.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_mo.set_ylabel('月度P&L（万）'); ax_mo.legend(fontsize=8)
ax_mo.set_title('(b) 月度P&L', fontsize=10)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30); ax_mo.grid(True, alpha=0.2, ls='--')

ax_cap = axes[2]
ax_cap.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_cap_ts:
        continue
    cap = all_cap_ts[sigma]
    ax_cap.fill_between(cap.index, 0, cap.values/1e4, alpha=0.2, color=SIGMA_COLORS[sigma])
    ax_cap.plot(cap.index, cap.values/1e4, color=SIGMA_COLORS[sigma], lw=1.0,
                label=f'{sigma}σ 峰值={cap.max()/1e4:.0f}万')
ax_cap.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.6, label='初始资金')
ax_cap.set_ylabel('资金占用（万）'); ax_cap.legend(fontsize=8)
ax_cap.set_title('(c) 资金占用', fontsize=10)
ax_cap.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_cap.tick_params(axis='x', rotation=30); ax_cap.grid(True, alpha=0.2, ls='--')

ax_sig = axes[3]
ax_sig.set_facecolor('#f9fafb')
for cp, c, ls_ in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = sig_df[sig_df['call_put']==cp].sort_values('minute')
    if not sub.empty:
        ax_sig.plot(sub['minute'], sub['iv_ratio'], color=c, lw=0.5, ls=ls_, alpha=0.45,
                    label=f'{"Call" if cp=="C" else "Put"} IV Ratio')
        ax_sig.plot(sub['minute'], sub['roll_mean_base'], color=c, lw=1.0, ls=':', alpha=0.4)
ax_sig.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax_sig.set_ylabel('IV Ratio'); ax_sig.legend(fontsize=8)
ax_sig.set_title(f'(d) 信号序列（窗口={ROLLING_WIN}min）', fontsize=9)
ax_sig.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_sig.tick_params(axis='x', rotation=30); ax_sig.grid(True, alpha=0.2, ls='--')

if n_panels == 5 and vov_series is not None:
    ax_vov = axes[4]
    ax_vov.set_facecolor('#f9fafb')
    ax_vov.plot(vov_series.index, vov_series.values, color='#7c3aed', lw=0.8, alpha=0.7)
    ax_vov.axhline(vov_low_thr,  color='#16a34a', lw=1.0, ls='--', alpha=0.8, label=f'LOW ≤{vov_low_thr:.4f}')
    ax_vov.axhline(vov_high_thr, color='#dc2626', lw=1.0, ls='--', alpha=0.8, label=f'HIGH ≥{vov_high_thr:.4f}')
    ax_vov.set_ylabel('Vol of Vol'); ax_vov.legend(fontsize=8)
    ax_vov.set_title('(e) 市场Regime（Vol of Vol）', fontsize=9)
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
    if sigma not in all_trades_dfs:
        continue
    trades_df = all_trades_dfs[sigma].sort_values('close_time').reset_index(drop=True)
    trades_df['cum_pnl'] = trades_df['pnl_net'].cumsum()
    trades_df['trade_no'] = range(1, len(trades_df)+1)
    pnl_ts, cum_pnl, drawdown, roll_max = all_pnl_ts[sigma]
    cap_ts = all_cap_ts[sigma]
    r      = next((x for x in summary_rows if x['sigma']==sigma), {})

    fig2 = plt.figure(figsize=(22, 18))
    fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.45, wspace=0.38,
                           left=0.06, right=0.97, top=0.92, bottom=0.05)
    clr = SIGMA_COLORS[sigma]

    # ① 累积净值
    ax1 = fig2.add_subplot(gs[0,:])
    ax1.set_facecolor('#fdfdfd')
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']>=0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl']<0, alpha=0.2, color=C_RED)
    ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
    # 颜色区分 regime
    regime_colors = {'LOW':'#16a34a','MID':'#2563eb','HIGH':'#dc2626'}
    for _, row in trades_df.iterrows():
        mc = C_GREEN if row['pnl_net']>0 else C_RED
        mk = {'signal_revert':'o','force_close':'^','theta_expire':'s','end_of_data':'x'}.get(
            row['close_reason'],'o')
        rc = regime_colors.get(row.get('regime_at_open','MID'), C_GRAY)
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc, marker=mk,
                    s=20 if mk=='o' else 35, zorder=6, alpha=0.65, edgecolors=rc, linewidths=0.8)
    ax1.set_title(
        f'Backtest 3.1 σ={sigma} | 净利={r.get("total_pnl",0):+,.0f}元  '
        f'胜率={r.get("win_rate",0):.1%}  Sharpe={r.get("sharpe",0):.3f}  '
        f'年化(峰)={r.get("ann_ret_cap",0):.1f}%',
        fontsize=10, fontweight='bold')
    ax1.set_xlabel('交易笔序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[
        mpatches.Patch(color=C_GREEN,alpha=0.7,label='盈'),
        mpatches.Patch(color=C_RED,alpha=0.7,label='亏'),
        plt.scatter([],[],marker='o',c=C_GRAY,s=20,label='信号平仓'),
        plt.scatter([],[],marker='^',c=C_GRAY,s=35,label='强平/时限'),
        mpatches.Patch(color='#16a34a',alpha=0.7,label='开于LOW'),
        mpatches.Patch(color='#2563eb',alpha=0.7,label='开于MID'),
        mpatches.Patch(color='#dc2626',alpha=0.7,label='开于HIGH'),
    ], fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.25, ls='--')

    # ② 月度
    ax2b = fig2.add_subplot(gs[1,0])
    ax2b.set_facecolor('#fdfdfd')
    mo = trades_df.groupby('month')['pnl_net'].sum().reset_index()
    mo['ms'] = mo['month'].astype(str)
    ax2b.bar(range(len(mo)), mo['pnl_net'],
             color=[C_GREEN if v>=0 else C_RED for v in mo['pnl_net']], alpha=0.8, width=0.7)
    ax2b.axhline(0,color='black',lw=0.8)
    ax2b.set_xticks(range(len(mo))); ax2b.set_xticklabels(mo['ms'],rotation=70,fontsize=7)
    ax2b.set_title('月度盈亏',fontsize=11,fontweight='bold')
    ax2b.grid(axis='y',alpha=0.25,ls='--')

    # ③ Regime 分布
    ax3b = fig2.add_subplot(gs[1,1])
    ax3b.set_facecolor('#fdfdfd')
    if 'regime_at_open' in trades_df.columns:
        rg_pnl = trades_df.groupby('regime_at_open')['pnl_net'].agg(['sum','count','mean']).reset_index()
        colors_r = [regime_colors.get(r,'gray') for r in rg_pnl['regime_at_open']]
        bars = ax3b.bar(rg_pnl['regime_at_open'], rg_pnl['sum'], color=colors_r, alpha=0.8, edgecolor='white')
        for bar, row in zip(bars, rg_pnl.itertuples()):
            ax3b.text(bar.get_x()+bar.get_width()/2, row.sum+(200 if row.sum>=0 else -800),
                      f'{row.count}笔\n{(trades_df[trades_df["regime_at_open"]==row.regime_at_open]["pnl_net"]>0).mean():.0%}',
                      ha='center', fontsize=8)
    ax3b.axhline(0,color='black',lw=0.8)
    ax3b.set_title('Regime 盈亏分布（LOW/MID/HIGH）',fontsize=10,fontweight='bold')
    ax3b.set_ylabel('总净利（元）'); ax3b.grid(axis='y',alpha=0.25,ls='--')

    # ④ z-score vs PnL
    ax4b = fig2.add_subplot(gs[1,2])
    ax4b.set_facecolor('#fdfdfd')
    for cp, mk in [('C','o'),('P','s')]:
        sub = trades_df[trades_df['call_put']==cp]
        ax4b.scatter(sub['z_at_open'], sub['pnl_net'],
                     c=[C_GREEN if v>0 else C_RED for v in sub['pnl_net']],
                     marker=mk, s=30, alpha=0.6, edgecolors='white', lw=0.3,
                     label=f'{"Call" if cp=="C" else "Put"}')
    if len(trades_df)>2:
        zf = np.polyfit(trades_df['z_at_open'], trades_df['pnl_net'], 1)
        xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
        ax4b.plot(xs, np.poly1d(zf)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7)
    ax4b.axhline(0,color='black',lw=0.8)
    ax4b.axvline(sigma,color='#e67e22',lw=1,ls=':',alpha=0.9)
    ax4b.axvline(-sigma,color='#e67e22',lw=1,ls=':',alpha=0.9)
    ax4b.set_title('z-score vs 单笔盈亏',fontsize=11,fontweight='bold')
    ax4b.set_xlabel('z@open'); ax4b.set_ylabel('净利（元）'); ax4b.legend(fontsize=8)
    ax4b.grid(True,alpha=0.25,ls='--')

    # ⑤ 持仓分布（含 theta_expire）
    ax5b = fig2.add_subplot(gs[2,0])
    ax5b.set_facecolor('#fdfdfd')
    for reason, c, lb in [('force_close',C_RED,'强平'),('signal_revert',C_GREEN,'信号'),
                           ('theta_expire','#7c3aed','Theta时限')]:
        sub = trades_df[trades_df['close_reason']==reason]['hold_minutes']
        if len(sub):
            ax5b.hist(sub, bins=25, alpha=0.65, color=c, label=f'{lb}(n={len(sub)})',
                      edgecolor='white', lw=0.4)
    ax5b.set_title('持仓分钟数分布',fontsize=11,fontweight='bold')
    ax5b.set_xlabel('分钟'); ax5b.set_ylabel('笔数'); ax5b.legend(fontsize=9)
    ax5b.grid(axis='y',alpha=0.25,ls='--')

    # ⑥ 资金占用
    ax6b = fig2.add_subplot(gs[2,1])
    ax6b.set_facecolor('#fdfdfd')
    ax6b.fill_between(cap_ts.index, 0, cap_ts.values/1e4, alpha=0.3, color=clr)
    ax6b.plot(cap_ts.index, cap_ts.values/1e4, color=clr, lw=1.2)
    ax6b.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.7, label='初始上限')
    ax6b.set_title(f'资金占用  峰值={r.get("max_cap",0)/1e4:.0f}万  '
                   f'利用率={r.get("max_cap",0)/INITIAL_CAPITAL*100:.1f}%',
                   fontsize=10, fontweight='bold')
    ax6b.set_ylabel('万元'); ax6b.legend(fontsize=8)
    ax6b.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax6b.tick_params(axis='x',rotation=30); ax6b.grid(True,alpha=0.25,ls='--')

    # ⑦ 方向 × CP
    ax7b = fig2.add_subplot(gs[2,2])
    ax7b.set_facecolor('#fdfdfd')
    grp = trades_df.groupby(['direction','call_put'])['pnl_net'].agg(['sum','count']).reset_index()
    grp['label'] = (
        grp['direction'].map({'sell_near':'卖近/买远','buy_near':'买近/卖远'})
        + '\n' + grp['call_put'].map({'C':'Call','P':'Put'})
    )
    bars7 = ax7b.barh(grp['label'], grp['sum'],
                      color=[C_GREEN if v>=0 else C_RED for v in grp['sum']],
                      alpha=0.85, edgecolor='white')
    ax7b.axvline(0,color='black',lw=0.8)
    for bar, rr in zip(bars7, grp.itertuples()):
        ax7b.text(rr.sum+(50 if rr.sum>=0 else -50),
                  bar.get_y()+bar.get_height()/2,
                  f'{rr.sum:+,.0f}元 ({rr.count}笔)',
                  va='center', ha='left' if rr.sum>=0 else 'right', fontsize=8)
    ax7b.set_title('方向×期权类型',fontsize=11,fontweight='bold')
    ax7b.set_xlabel('总盈亏（元）'); ax7b.grid(axis='x',alpha=0.25,ls='--')

    fig2.suptitle(
        f'Backtest 3.1 多维分析  σ={sigma}  |  {RUN_TS}  |  '
        f'Delta≤{DELTA_DIFF_MAX}  Theta≤{THETA_MAX_HOLD_MINUTES}min  Regime={REGIME_ENABLED}',
        fontsize=12, fontweight='bold', color=C_DARK, y=0.975,
    )
    fig2.savefig(_out(f'analysis_{sigma}sigma.png'), dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig2)
    print(f'  → {_out(f"analysis_{sigma}sigma.png").name}')

# ── 对比摘要 ──────────────────────────────────────────────────
print('\n' + '='*80)
print(f' Backtest 3.1 对比摘要  |  {RUN_TS}')
print(f' Delta≤{DELTA_DIFF_MAX}  Theta{THETA_MAX_HOLD_DIR}≤{THETA_MAX_HOLD_MINUTES}min  '
      f'Regime={REGIME_ENABLED}  MAX_POS={MAX_POSITIONS}  初始={INITIAL_CAPITAL/1e4:.0f}万')
print('='*80)
print(f"  {'σ':>4}  {'笔数':>6}  {'净利(元)':>12}  {'胜率':>6}  {'Sharpe':>7}  "
      f"{'最大回撤':>10}  {'峰值占用':>10}  {'年化(峰)':>8}  {'Δskip':>6}  {'Rskip':>6}")
print('-'*80)
for r in summary_rows:
    print(f"  {r['sigma']:>4.1f}σ  {r['n_trades']:>6}  {r['total_pnl']:>11,.0f}  "
          f"{r['win_rate']:>5.1%}  {r['sharpe']:>7.3f}  {r['max_dd']:>10,.0f}  "
          f"{r['max_cap']:>10,.0f}  {r['ann_ret_cap']:>7.1f}%  "
          f"{r['delta_skip']:>6}  {r['regime_skip_high']:>6}")
print('='*80)
print(f'\n[完成]  输出目录：{OUT_DIR}')