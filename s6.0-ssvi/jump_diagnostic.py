#!/usr/bin/env python3
"""
jump_diagnostic.py — 跳空与日内大幅波动下的 IV 行为诊断
================================================================
核心问题：
  当标的价格大幅跳动时，波动率曲面是"固定"在行权价处（sticky strike）
  还是随标的价格一起平移（sticky delta）？

Derman (1999) 粘性系数定义：
  设 ATM 隐波变化量 ΔσATM，标的移动 ΔS/S，当前 ATM 的偏度斜率 skew ≡ ∂σ/∂(k)（k=log(K/S)）

  粘性比率  R = ΔσATM / (−skew × ΔS/S)

  R ≈ 0  → sticky delta：波动率曲面随标的平移，ATM vol 不变
  R ≈ 1  → sticky strike：各行权价 vol 不动，ATM vol 随标的移动而变化
  R > 1  → 超调（市场恐慌，vol 跳得比 sticky strike 预测更多）
  R < 0  → 反向（罕见，上涨时 ATM vol 也升）

跳空事件定义（两类）：
  1. Gap Jump：隔夜跳空（开盘价 vs 前收盘价）绝对值 ≥ 1.5%
  2. Intraday Jump：日内任意 15 分钟内标的移动 ≥ 1.5%

对每个事件，提取跳空前后多个时间窗口的期权快照，分析：
  1. ATM IV 变化（M0 / M1 分开）
  2. 各固定行权价 IV 变化（sticky strike 指标）
  3. 各固定 delta 的 IV 变化（sticky delta 指标）
  4. 曲面偏度变化（skew slope）
  5. 期限结构变化（forward variance）
  6. 粘性比率 R 的分布与 Regime 依赖性

应用于波动率曲面套利的建议由诊断结果自动生成。

输出：
  jump_diagnostic_XXXXXXXX_events.csv      所有跳空事件明细
  jump_diagnostic_XXXXXXXX_stickiness.csv  逐事件粘性比率
  jump_diagnostic_XXXXXXXX_report.png      完整诊断图表（8页）
================================================================
"""

from __future__ import annotations

import glob
import warnings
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
from scipy.stats import pearsonr, spearmanr, linregress

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

JUMP_THR_GAP       = 0.015   # 隔夜跳空阈值（|gap| ≥ 1.5%）
JUMP_THR_INTRADAY  = 0.015   # 日内跳幅阈值（15min 内 |ΔS| ≥ 1.5%）
INTRADAY_WINDOW    = 15      # 检测日内跳空的滚动窗口（分钟）

ATM_KF_LO = 0.97
ATM_KF_HI = 1.03
SKEW_KF_LO = 0.90
SKEW_KF_HI = 1.10

# 跳空后观察时间窗口（分钟）
OBS_WINDOWS = [5, 15, 30, 60, 120, 240]

# Regime
REGIME_WINDOW      = 240
VOV_WINDOW         = 1200
REGIME_VOV_LOW_PCT = 33.3
REGIME_VOV_HIGH_PCT= 66.6

RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_jump_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _out(name: str) -> Path:
    return OUT_DIR / f'jump_diagnostic_{RUN_TS}_{name}'


print(f'[输出目录] {OUT_DIR}')

# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'exp_slot', 'iv', 'delta',
    'bid1', 'ask1', 'bid1_volume',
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
df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['iv', 'delta', 'bid1', 'ask1', 'bid1_volume', 'mid_price',
            'index_close', 'F', 'T_year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
df['trade_date'] = df['minute'].dt.normalize()

_kf = df['strike_price'] / df['F'].replace(0, np.nan)
df['kf'] = np.where(df['F'].notna() & (df['F'] > 0), _kf, np.nan)
df['log_k'] = np.where(df['kf'].between(0.5, 2.0), np.log(df['kf'].clip(0.5, 2.0)), np.nan)
del _kf

all_trade_dates = sorted(df['trade_date'].unique())
all_minutes     = sorted(df['minute'].unique())
minute_set      = set(all_minutes)
gb              = df.groupby('minute', sort=True)

print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')
print(f'  交易日：{len(all_trade_dates)}  分钟：{len(all_minutes):,}')

# ══════════════════════════════════════════════════════════════
#  2. 标的价格序列 & Regime
# ══════════════════════════════════════════════════════════════
print('[2/8] 构建标的价格序列 & Regime...')

# 每分钟标的价格（用 M0 期权的 index_close）
spot_ts = (
    df[df['exp_slot'] == 1]
    .groupby('minute')['index_close'].first()
    .sort_index()
    .replace(0, np.nan)
    .dropna()
)

daily_close = (
    df[df['exp_slot'] == 1]
    .groupby('trade_date')['index_close'].last()
    .sort_index()
    .replace(0, np.nan)
    .dropna()
)
daily_open = (
    df[df['exp_slot'] == 1]
    .groupby('trade_date')['index_close'].first()
    .sort_index()
    .replace(0, np.nan)
    .dropna()
)

# Regime（Vol of Vol）
log_ret  = np.log(spot_ts / spot_ts.shift(1))
realized = (log_ret
            .rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW // 4))
            .std() * np.sqrt(240))
vov_raw  = (realized
            .rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW // 4))
            .std().dropna())
vov_s    = vov_raw.shift(1).dropna()
vov_lo   = vov_s.quantile(REGIME_VOV_LOW_PCT / 100)
vov_hi   = vov_s.quantile(REGIME_VOV_HIGH_PCT / 100)

regime_lk: dict[pd.Timestamp, str] = {}
for ts, v in vov_s.items():
    if v <= vov_lo:    regime_lk[ts] = 'LOW'
    elif v >= vov_hi:  regime_lk[ts] = 'HIGH'
    else:              regime_lk[ts] = 'MID'

def _get_regime(t: pd.Timestamp) -> str:
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))

print(f'  VoV 阈值：LOW≤{vov_lo:.4f}  HIGH≥{vov_hi:.4f}')

# ══════════════════════════════════════════════════════════════
#  3. 检测跳空事件
# ══════════════════════════════════════════════════════════════
print('[3/8] 检测跳空事件...')

jump_events: list[dict] = []

# --- 类型 A: 隔夜跳空（Gap Jump）---
for i in range(1, len(all_trade_dates)):
    today = all_trade_dates[i]
    prev  = all_trade_dates[i - 1]
    c_prev = daily_close.get(prev, np.nan)
    o_now  = daily_open.get(today, np.nan)
    if pd.isna(c_prev) or pd.isna(o_now) or c_prev <= 0:
        continue
    gap = (o_now - c_prev) / c_prev
    if abs(gap) >= JUMP_THR_GAP:
        # 开盘后第一个分钟作为事件时间
        today_mins = [m for m in all_minutes if m.normalize() == today]
        if today_mins:
            jump_events.append({
                'event_time': today_mins[0],
                'event_type': 'gap_open',
                'jump_pct':   gap,
                'spot_before': c_prev,
                'spot_at':    o_now,
            })

# --- 类型 B: 日内大幅波动（Intraday Jump）---
# 用 15 分钟滚动窗口检测 ΔS/S ≥ 1.5%
spot_df = spot_ts.reset_index()
spot_df.columns = ['minute', 'spot']
spot_df['trade_date'] = spot_df['minute'].dt.normalize()

for td, grp in spot_df.groupby('trade_date'):
    grp = grp.sort_values('minute').reset_index(drop=True)
    if len(grp) < INTRADAY_WINDOW + 1:
        continue
    for j in range(INTRADAY_WINDOW, len(grp)):
        s_now  = grp.loc[j, 'spot']
        s_prev = grp.loc[j - INTRADAY_WINDOW, 'spot']
        if pd.isna(s_now) or pd.isna(s_prev) or s_prev <= 0:
            continue
        chg = (s_now - s_prev) / s_prev
        if abs(chg) >= JUMP_THR_INTRADAY:
            # 去重：同方向事件间距至少 30 分钟
            t_now = grp.loc[j, 'minute']
            # 检查是否与已有事件过近
            too_close = any(
                abs((e['event_time'] - t_now).total_seconds()) < 1800
                and e['event_time'].normalize() == td
                for e in jump_events
                if e['event_type'] == 'intraday'
            )
            if not too_close:
                jump_events.append({
                    'event_time': t_now,
                    'event_type': 'intraday',
                    'jump_pct':   chg,
                    'spot_before': s_prev,
                    'spot_at':    s_now,
                })

# 排序，过滤重复
jump_events.sort(key=lambda x: x['event_time'])

gap_n      = sum(1 for e in jump_events if e['event_type'] == 'gap_open')
intra_n    = sum(1 for e in jump_events if e['event_type'] == 'intraday')
print(f'  跳空事件总数：{len(jump_events)}')
print(f'    Gap open（≥1.5%）：{gap_n}')
print(f'    Intraday（15min ≥1.5%）：{intra_n}')


# ══════════════════════════════════════════════════════════════
#  辅助：提取某时刻的期权曲面快照
# ══════════════════════════════════════════════════════════════

def _snap_surface(t: pd.Timestamp, slot: int) -> Optional[pd.DataFrame]:
    """
    返回时刻 t、exp_slot=slot 的期权快照：
    columns: call_put, strike_price, iv, delta, kf, log_k, F, T_year
    """
    if t not in minute_set:
        # 找最近的已有分钟
        idx = np.searchsorted(all_minutes, t)
        if idx >= len(all_minutes):
            return None
        t = all_minutes[idx]
    ms = gb.get_group(t)
    s  = ms[
        (ms['exp_slot'] == slot)
        & ms['iv'].notna() & (ms['iv'] > 0.01) & (ms['iv'] < 5.0)
        & ms['kf'].between(SKEW_KF_LO, SKEW_KF_HI)
    ].copy()
    if s.empty:
        return None
    return s[['call_put', 'strike_price', 'iv', 'delta', 'kf', 'log_k', 'F', 'T_year']].copy()


def _atm_iv(snap: Optional[pd.DataFrame], cp: str = 'C') -> float:
    """提取 ATM IV（kf 最接近 1.0 的行权价均值）。"""
    if snap is None:
        return np.nan
    s = snap[(snap['call_put'] == cp) & snap['kf'].between(ATM_KF_LO, ATM_KF_HI)]
    if s.empty:
        s = snap[(snap['call_put'] == cp)]
        if s.empty:
            return np.nan
        return float(s.iloc[(s['kf'] - 1.0).abs().argsort()[:2]]['iv'].mean())
    return float(s['iv'].mean())


def _skew_slope(snap: Optional[pd.DataFrame], cp: str = 'C') -> float:
    """
    用 OLS 拟合 iv ~ log_k 的斜率（∂σ/∂k），只用 kf ∈ [0.93, 1.07] 段。
    负斜率 = 正常负偏度（call 侧）。
    """
    if snap is None:
        return np.nan
    s = snap[(snap['call_put'] == cp) & snap['kf'].between(0.93, 1.07)].dropna(subset=['log_k', 'iv'])
    if len(s) < 3:
        return np.nan
    slope, _, _, _, _ = linregress(s['log_k'].values, s['iv'].values)
    return float(slope)


def _iv_at_delta(snap: Optional[pd.DataFrame], target_delta: float,
                 cp: str = 'C', tol: float = 0.08) -> float:
    """
    在快照中找 delta 最接近 target_delta 的期权 IV（用于 sticky delta 分析）。
    call delta ∈ (0,1)，put delta ∈ (-1,0)。
    """
    if snap is None or 'delta' not in snap.columns:
        return np.nan
    s = snap[snap['call_put'] == cp].dropna(subset=['delta', 'iv'])
    if s.empty:
        return np.nan
    diffs = (s['delta'] - target_delta).abs()
    best  = diffs.idxmin()
    if diffs[best] > tol:
        return np.nan
    return float(s.loc[best, 'iv'])


def _iv_at_strike(snap: Optional[pd.DataFrame], K: float,
                  cp: str = 'C') -> float:
    """在快照中找最接近 K 的行权价 IV（用于 sticky strike 分析）。"""
    if snap is None:
        return np.nan
    s = snap[snap['call_put'] == cp].dropna(subset=['strike_price', 'iv'])
    if s.empty:
        return np.nan
    best = (s['strike_price'] - K).abs().idxmin()
    return float(s.loc[best, 'iv'])


# ══════════════════════════════════════════════════════════════
#  4. 逐事件分析
# ══════════════════════════════════════════════════════════════
print('[4/8] 逐事件分析（stickiness ratio & IV 结构变化）...')

records = []

for ev in jump_events:
    t0      = ev['event_time']
    jump_p  = ev['jump_pct']
    s0      = ev['spot_before']
    s1      = ev['spot_at']
    regime  = _get_regime(t0)

    # 跳空前的基准快照（gap open 用前日收盘前5min；intraday 用跳空前15min）
    if ev['event_type'] == 'gap_open':
        prev_td   = all_trade_dates[all_trade_dates.index(t0.normalize()) - 1]
        prev_mins = [m for m in all_minutes if m.normalize() == prev_td]
        t_before  = prev_mins[-1] if prev_mins else t0 - pd.Timedelta(minutes=5)
    else:
        t_before = t0 - pd.Timedelta(minutes=INTRADAY_WINDOW)

    snap_m0_before = _snap_surface(t_before, slot=1)
    snap_m1_before = _snap_surface(t_before, slot=2)

    atm_iv_m0_before = _atm_iv(snap_m0_before)
    atm_iv_m1_before = _atm_iv(snap_m1_before)
    skew_before      = _skew_slope(snap_m0_before)

    # 跳空后多个时间窗口
    for hw in OBS_WINDOWS:
        t_after   = t0 + pd.Timedelta(minutes=hw)
        snap_m0_a = _snap_surface(t_after, slot=1)
        snap_m1_a = _snap_surface(t_after, slot=2)

        atm_iv_m0_after = _atm_iv(snap_m0_a)
        atm_iv_m1_after = _atm_iv(snap_m1_a)
        skew_after       = _skew_slope(snap_m0_a)

        # ── Sticky delta 指标：固定 delta 处的 IV 变化 ──
        # delta=0.5 ≈ ATM call；delta=-0.5 ≈ ATM put
        iv_d50_before  = _iv_at_delta(snap_m0_before, 0.50,  'C')
        iv_d50_after   = _iv_at_delta(snap_m0_a,       0.50,  'C')
        iv_dm50_before = _iv_at_delta(snap_m0_before, -0.50,  'P')
        iv_dm50_after  = _iv_at_delta(snap_m0_a,       -0.50,  'P')
        # OTM put (delta=-0.25)
        iv_d25p_before = _iv_at_delta(snap_m0_before, -0.25,  'P')
        iv_d25p_after  = _iv_at_delta(snap_m0_a,       -0.25,  'P')
        # OTM call (delta=0.25)
        iv_d25c_before = _iv_at_delta(snap_m0_before,  0.25,  'C')
        iv_d25c_after  = _iv_at_delta(snap_m0_a,        0.25,  'C')

        # ── Sticky strike 指标：固定行权价处的 IV 变化 ──
        # 取跳空前 ATM 对应的行权价（K ≈ S_before）
        K_atm_old = round(s0 / 100) * 100  # 近似整百行权价
        iv_k_fixed_before = _iv_at_strike(snap_m0_before, K_atm_old, 'C')
        iv_k_fixed_after  = _iv_at_strike(snap_m0_a,       K_atm_old, 'C')

        # ── 粘性比率 R ──
        # R = ΔσATM / (−skew × ΔS/S)
        d_atm_iv = atm_iv_m0_after - atm_iv_m0_before
        if (pd.notna(skew_before) and skew_before != 0
                and abs(jump_p) > 1e-4
                and pd.notna(d_atm_iv)):
            # sticky strike predicts ΔσATM = -skew × ΔS/S
            sticky_strike_pred = -skew_before * jump_p
            R = d_atm_iv / sticky_strike_pred if abs(sticky_strike_pred) > 1e-6 else np.nan
        else:
            R = np.nan

        # ── 期限结构变化 ──
        if (pd.notna(atm_iv_m0_before) and pd.notna(atm_iv_m1_before)
                and pd.notna(atm_iv_m0_after) and pd.notna(atm_iv_m1_after)):
            term_spread_before = atm_iv_m1_before - atm_iv_m0_before
            term_spread_after  = atm_iv_m1_after  - atm_iv_m0_after
            d_term_spread      = term_spread_after - term_spread_before
        else:
            term_spread_before = term_spread_after = d_term_spread = np.nan

        # ── 变化量汇总 ──
        rec = {
            'event_time':       t0,
            'event_type':       ev['event_type'],
            'jump_pct':         round(jump_p * 100, 3),
            'jump_direction':   'up' if jump_p > 0 else 'down',
            'spot_before':      round(s0, 2),
            'spot_after':       round(s1, 2),
            'obs_window_min':   hw,
            'regime':           regime,

            # ATM IV 变化
            'atm_iv_m0_before': round(atm_iv_m0_before, 4),
            'atm_iv_m0_after':  round(atm_iv_m0_after,  4),
            'datm_iv_m0':       round(d_atm_iv, 4) if pd.notna(d_atm_iv) else np.nan,
            'atm_iv_m1_before': round(atm_iv_m1_before, 4),
            'atm_iv_m1_after':  round(atm_iv_m1_after,  4),
            'datm_iv_m1':       round(atm_iv_m1_after - atm_iv_m1_before, 4)
                                 if pd.notna(atm_iv_m1_after) and pd.notna(atm_iv_m1_before) else np.nan,

            # 偏度变化
            'skew_before':      round(skew_before, 4) if pd.notna(skew_before) else np.nan,
            'skew_after':       round(skew_after,  4) if pd.notna(skew_after)  else np.nan,
            'dskew':            round(skew_after - skew_before, 4)
                                 if pd.notna(skew_after) and pd.notna(skew_before) else np.nan,

            # 期限结构
            'term_spread_before': round(term_spread_before, 4) if pd.notna(term_spread_before) else np.nan,
            'term_spread_after':  round(term_spread_after,  4) if pd.notna(term_spread_after)  else np.nan,
            'd_term_spread':      round(d_term_spread, 4) if pd.notna(d_term_spread) else np.nan,

            # Sticky delta 指标（固定 delta 处的 IV 变化 ≈ 0 → sticky delta）
            'div_d50c':   round(iv_d50_after  - iv_d50_before,  4) if pd.notna(iv_d50_after)  and pd.notna(iv_d50_before)  else np.nan,
            'div_d50p':   round(iv_dm50_after - iv_dm50_before, 4) if pd.notna(iv_dm50_after) and pd.notna(iv_dm50_before) else np.nan,
            'div_d25c':   round(iv_d25c_after - iv_d25c_before, 4) if pd.notna(iv_d25c_after) and pd.notna(iv_d25c_before) else np.nan,
            'div_d25p':   round(iv_d25p_after - iv_d25p_before, 4) if pd.notna(iv_d25p_after) and pd.notna(iv_d25p_before) else np.nan,

            # Sticky strike 指标（固定行权价处的 IV 变化 ≈ 0 → sticky strike）
            'div_k_fixed_c': round(iv_k_fixed_after - iv_k_fixed_before, 4)
                              if pd.notna(iv_k_fixed_after) and pd.notna(iv_k_fixed_before) else np.nan,

            # 粘性比率 R
            'stickiness_R': round(R, 3) if pd.notna(R) else np.nan,
        }
        records.append(rec)

ev_df = pd.DataFrame(records)
ev_df.to_csv(_out('events.csv'), index=False, encoding='utf-8-sig')
print(f'  事件记录：{len(jump_events)} 个事件 × {len(OBS_WINDOWS)} 窗口 = {len(ev_df)} 行')

# ══════════════════════════════════════════════════════════════
#  5. 粘性统计汇总
# ══════════════════════════════════════════════════════════════
print('[5/8] 汇总粘性比率与 IV 响应统计...')

# 只用 obs_window=30min 做主分析（短窗口噪声小，长窗口混入其他事件）
main_df = ev_df[ev_df['obs_window_min'] == 30].copy()

def _stat_block(df: pd.DataFrame, label: str) -> dict:
    r_vals = df['stickiness_R'].dropna()
    divd   = df['div_d50c'].dropna()
    divk   = df['div_k_fixed_c'].dropna()
    datm   = df['datm_iv_m0'].dropna()
    return {
        'label':    label,
        'n':        len(df),
        'R_median': round(r_vals.median(), 3) if len(r_vals) > 0 else np.nan,
        'R_mean':   round(r_vals.mean(),   3) if len(r_vals) > 0 else np.nan,
        'R_std':    round(r_vals.std(),    3) if len(r_vals) > 0 else np.nan,
        'div_delta50_mean': round(divd.mean(), 4) if len(divd) > 0 else np.nan,  # ~0 → sticky delta
        'div_k_fixed_mean': round(divk.mean(), 4) if len(divk) > 0 else np.nan,  # ~0 → sticky strike
        'datm_iv_mean':     round(datm.mean(), 4) if len(datm) > 0 else np.nan,
    }

stats_rows = []
stats_rows.append(_stat_block(main_df, 'ALL'))
for et in ['gap_open', 'intraday']:
    sub = main_df[main_df['event_type'] == et]
    if len(sub) > 0:
        stats_rows.append(_stat_block(sub, f'type={et}'))
for jd in ['up', 'down']:
    sub = main_df[main_df['jump_direction'] == jd]
    if len(sub) > 0:
        stats_rows.append(_stat_block(sub, f'direction={jd}'))
for rg in ['LOW', 'MID', 'HIGH']:
    sub = main_df[main_df['regime'] == rg]
    if len(sub) > 0:
        stats_rows.append(_stat_block(sub, f'regime={rg}'))

stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv(_out('stickiness.csv'), index=False, encoding='utf-8-sig')

print('\n  ─── 粘性比率 R (obs_window=30min) ───')
print('  R≈0: sticky delta  |  R≈1: sticky strike  |  R>1: 超调')
print(f'  {"标签":<25}  {"N":>4}  {"R中位":>7}  {"R均值":>7}  {"R标准差":>7}  '
      f'{"Δiv@δ50":>9}  {"Δiv@K固定":>10}')
for _, row in stats_df.iterrows():
    print(f'  {row["label"]:<25}  {int(row["n"]):>4}  '
          f'{row["R_median"]:>7.3f}  {row["R_mean"]:>7.3f}  {row["R_std"]:>7.3f}  '
          f'{row["div_delta50_mean"]:>9.4f}  {row["div_k_fixed_mean"]:>10.4f}')

# ══════════════════════════════════════════════════════════════
#  6. 期限结构响应分析（forward var 变化）
# ══════════════════════════════════════════════════════════════
print('\n[6/8] 期限结构响应分析...')

# 分析 d_term_spread vs jump_pct 的关系
ts_df = ev_df[ev_df['obs_window_min'] == 30].dropna(subset=['d_term_spread', 'jump_pct'])
if len(ts_df) >= 5:
    slope, intercept, r, p, se = linregress(ts_df['jump_pct'], ts_df['d_term_spread'])
    print(f'  M1-M0 IV 期限利差变化 vs 跳空幅度：')
    print(f'    slope={slope:.4f}  intercept={intercept:.4f}  R²={r**2:.3f}  p={p:.4f}')
    print(f'  解读：跳空1%，期限利差变化 {slope:.4f}（正=M0 IV 上升更多，期限结构反转）')

# ══════════════════════════════════════════════════════════════
#  7. 应用于 SSVI 套利的解读
# ══════════════════════════════════════════════════════════════
print('\n[7/8] 生成套利应用建议...')

all_R = main_df['stickiness_R'].dropna()
med_R = all_R.median() if len(all_R) > 0 else np.nan

print('\n  ══════════════════════════════════════════════════════')
print('  跳空环境下 SSVI 曲面套利应用建议')
print('  ══════════════════════════════════════════════════════')

if pd.notna(med_R):
    if med_R < 0.3:
        regime_type = 'sticky delta'
        implication = (
            '  标的移动后波动率曲面整体平移（log(K/S)不变处 IV 不变）。\n'
            '  → ATM IV 对跳空相对稳定，SSVI θ(T) 变化由真实波动率驱动而非纯价格移动。\n'
            '  → sell_near 信号中 z_fwd 的参照均值（EWMA）在跳空后仍有效，无需强制重置。\n'
            '  → 跳空后若 z_fwd 剧烈跳动，主要来自 forward var 的真实期限结构变化，信号可信。\n'
            '  → 注意：sell_near（卖 M0）在 sticky delta 市场中，下跌后 M0 IV 随曲面上升，\n'
            '    持有 sell_near 敞口会产生浮亏，应设置跳空冷却（当前 JUMP_COOLDOWN_MIN=60）。'
        )
    elif med_R < 0.7:
        regime_type = '介于 sticky delta 与 sticky strike 之间（混合型）'
        implication = (
            '  市场在 sticky delta 与 sticky strike 之间切换，跳空后 ATM IV 有部分调整。\n'
            '  → 跳空后 30-60min 内 SSVI 参数（尤其 θ_M0）会发生显著漂移，\n'
            '    此时 params_cache 中的参照值已过时，z_fwd 信号噪声增大。\n'
            '  → 建议：跳空冷却期内不开新仓（当前设置已涵盖）；\n'
            '    对已有持仓，关注 M0 ATM IV 是否高于 M1 ATM IV（期限结构倒挂信号）。\n'
            '  → 如果发现 d_term_spread < 0（跳空后 M0 IV 上升幅度大于 M1），\n'
            '    sell_near 持仓的 richness 会快速消耗，是典型的 squeeze 场景。'
        )
    else:
        regime_type = 'sticky strike（强）'
        implication = (
            '  固定行权价 IV 基本不变，ATM IV 随标的移动而变化（新 ATM = 旧 OTM 的 IV）。\n'
            '  → 下跌时，ATM vol 跳升（因为新 ATM 对应的旧 IV 受负偏度影响更高）。\n'
            '  → sell_near 在下跌时会立刻被动亏损，因为 M0 ATM IV 跳升使空方头寸亏损。\n'
            '  → 关键机会：下跌触发 z_fwd 正偏（M0 ATM IV 升幅 > M1），如果期限结构临时\n'
            '    倒挂（M0 IV > M1 IV），这是均值回归做多期限利差（buy_near）的机会。\n'
            '  → 粘性比率 R 接近 1 意味着 SSVI z_fwd 信号在跳空后有较强预测力：\n'
            '    极端 z_fwd（如 > 2σ）对应的期限结构失衡更可能均值回归。'
        )
    print(f'\n  本数据集主要粘性类型：{regime_type}（中位 R={med_R:.3f}）')
    print(implication)

# 跳空方向的不对称性
up_R   = main_df.loc[main_df['jump_direction'] == 'up',   'stickiness_R'].dropna()
down_R = main_df.loc[main_df['jump_direction'] == 'down', 'stickiness_R'].dropna()
if len(up_R) > 0 and len(down_R) > 0:
    print(f'\n  跳空方向不对称性：')
    print(f'    上涨跳空 R 中位数：{up_R.median():.3f}  (n={len(up_R)})')
    print(f'    下跌跳空 R 中位数：{down_R.median():.3f}  (n={len(down_R)})')
    if down_R.median() > up_R.median() + 0.15:
        print('  → 下跌时 R 更大（更接近 sticky strike），上涨时更接近 sticky delta。')
        print('    这是典型的 MO 期权市场特征：恐慌性下跌时 vol 跳升 > 理论值。')
    elif up_R.median() > down_R.median() + 0.15:
        print('  → 上涨时 R 更大，下跌时反而更接近 sticky delta，不寻常。')
    else:
        print('  → 上涨/下跌的粘性行为基本对称。')

# Regime 条件
print(f'\n  Regime 条件下的粘性比率：')
for rg in ['LOW', 'MID', 'HIGH']:
    sub = main_df.loc[main_df['regime'] == rg, 'stickiness_R'].dropna()
    if len(sub) > 0:
        print(f'    {rg}: n={len(sub)}  R_median={sub.median():.3f}  R_mean={sub.mean():.3f}')

print('\n  期限结构对跳空的响应（关键风险点）：')
for jd in ['up', 'down']:
    sub = main_df.loc[main_df['jump_direction'] == jd].dropna(subset=['d_term_spread', 'datm_iv_m0'])
    if len(sub) > 0:
        print(f'    {jd}: ΔATMiv_M0={sub["datm_iv_m0"].mean():+.4f}  '
              f'Δterm_spread(M1-M0)={sub["d_term_spread"].mean():+.4f}')
        if jd == 'down' and sub['d_term_spread'].mean() < -0.005:
            print('      ⚠ 下跌时 M0 IV 升幅显著大于 M1，期限结构临时倒挂风险较高！')
            print('        sell_near 持仓在此类跳空后面临 squeeze，持仓时间越长越危险。')

# ══════════════════════════════════════════════════════════════
#  8. 可视化
# ══════════════════════════════════════════════════════════════
print('\n[8/8] 绘制图表...')

C_UP   = '#e74c3c'   # 上涨/红
C_DN   = '#3498db'   # 下跌/蓝
C_NEU  = '#95a5a6'
C_DARK = '#2c3e50'
C_GRN  = '#2ecc71'

fig = plt.figure(figsize=(20, 22))
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.50, wspace=0.38)

# ──────────────────────────────────────────────────────────────
# Panel 1：跳空事件幅度分布（gap vs intraday，上涨 vs 下跌）
# ──────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
for et, color, label in [('gap_open', C_UP, 'Gap Open'), ('intraday', C_DN, 'Intraday')]:
    sub = main_df[main_df['event_type'] == et]['jump_pct']
    if len(sub) > 0:
        ax1.hist(sub, bins=20, alpha=0.6, color=color, label=f'{label} (n={len(sub)})',
                 edgecolor='white', lw=0.3)
ax1.axvline(0, color=C_NEU, lw=1, ls='--')
ax1.axvline( JUMP_THR_GAP * 100, color=C_UP, lw=1, ls=':', alpha=0.5)
ax1.axvline(-JUMP_THR_GAP * 100, color=C_DN, lw=1, ls=':', alpha=0.5)
ax1.set_title('跳空幅度分布 (%)', fontsize=10)
ax1.set_xlabel('jump_pct (%)')
ax1.legend(fontsize=8)

# ──────────────────────────────────────────────────────────────
# Panel 2：ATM IV 变化 vs 跳空幅度（obs=30min）
# ──────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
_p = main_df.dropna(subset=['datm_iv_m0', 'jump_pct'])
colors_p = [C_UP if jd == 'up' else C_DN for jd in _p['jump_direction']]
ax2.scatter(_p['jump_pct'], _p['datm_iv_m0'] * 100,
            c=colors_p, alpha=0.7, s=30)
if len(_p) >= 3:
    sl, ic, *_ = linregress(_p['jump_pct'], _p['datm_iv_m0'])
    xs = np.linspace(_p['jump_pct'].min(), _p['jump_pct'].max(), 50)
    ax2.plot(xs, (sl * xs + ic) * 100, color=C_DARK, lw=1.5,
             label=f'slope={sl:.3f}')
ax2.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax2.axvline(0, color=C_NEU, lw=0.8, ls='--')
ax2.set_xlabel('jump_pct (%)')
ax2.set_ylabel('ΔATM IV M0 (ppts)')
ax2.set_title('ATM IV 响应 vs 跳空（+30min）', fontsize=10)
ax2.legend(fontsize=8)

# ──────────────────────────────────────────────────────────────
# Panel 3：粘性比率 R 分布（30min 窗口）
# ──────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
r_vals = main_df['stickiness_R'].dropna()
ax3.hist(r_vals, bins=25, color=C_DARK, alpha=0.75, edgecolor='white', lw=0.3)
ax3.axvline(0, color=C_GRN,  lw=1.5, ls='--', label='R=0 (sticky delta)')
ax3.axvline(1, color=C_UP,   lw=1.5, ls='--', label='R=1 (sticky strike)')
if len(r_vals) > 0:
    ax3.axvline(r_vals.median(), color='orange', lw=1.5, ls='-',
                label=f'median={r_vals.median():.2f}')
ax3.set_title('粘性比率 R 分布 (+30min)', fontsize=10)
ax3.set_xlabel('R')
ax3.legend(fontsize=7)

# ──────────────────────────────────────────────────────────────
# Panel 4：R 随观察窗口的演变（均值 ± 1σ）
# ──────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
r_by_window = (ev_df.groupby('obs_window_min')['stickiness_R']
               .agg(['mean', 'std', 'count']).reset_index())
ax4.plot(r_by_window['obs_window_min'], r_by_window['mean'],
         marker='o', color=C_DARK, lw=2, label='R mean')
ax4.fill_between(
    r_by_window['obs_window_min'],
    r_by_window['mean'] - r_by_window['std'],
    r_by_window['mean'] + r_by_window['std'],
    alpha=0.2, color=C_DARK
)
ax4.axhline(0, color=C_GRN, lw=1, ls='--', label='sticky delta')
ax4.axhline(1, color=C_UP,  lw=1, ls='--', label='sticky strike')
ax4.set_xlabel('观察窗口（分钟）')
ax4.set_ylabel('R')
ax4.set_title('粘性比率随时间的演变', fontsize=10)
ax4.legend(fontsize=7)

# ──────────────────────────────────────────────────────────────
# Panel 5：fixed delta IV 变化（sticky delta 检验）
#   sticky delta → Δiv_at_fixed_delta ≈ 0
# ──────────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
_d = main_df.dropna(subset=['div_d50c'])
ax5.scatter(_d['jump_pct'], _d['div_d50c'] * 100,
            c=[C_UP if jd == 'up' else C_DN for jd in _d['jump_direction']],
            alpha=0.7, s=25, label='Δiv @ delta=0.5 call')
if len(_d) >= 3:
    sl2, ic2, *_ = linregress(_d['jump_pct'], _d['div_d50c'])
    xs2 = np.linspace(_d['jump_pct'].min(), _d['jump_pct'].max(), 50)
    ax5.plot(xs2, (sl2 * xs2 + ic2) * 100, color=C_DARK, lw=1.2,
             label=f'slope={sl2:.3f}')
ax5.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax5.axvline(0, color=C_NEU, lw=0.8, ls='--')
ax5.set_xlabel('jump_pct (%)')
ax5.set_ylabel('ΔIV @ fixed delta=0.5 (ppts)')
ax5.set_title('Sticky Delta 检验：固定 delta=0.5 处 IV 变化', fontsize=10)
ax5.legend(fontsize=7)
ax5_note = '近零 → sticky delta | 显著非零 → sticky strike'
ax5.text(0.02, 0.02, ax5_note, transform=ax5.transAxes, fontsize=7, color='gray')

# ──────────────────────────────────────────────────────────────
# Panel 6：fixed strike IV 变化（sticky strike 检验）
#   sticky strike → Δiv_at_fixed_K ≈ 0
# ──────────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
_k = main_df.dropna(subset=['div_k_fixed_c'])
ax6.scatter(_k['jump_pct'], _k['div_k_fixed_c'] * 100,
            c=[C_UP if jd == 'up' else C_DN for jd in _k['jump_direction']],
            alpha=0.7, s=25)
if len(_k) >= 3:
    sl3, ic3, *_ = linregress(_k['jump_pct'], _k['div_k_fixed_c'])
    xs3 = np.linspace(_k['jump_pct'].min(), _k['jump_pct'].max(), 50)
    ax6.plot(xs3, (sl3 * xs3 + ic3) * 100, color=C_DARK, lw=1.2,
             label=f'slope={sl3:.3f}')
ax6.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax6.axvline(0, color=C_NEU, lw=0.8, ls='--')
ax6.set_xlabel('jump_pct (%)')
ax6.set_ylabel('ΔIV @ fixed K_ATM_old (ppts)')
ax6.set_title('Sticky Strike 检验：固定旧ATM行权价处 IV 变化', fontsize=10)
if len(_k) >= 3:
    ax6.legend(fontsize=7)
ax6_note = '近零 → sticky strike | 随跳空同向 → sticky delta'
ax6.text(0.02, 0.02, ax6_note, transform=ax6.transAxes, fontsize=7, color='gray')

# ──────────────────────────────────────────────────────────────
# Panel 7：期限结构变化 vs 跳空幅度
# ──────────────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
_ts = main_df.dropna(subset=['d_term_spread', 'jump_pct'])
colors_ts = [C_UP if jd == 'up' else C_DN for jd in _ts['jump_direction']]
ax7.scatter(_ts['jump_pct'], _ts['d_term_spread'] * 100,
            c=colors_ts, alpha=0.7, s=30)
if len(_ts) >= 3:
    sl4, ic4, r4, *_ = linregress(_ts['jump_pct'], _ts['d_term_spread'])
    xs4 = np.linspace(_ts['jump_pct'].min(), _ts['jump_pct'].max(), 50)
    ax7.plot(xs4, (sl4 * xs4 + ic4) * 100, color=C_DARK, lw=1.5,
             label=f'slope={sl4:.4f}  R²={r4**2:.2f}')
ax7.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax7.axvline(0, color=C_NEU, lw=0.8, ls='--')
ax7.set_xlabel('jump_pct (%)')
ax7.set_ylabel('Δ期限利差 M1-M0 (ppts)')
ax7.set_title('期限结构响应（+30min）', fontsize=10)
ax7.legend(fontsize=8)

# ──────────────────────────────────────────────────────────────
# Panel 8：偏度变化 vs 跳空幅度
# ──────────────────────────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
_sk = main_df.dropna(subset=['dskew', 'jump_pct'])
colors_sk = [C_UP if jd == 'up' else C_DN for jd in _sk['jump_direction']]
ax8.scatter(_sk['jump_pct'], _sk['dskew'],
            c=colors_sk, alpha=0.7, s=30)
if len(_sk) >= 3:
    sl5, ic5, *_ = linregress(_sk['jump_pct'], _sk['dskew'])
    xs5 = np.linspace(_sk['jump_pct'].min(), _sk['jump_pct'].max(), 50)
    ax8.plot(xs5, sl5 * xs5 + ic5, color=C_DARK, lw=1.5, label=f'slope={sl5:.3f}')
ax8.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax8.axvline(0, color=C_NEU, lw=0.8, ls='--')
ax8.set_xlabel('jump_pct (%)')
ax8.set_ylabel('Δskew (∂IV/∂k)')
ax8.set_title('偏度斜率变化 vs 跳空幅度（+30min）', fontsize=10)
ax8.legend(fontsize=8)
ax8_note = '下跌时负斜率变陡（更负） → 市场恐慌性购买保护'
ax8.text(0.02, 0.02, ax8_note, transform=ax8.transAxes, fontsize=7, color='gray')

# ──────────────────────────────────────────────────────────────
# Panel 9：Regime 条件下的 R 分布（箱形图）
# ──────────────────────────────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
regime_order = ['LOW', 'MID', 'HIGH']
r_by_regime  = [main_df.loc[main_df['regime'] == rg, 'stickiness_R'].dropna().values
                for rg in regime_order]
bp = ax9.boxplot(r_by_regime, labels=regime_order, patch_artist=True,
                 medianprops={'color': 'white', 'lw': 2})
colors_rg = ['#3498db', '#95a5a6', '#e74c3c']
for patch, color in zip(bp['boxes'], colors_rg):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax9.axhline(0, color=C_GRN, lw=1, ls='--', label='sticky delta')
ax9.axhline(1, color=C_UP,  lw=1, ls='--', label='sticky strike')
ax9.set_title('Regime 下的粘性比率 R', fontsize=10)
ax9.set_ylabel('R')
ax9.legend(fontsize=7)

# ──────────────────────────────────────────────────────────────
# Panel 10：ATM IV 时序（典型跳空事件）
# ──────────────────────────────────────────────────────────────
ax10 = fig.add_subplot(gs[3, :2])

# 挑最大的几个 gap_open 事件画出跳空前后 ATM IV 时序
top_events = (ev_df[ev_df['event_type'] == 'gap_open']
              .assign(abs_jump=ev_df['jump_pct'].abs())
              .sort_values('abs_jump', ascending=False)
              .drop_duplicates('event_time')
              .head(5))

for _, ev_row in top_events.iterrows():
    t0_ev = pd.Timestamp(ev_row['event_time'])
    color  = C_UP if ev_row['jump_pct'] > 0 else C_DN

    t_range = pd.date_range(
        t0_ev - pd.Timedelta(minutes=30),
        t0_ev + pd.Timedelta(minutes=max(OBS_WINDOWS)),
        freq='1min'
    )
    iv_series = []
    for t_check in t_range:
        snap = _snap_surface(t_check, slot=1)
        iv_series.append(_atm_iv(snap))

    iv_arr = np.array(iv_series, dtype=float)
    if np.nansum(~np.isnan(iv_arr)) < 5:
        continue
    iv0 = iv_arr[30] if not np.isnan(iv_arr[30]) else np.nanmean(iv_arr[:30])
    if iv0 == 0 or np.isnan(iv0):
        continue
    x_mins = np.arange(len(iv_arr)) - 30
    ax10.plot(x_mins, iv_arr * 100, color=color, alpha=0.7, lw=1.5,
              label=f'{t0_ev.date()} {ev_row["jump_pct"]:+.1f}%')

ax10.axvline(0, color=C_NEU, lw=1.5, ls='--', label='跳空时刻')
ax10.set_xlabel('相对跳空时刻的分钟数')
ax10.set_ylabel('ATM IV (%)')
ax10.set_title('典型跳空事件：ATM IV 时序（M0，gap open）', fontsize=10)
ax10.legend(fontsize=7, ncol=3)

# ──────────────────────────────────────────────────────────────
# Panel 11：套利机会窗口示意（R vs Δterm_spread scatter，颜色=持仓方向建议）
# ──────────────────────────────────────────────────────────────
ax11 = fig.add_subplot(gs[3, 2])
_opp = main_df.dropna(subset=['stickiness_R', 'd_term_spread'])
sc_c = []
for _, row in _opp.iterrows():
    R    = row['stickiness_R']
    dts  = row['d_term_spread']
    jd   = row['jump_direction']
    # 建议：R>1 且 dts<0 → M0 IV 超调，下跌后 sell_near 待反弹 → 红点
    # R<0.3 且 dts>0 → M1 IV 升幅更大，做多期限利差 → 绿点
    # 否则 → 中性
    if R > 1.0 and dts < 0 and jd == 'down':
        sc_c.append('#e74c3c')   # M0 超调，等待均值回归
    elif R < 0.3 and dts > 0:
        sc_c.append('#2ecc71')   # sticky delta，期限结构正常扩张
    else:
        sc_c.append('#95a5a6')

ax11.scatter(_opp['stickiness_R'], _opp['d_term_spread'] * 100,
             c=sc_c, alpha=0.8, s=35)
ax11.axhline(0, color=C_NEU, lw=0.8, ls='--')
ax11.axvline(0, color=C_GRN, lw=1, ls=':', alpha=0.7, label='R=0')
ax11.axvline(1, color=C_UP,  lw=1, ls=':', alpha=0.7, label='R=1')
ax11.set_xlabel('粘性比率 R')
ax11.set_ylabel('Δ期限利差 M1-M0 (ppts)')
ax11.set_title('套利机会象限（红=M0超调，绿=正常扩张）', fontsize=10)
ax11.legend(fontsize=7)

# ──────────────────────────────────────────────────────────────
# 总标题
# ──────────────────────────────────────────────────────────────
n_total = len(jump_events)
r_med_str = f'{med_R:.3f}' if pd.notna(med_R) else 'N/A'
fig.suptitle(
    f'跳空诊断 — Sticky Delta vs Sticky Strike  |  run={RUN_TS}\n'
    f'事件总数={n_total}（Gap={gap_n} Intraday={intra_n}）  '
    f'粘性比率 R 中位数={r_med_str}  '
    f'（0=sticky delta  1=sticky strike）',
    fontsize=12, y=1.01
)

fig.savefig(_out('report.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'  → {_out("report.png").name}')

print(f'\n[完成] 所有输出在 {OUT_DIR}')
