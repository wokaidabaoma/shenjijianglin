#!/usr/bin/env python3
"""
S3 Scanner Backtest — 分钟级 IV Ratio 均值回归（多σ扫描版）
=============================================================
相对 S2.1 的核心改动：

  ① 信号变量：IV Ratio = iv_m1 / iv_m0（原为 iv_diff = iv_m0 - iv_m1）
       ratio > mean + σ  → m1 相对贵 → buy_near（买近卖远）
       ratio < mean - σ  → m0 相对贵 → sell_near（卖近买远）

  ② 滚动窗口：2400 分钟（约 10 交易日，原 4800）

  ③ 执行价格（模拟价差 + 1 tick）：
       买入：bid1 + TICK_SIZE     （优于 ask1，模拟被动限价单 + 1 tick）
       卖出：ask1 - TICK_SIZE     （优于 bid1，模拟被动限价单 - 1 tick）
       无 bid1/ask1 时退回 mid_price ± TICK_SIZE

  ④ 多σ扫描：ENTRY_SIGMA_LIST = [2.0, 2.5, 3.0]，单次数据加载，
              三组仓位并行回测，各自输出独立 CSV + 汇总对比图

  其余逻辑不变：
    EXIT_ZSCORE=0.3（基于开仓时 roll_mean/roll_std）
    MIN_VOLUME_M0=1000, NO_OPEN_DAYS=7, FORCE_CLOSE_DAYS=5
    FORCE_CLOSE_HOUR=14, FORCE_CLOSE_MIN=1
    MAX_POSITIONS=10, COMMISSION_PER_LEG=15

严格无未来函数：t 时刻信号仅用 t-1 及之前数据（shift(1) + rolling）
中文图表：安装 STHeiti / PingFang HK 字体，无则自动降级 sans-serif
"""

from __future__ import annotations

import glob
import sys
import warnings
from bisect import bisect_right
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

# ══════════════════════════════════════════════════
#  参数配置
# ══════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 信号 ────────────────────────────────────────
ROLLING_WIN         = 2400          # 滚动窗口（分钟），约 10 交易日
MIN_PERIODS         = 100           # 最小有效样本数
ENTRY_SIGMA_LIST    = [2.0, 2.5, 3.0]  # 多σ扫描
EXIT_ZSCORE         = 0.3           # 平仓阈值（基于开仓时统计量）

# ── ATM 筛选 ─────────────────────────────────────
KS_LO, KS_HI       = 0.95, 1.05

# ── 执行价格 ─────────────────────────────────────
TICK_SIZE           = 0.2           # 最小变动价位（模拟价差）
CONTRACT_MULT       = 100
# ── 流动性 & 交割约束 ────────────────────────────
MIN_VOLUME_M0       = 1000
NO_OPEN_DAYS        = 7
FORCE_CLOSE_DAYS    = 5
FORCE_CLOSE_HOUR    = 14
FORCE_CLOSE_MIN     = 1

# ── 仓位 & 成本 ──────────────────────────────────
MAX_POSITIONS       = 10
COMMISSION_PER_LEG  = 15            # 元/手/侧（每笔 4 侧 = 60 元）

# ══════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════
print('[1/7] 加载 mo_greeks_minute 数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'moneyness', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
]

files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(f'No parquet files in {DATA_DIR}')

df = pd.concat(
    [pd.read_parquet(f, columns=NEED_COLS) for f in files],
    ignore_index=True,
)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
df['bid1_volume']   = pd.to_numeric(df['bid1_volume'],  errors='coerce').fillna(0.0)
df['bid1']          = pd.to_numeric(df['bid1'],          errors='coerce')
df['ask1']          = pd.to_numeric(df['ask1'],          errors='coerce')
df['mid_price']     = pd.to_numeric(df['mid_price'],     errors='coerce')
df['iv']            = pd.to_numeric(df['iv'],            errors='coerce')
df['moneyness']     = pd.to_numeric(df['moneyness'],     errors='coerce')
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

# ══════════════════════════════════════════════════
#  2. 预计算 IV Ratio 信号序列（无未来函数）
# ══════════════════════════════════════════════════
print(f'[2/7] 构建 IV Ratio 信号序列（shift(1) + {ROLLING_WIN}分钟滚动）...')

atm = df[
    df['moneyness'].between(KS_LO, KS_HI)
    & df['iv'].notna()
    & (df['iv'] > 0)
].copy()

# 每分钟每 CP：slot1 / slot2 中位 IV
iv_grp = (
    atm.groupby(['minute', 'call_put', 'exp_slot'])['iv']
    .median()
    .reset_index()
    .rename(columns={'iv': 'iv_med'})
)
iv_m0 = (iv_grp[iv_grp['exp_slot'] == 1][['minute', 'call_put', 'iv_med']]
         .rename(columns={'iv_med': 'iv_m0'}))
iv_m1 = (iv_grp[iv_grp['exp_slot'] == 2][['minute', 'call_put', 'iv_med']]
         .rename(columns={'iv_med': 'iv_m1'}))
sig_df = iv_m0.merge(iv_m1, on=['minute', 'call_put'], how='inner')

# IV Ratio = iv_m1 / iv_m0（过滤极端值）
sig_df['iv_ratio'] = sig_df['iv_m1'] / sig_df['iv_m0'].replace(0, np.nan)
sig_df = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df = sig_df.sort_values(['call_put', 'minute']).reset_index(drop=True)

# shift(1) 严格避免当期数据进入滚动统计
for cp in ['C', 'P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    sig_df.loc[mask, 'roll_mean'] = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).mean()
    sig_df.loc[mask, 'roll_std']  = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).std()

sig_df['z_score'] = (
    (sig_df['iv_ratio'] - sig_df['roll_mean'])
    / sig_df['roll_std'].replace(0, np.nan)
)
sig_df = sig_df.dropna(subset=['z_score']).copy()

# 查找字典 (minute, cp) -> signal_info
signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_ratio':  row.iv_ratio,
        'roll_mean': row.roll_mean,
        'roll_std':  row.roll_std,
        'z_score':   row.z_score,
    }
    for row in sig_df.itertuples()
}

n_c = sum(1 for k in signal_lk if k[1] == 'C')
n_p = sum(1 for k in signal_lk if k[1] == 'P')
print(f'  有效信号分钟：Call {n_c:,}  Put {n_p:,}')
z_all = pd.Series([v['z_score'] for v in signal_lk.values()])
print(f'  z-score：mean={z_all.mean():.3f}  std={z_all.std():.3f}')
for sig in ENTRY_SIGMA_LIST:
    print(f'    |z|>{sig}σ：{(z_all.abs() > sig).sum():,} 次')

# ══════════════════════════════════════════════════
#  3. 分钟级索引
# ══════════════════════════════════════════════════
print('[3/7] 建立分钟索引...')
gb          = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
print(f'  总分钟数：{len(all_minutes):,}')

# ══════════════════════════════════════════════════
#  4. 前日成交量查询表（per strike M+0）
# ══════════════════════════════════════════════════
print('[4/7] 构建前日成交量查询表...')

m0_df           = df[df['exp_slot'] == 1].copy()
m0_df['t_date'] = m0_df['minute'].dt.normalize()
daily_vol       = (
    m0_df.groupby(['t_date', 'call_put', 'strike_price', 'delivery_date'])
    ['bid1_volume'].sum()
)
prev_vol_lk: dict[tuple, float] = {}
for (cp, K, del_d), grp in m0_df.groupby(['call_put', 'strike_price', 'delivery_date']):
    dates_sorted = sorted(grp['t_date'].unique())
    for i in range(1, len(dates_sorted)):
        vol = float(daily_vol.get((dates_sorted[i - 1], cp, K, del_d), 0.0))
        prev_vol_lk[(dates_sorted[i], cp, int(K), del_d)] = vol
print(f'  成交量记录：{len(prev_vol_lk):,}')

# ══════════════════════════════════════════════════
#  5. 交易日计数 & 强平窗口起始时刻
# ══════════════════════════════════════════════════
print('[5/7] 预计算交易日 & 强平窗口...')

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

# ══════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════

def _exec_buy(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> float | None:
    """
    买入执行价（模拟价差 + 1 tick）：
      bid1 + TICK  →  mid + TICK  →  None
    以 bid1（卖一对手价）加一 tick 模拟被动限价单的真实成本。
    """
    row = ms[
        (ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == del_d)
    ]
    if len(row) == 0:
        return None
    r = row.iloc[0]
    v = r['bid1']
    if pd.notna(v) and v > 0:
        return float(v) + TICK_SIZE
    v = r['mid_price']
    return (float(v) + TICK_SIZE) if (pd.notna(v) and v > 0) else None


def _exec_sell(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> float | None:
    """
    卖出执行价（模拟价差 - 1 tick）：
      ask1 - TICK  →  mid - TICK  →  None
    以 ask1（买一对手价）减一 tick 模拟被动限价单的真实收入。
    """
    row = ms[
        (ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == del_d)
    ]
    if len(row) == 0:
        return None
    r = row.iloc[0]
    v = r['ask1']
    if pd.notna(v) and v > 0:
        return max(float(v) - TICK_SIZE, 0.01)
    v = r['mid_price']
    return max(float(v) - TICK_SIZE, 0.01) if (pd.notna(v) and v > 0) else None


def _make_record(pos: dict, close_time: pd.Timestamp, pk: tuple,
                 px_m0: float, px_m1: float, reason: str,
                 sigma: float) -> tuple[dict, float]:
    cp, K, del_m0, del_m1 = pk
    if pos['direction'] == 'sell_near':
        # 开仓：卖 m0（exec_sell），买 m1（exec_buy）
        # 平仓：买 m0（exec_buy），卖 m1（exec_sell）
        pnl_m0 = pos['open_px_m0'] - px_m0   # 空头 m0 P&L
        pnl_m1 = px_m1 - pos['open_px_m1']   # 多头 m1 P&L
    else:  # buy_near
        # 开仓：买 m0（exec_buy），卖 m1（exec_sell）
        # 平仓：卖 m0（exec_sell），买 m1（exec_buy）
        pnl_m0 = px_m0 - pos['open_px_m0']   # 多头 m0 P&L
        pnl_m1 = pos['open_px_m1'] - px_m1   # 空头 m1 P&L
    gross = (pnl_m0 + pnl_m1) * CONTRACT_MULT
    comm  = COMMISSION_PER_LEG * 4
    net   = gross - comm
    rec = {
        'open_time':       pos['open_time'],
        'close_time':      close_time,
        'close_date':      close_time.normalize(),
        'call_put':        cp,
        'K':               K,
        'del_m0':          del_m0.date(),
        'del_m1':          del_m1.date(),
        'direction':       pos['direction'],
        'open_px_m0':      round(pos['open_px_m0'], 4),
        'open_px_m1':      round(pos['open_px_m1'], 4),
        'close_px_m0':     round(px_m0, 4),
        'close_px_m1':     round(px_m1, 4),
        'pnl_m0':          round(pnl_m0, 4),
        'pnl_m1':          round(pnl_m1, 4),
        'pnl_gross':       round(gross, 2),
        'commission':      comm,
        'pnl_net':         round(net, 2),
        'close_reason':    reason,
        'z_at_open':       round(pos['z_open'], 4),
        'iv_ratio_open':   round(pos['iv_ratio_open'], 6),
        'roll_mean_open':  round(pos['roll_mean_open'], 6),
        'roll_std_open':   round(pos['roll_std_open'], 6),
        'hold_minutes':    int((close_time - pos['open_time']).total_seconds() / 60),
        'entry_sigma':     sigma,
    }
    return rec, net


# ══════════════════════════════════════════════════
#  6. 回测主循环（三个 σ 并行）
# ══════════════════════════════════════════════════
print(f'[6/7] 执行回测（σ = {ENTRY_SIGMA_LIST}，单次循环并行）...')

# 为每个 σ 分配独立状态
positions_all       = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}
no_open_dates_all   = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all   = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all       = {s: {} for s in ENTRY_SIGMA_LIST}

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        info = '  '.join(
            f'σ{s}:持仓={len(positions_all[s])}/已平={len(closed_trades_all[s])}'
            for s in ENTRY_SIGMA_LIST
        )
        print(f'  [{i:>7,}/{len(all_minutes):,}]  {info}')

    ms     = gb.get_group(t)
    t_date = t.normalize()

    for sigma in ENTRY_SIGMA_LIST:
        positions       = positions_all[sigma]
        force_pending   = force_pending_all[sigma]
        no_open_dates   = no_open_dates_all[sigma]
        closed_trades   = closed_trades_all[sigma]
        daily_pnl       = daily_pnl_all[sigma]
        min_pnl         = 0.0

        # ── A：标记进入强平窗口的仓位 ──────────────────
        for pk, pos in positions.items():
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk)
                no_open_dates.add(dd_norm)

        # ── B：强平执行 ─────────────────────────────────
        done_fc = []
        for pk in list(force_pending):
            if pk not in positions:
                force_pending.discard(pk)
                continue
            pos = positions[pk]
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px_m0 = _exec_buy(ms, cp, K, del_m0)
                px_m1 = _exec_sell(ms, cp, K, del_m1)
            else:
                px_m0 = _exec_sell(ms, cp, K, del_m0)
                px_m1 = _exec_buy(ms, cp, K, del_m1)
            if px_m0 is not None and px_m1 is not None:
                done_fc.append((pk, px_m0, px_m1))

        for pk, px_m0, px_m1 in done_fc:
            pos = positions.pop(pk)
            force_pending.discard(pk)
            rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'force_close', sigma)
            closed_trades.append(rec)
            min_pnl += net

        # ── C：信号平仓 ─────────────────────────────────
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending:
                continue
            cp  = pk[0]
            sig = signal_lk.get((t, cp))
            if sig is None:
                continue
            # 用开仓时的 roll_mean/roll_std 计算当前 z（基于 iv_ratio）
            z_exit = (sig['iv_ratio'] - pos['roll_mean_open']) / pos['roll_std_open']
            if abs(z_exit) <= EXIT_ZSCORE:
                sig_close.append(pk)

        for pk in sig_close:
            pos = positions.pop(pk)
            force_pending.discard(pk)
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px_m0 = _exec_buy(ms, cp, K, del_m0)  or pos['open_px_m0']
                px_m1 = _exec_sell(ms, cp, K, del_m1) or pos['open_px_m1']
            else:
                px_m0 = _exec_sell(ms, cp, K, del_m0) or pos['open_px_m0']
                px_m1 = _exec_buy(ms, cp, K, del_m1)  or pos['open_px_m1']
            rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'signal_revert', sigma)
            closed_trades.append(rec)
            min_pnl += net

        # ── D：新开仓 ────────────────────────────────────
        if len(positions) < MAX_POSITIONS:
            for cp in ['C', 'P']:
                if len(positions) >= MAX_POSITIONS:
                    break

                sig = signal_lk.get((t, cp))
                if sig is None:
                    continue
                z = sig['z_score']
                if abs(z) < sigma:
                    continue

                # iv_ratio 方向判断（与 iv_diff 相反）
                # ratio > mean+σ → m1 相对贵 → 卖 m1（买 m0）→ buy_near
                # ratio < mean-σ → m0 相对贵 → 卖 m0（买 m1）→ sell_near
                direction = 'buy_near' if z > 0 else 'sell_near'

                # 当前分钟 M+0 ATM 合约
                ms_m0_all = ms[
                    (ms['exp_slot'] == 1) & (ms['call_put'] == cp)
                    & ms['moneyness'].between(KS_LO, KS_HI)
                    & ms['iv'].notna() & (ms['iv'] > 0)
                ]
                if len(ms_m0_all) == 0:
                    continue

                del_m0      = sorted(ms_m0_all['delivery_date'].unique())[0]
                del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

                # 禁仓检查
                if del_m0_norm in no_open_dates:
                    continue
                if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS:
                    continue

                # 按 ATM 距离排序
                ms_m0_del = ms_m0_all[ms_m0_all['delivery_date'] == del_m0].copy()
                ms_m0_del['atm_dist'] = (ms_m0_del['moneyness'] - 1.0).abs()
                ms_m0_del = ms_m0_del.sort_values('atm_dist')

                for _, row_m0 in ms_m0_del.iterrows():
                    K    = int(row_m0['strike_price'])
                    pvol = prev_vol_lk.get((t_date, cp, K, del_m0), 0.0)
                    if pvol < MIN_VOLUME_M0:
                        continue

                    # 找同 K 的 M+1 合约
                    ms_m1 = ms[
                        (ms['exp_slot'] == 2) & (ms['call_put'] == cp)
                        & (ms['strike_price'] == K)
                    ]
                    if len(ms_m1) == 0:
                        continue
                    del_m1 = sorted(ms_m1['delivery_date'].unique())[0]

                    pk = (cp, K, del_m0, del_m1)
                    if pk in positions:
                        continue

                    if direction == 'sell_near':
                        px_m0 = _exec_sell(ms, cp, K, del_m0)
                        px_m1 = _exec_buy(ms, cp, K, del_m1)
                    else:  # buy_near
                        px_m0 = _exec_buy(ms, cp, K, del_m0)
                        px_m1 = _exec_sell(ms, cp, K, del_m1)

                    if px_m0 is None or px_m1 is None:
                        continue

                    positions[pk] = {
                        'direction':      direction,
                        'open_time':      t,
                        'del_m0':         del_m0,
                        'del_m1':         del_m1,
                        'open_px_m0':     px_m0,
                        'open_px_m1':     px_m1,
                        'z_open':         z,
                        'iv_ratio_open':  sig['iv_ratio'],
                        'roll_mean_open': sig['roll_mean'],
                        'roll_std_open':  sig['roll_std'],
                    }
                    break   # 每个 CP 每分钟只开一仓

        daily_pnl[t_date] = daily_pnl.get(t_date, 0.0) + min_pnl

# 期末未平仓 → 按最后一分钟价格清仓
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    positions     = positions_all[sigma]
    closed_trades = closed_trades_all[sigma]
    daily_pnl     = daily_pnl_all[sigma]
    if positions:
        print(f'  ⚠ σ={sigma}：期末仍有 {len(positions)} 笔未平仓，按最后分钟价格清仓')
        for pk, pos in list(positions.items()):
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                px_m0 = _exec_buy(ms_last, cp, K, del_m0)  or pos['open_px_m0']
                px_m1 = _exec_sell(ms_last, cp, K, del_m1) or pos['open_px_m1']
            else:
                px_m0 = _exec_sell(ms_last, cp, K, del_m0) or pos['open_px_m0']
                px_m1 = _exec_buy(ms_last, cp, K, del_m1)  or pos['open_px_m1']
            rec, net = _make_record(pos, t_last, pk, px_m0, px_m1, 'end_of_data', sigma)
            closed_trades.append(rec)
            daily_pnl[t_last.normalize()] = daily_pnl.get(t_last.normalize(), 0.0) + net

for sigma in ENTRY_SIGMA_LIST:
    print(f'  σ={sigma}：已平仓 {len(closed_trades_all[sigma])} 笔')

# ══════════════════════════════════════════════════
#  7. 统计 & 输出
# ══════════════════════════════════════════════════
print('[7/7] 统计与输出...')

# 颜色配置
SIGMA_COLORS = {2.0: '#2563eb', 2.5: '#16a34a', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows = []
all_trades_dfs = {}
all_pnl_ts     = {}

for sigma in ENTRY_SIGMA_LIST:
    trades_df = pd.DataFrame(closed_trades_all[sigma])
    if trades_df.empty:
        print(f'  ⚠ σ={sigma}：无已平仓交易')
        continue

    trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
    trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
    trades_df['close_date'] = pd.to_datetime(trades_df['close_date'])
    trades_df['month']      = trades_df['close_time'].dt.to_period('M')

    # 日 PnL 时序
    pnl_ts = (pd.Series(daily_pnl_all[sigma])
               .sort_index()
               .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0))
    cum_pnl  = pnl_ts.cumsum()
    roll_max = cum_pnl.cummax()
    drawdown = cum_pnl - roll_max
    max_dd   = drawdown.min()

    non_zero = pnl_ts[pnl_ts != 0]
    sharpe   = (non_zero.mean() / non_zero.std() * np.sqrt(252)
                if len(non_zero) > 1 and non_zero.std() > 0 else 0)

    total_pnl     = trades_df['pnl_net'].sum()
    win_mask      = trades_df['pnl_net'] > 0
    win_rate      = win_mask.mean()
    avg_win       = trades_df.loc[win_mask,  'pnl_net'].mean() if win_mask.any() else 0
    avg_loss      = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0
    profit_factor = (
        trades_df.loc[win_mask,  'pnl_net'].sum() /
        abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
        if (~win_mask).any() and trades_df.loc[~win_mask, 'pnl_net'].sum() != 0 else float('inf')
    )
    avg_hold = trades_df['hold_minutes'].mean()

    all_trades_dfs[sigma] = trades_df
    all_pnl_ts[sigma]     = (pnl_ts, cum_pnl, drawdown, roll_max)

    summary_rows.append({
        'sigma': sigma, 'n_trades': len(trades_df),
        'total_pnl': total_pnl, 'gross': trades_df['pnl_gross'].sum(),
        'commission': trades_df['commission'].sum(),
        'win_rate': win_rate, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'profit_factor': profit_factor, 'avg_hold_min': avg_hold,
        'sharpe': sharpe, 'max_dd': max_dd,
    })

    # ── 打印摘要 ────────────────────────────────
    print('\n' + '=' * 62)
    print(f' S3 回测摘要  |  ENTRY_SIGMA = {sigma}σ')
    print('=' * 62)
    print(f'  滚动窗口 {ROLLING_WIN}分钟  |  开仓±{sigma}σ  |  平仓|z|≤{EXIT_ZSCORE}')
    print(f'  执行价：买 bid1+{TICK_SIZE}  卖 ask1-{TICK_SIZE}  手续费{COMMISSION_PER_LEG}元/侧')
    print(f'  数据区间：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  总交易笔数：{len(trades_df)}'
          f'  (C {(trades_df["call_put"]=="C").sum()}  P {(trades_df["call_put"]=="P").sum()})')
    print(f'  总净利：{total_pnl:,.0f} 元'
          f'  (毛利 {trades_df["pnl_gross"].sum():,.0f}  手续费 {trades_df["commission"].sum():,.0f})')
    print(f'  胜率：{win_rate:.1%}  平均盈：{avg_win:,.0f}元  平均亏：{avg_loss:,.0f}元')
    print(f'  盈亏比：{profit_factor:.2f}  平均持仓：{avg_hold:.0f}分钟')
    print(f'  Sharpe（年化）：{sharpe:.3f}  最大回撤：{max_dd:,.0f}元')
    print('\n  P&L 按方向：')
    for d, g in trades_df.groupby('direction'):
        print(f'    {d:<12}：{g["pnl_net"].sum():>10,.0f} 元  ({len(g)}笔  '
              f'胜率={(g["pnl_net"]>0).mean():.0%})')
    print('\n  P&L 按平仓原因：')
    for r, g in trades_df.groupby('close_reason'):
        print(f'    {r:<20}：{g["pnl_net"].sum():>10,.0f} 元  ({len(g)}笔)')
    print('\n  分月度绩效：')
    mo_perf = trades_df.groupby('month').agg(
        n=('pnl_net','count'), pnl=('pnl_net','sum'),
        wr=('pnl_net', lambda x: (x>0).mean()),
    )
    for m, row in mo_perf.iterrows():
        print(f'  {m}: {int(row["n"]):3d}笔 | {row["pnl"]:>9,.0f}元 | {row["wr"]:.0%}')
    print('=' * 62)

    # ── 保存 CSV ────────────────────────────────
    col_order = [
        'open_time', 'close_time', 'call_put', 'K', 'direction',
        'del_m0', 'del_m1', 'hold_minutes', 'close_reason',
        'open_px_m0', 'open_px_m1', 'close_px_m0', 'close_px_m1',
        'pnl_m0', 'pnl_m1', 'pnl_gross', 'commission', 'pnl_net',
        'z_at_open', 'iv_ratio_open', 'roll_mean_open', 'roll_std_open',
        'entry_sigma',
    ]
    out_csv = BASE_DIR / f's3_trades_{sigma}sigma.csv'
    trades_df[col_order].sort_values('open_time').to_csv(
        out_csv, index=False, encoding='utf-8-sig'
    )
    print(f'  → CSV：{out_csv}')

# ── 合并 CSV ──────────────────────────────────────
all_df_combined = pd.concat(
    [all_trades_dfs[s] for s in ENTRY_SIGMA_LIST if s in all_trades_dfs],
    ignore_index=True
)
out_combined = BASE_DIR / 's3_trades_all.csv'
all_df_combined.sort_values(['entry_sigma','open_time']).to_csv(
    out_combined, index=False, encoding='utf-8-sig'
)
print(f'  → 合并 CSV：{out_combined}')

# ══════════════════════════════════════════════════
#  图1：三 σ 累计净值对比
# ══════════════════════════════════════════════════
fig1, axes = plt.subplots(3, 1, figsize=(16, 14),
                           gridspec_kw={'height_ratios': [3, 1.5, 1.5]})
fig1.suptitle(
    f'S3 策略回测  |  IV Ratio 均值回归  |  滚动 {ROLLING_WIN} 分钟\n'
    f'执行价：买 bid1+{TICK_SIZE}  卖 ask1-{TICK_SIZE}  |  '
    f'σ 扫描：{ENTRY_SIGMA_LIST}  |  出场 |z|≤{EXIT_ZSCORE}',
    fontsize=11, fontweight='bold', y=1.01,
)

ax_eq = axes[0]
ax_eq.set_facecolor('#f9fafb')
ax_eq.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    _, cum, dd, rm = all_pnl_ts[sigma]
    color = SIGMA_COLORS[sigma]
    n     = len(all_trades_dfs[sigma]) if sigma in all_trades_dfs else 0
    total = all_trades_dfs[sigma]['pnl_net'].sum() if sigma in all_trades_dfs else 0
    ax_eq.plot(cum.index, cum.values / 1e4, color=color, lw=1.8,
               label=f'{sigma}σ  n={n}  总净利={total:+,.0f}元')
ax_eq.set_ylabel('累计 P&L（万元）', fontsize=10)
ax_eq.set_title('(a) 三 σ 累计净值曲线', fontsize=10)
ax_eq.legend(fontsize=9, loc='upper left')
ax_eq.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_eq.tick_params(axis='x', rotation=30)
ax_eq.grid(True, alpha=0.2, ls='--')

ax_mo = axes[1]
ax_mo.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    pnl_ts, *_ = all_pnl_ts[sigma]
    mo = pnl_ts.resample('ME').sum() / 1e4
    ax_mo.plot(mo.index, mo.values, color=SIGMA_COLORS[sigma],
               lw=1.2, marker='o', markersize=3, alpha=0.85, label=f'{sigma}σ')
ax_mo.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax_mo.set_ylabel('月度 P&L（万元）', fontsize=9)
ax_mo.set_title('(b) 月度 P&L（三 σ 对比）', fontsize=10)
ax_mo.legend(fontsize=8)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30)
ax_mo.grid(True, alpha=0.2, ls='--')

ax_sig = axes[2]
ax_sig.set_facecolor('#f9fafb')
for cp, c, ls_ in [('C', '#2563eb', '-'), ('P', '#dc2626', '--')]:
    sub = sig_df[sig_df['call_put'] == cp].sort_values('minute')
    if sub.empty:
        continue
    ax_sig.plot(sub['minute'], sub['iv_ratio'],
                color=c, lw=0.6, ls=ls_, alpha=0.6,
                label=f'{"Call" if cp=="C" else "Put"} IV Ratio (m1/m0)')
    ax_sig.plot(sub['minute'], sub['roll_mean'],
                color=c, lw=1.2, ls=':', alpha=0.5)
ax_sig.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax_sig.set_ylabel('IV Ratio (m1/m0)', fontsize=9)
ax_sig.set_title(f'(c) 信号序列（点线=滚动均值，窗口={ROLLING_WIN}分钟）', fontsize=9)
ax_sig.legend(fontsize=8)
ax_sig.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_sig.tick_params(axis='x', rotation=30)
ax_sig.grid(True, alpha=0.2, ls='--')

plt.tight_layout()
out_fig1 = BASE_DIR / 's3_pnl_curve.png'
fig1.savefig(out_fig1, bbox_inches='tight', dpi=150)
plt.close(fig1)
print(f'\n  → 净值曲线图：{out_fig1}')

# ══════════════════════════════════════════════════
#  图2：多维度分析（每个 σ 一张）
# ══════════════════════════════════════════════════
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs:
        continue
    trades_df = all_trades_dfs[sigma].sort_values('close_time').reset_index(drop=True)
    trades_df['cum_pnl']  = trades_df['pnl_net'].cumsum()
    trades_df['trade_no'] = range(1, len(trades_df) + 1)
    pnl_ts, cum_pnl, drawdown, roll_max = all_pnl_ts[sigma]
    max_dd = drawdown.min()

    fig2 = plt.figure(figsize=(22, 16))
    fig2.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig2,
                           hspace=0.45, wspace=0.38,
                           left=0.06, right=0.97, top=0.92, bottom=0.05)
    clr = SIGMA_COLORS[sigma]

    # ① 累积净值（按笔序）
    ax1 = fig2.add_subplot(gs[0, :])
    ax1.set_facecolor('#fdfdfd')
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl'] >= 0, alpha=0.2, color=C_GREEN)
    ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                     where=trades_df['cum_pnl'] < 0, alpha=0.2, color=C_RED)
    ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
    for _, row in trades_df.iterrows():
        mc = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk = 'o' if row['close_reason'] == 'signal_revert' else '^'
        ax1.scatter(row['trade_no'], row['cum_pnl'],
                    color=mc, marker=mk, s=30, zorder=6, alpha=0.7)
    ax1.set_title(
        f'S3 σ={sigma} | 累积净值（按笔序）  '
        f'总净利={trades_df["pnl_net"].sum():+,.0f}元  '
        f'胜率={(trades_df["pnl_net"]>0).mean():.1%}  '
        f'Sharpe={summary_rows[[r["sigma"] for r in summary_rows].index(sigma)]["sharpe"]:.3f}',
        fontsize=11, fontweight='bold')
    ax1.set_xlabel('交易笔序号', fontsize=10)
    ax1.set_ylabel('累积盈亏（元）', fontsize=10)
    ax1.legend(handles=[
        mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈利'),
        mpatches.Patch(color=C_RED,   alpha=0.7, label='亏损'),
        plt.scatter([], [], marker='o', color=C_GRAY, s=30, label='信号平仓'),
        plt.scatter([], [], marker='^', color=C_GRAY, s=30, label='强平'),
    ], fontsize=9, loc='upper left')
    ax1.grid(True, alpha=0.25, ls='--')

    # ② 月度 PnL
    ax2b = fig2.add_subplot(gs[1, 0])
    ax2b.set_facecolor('#fdfdfd')
    mo = trades_df.groupby('month')['pnl_net'].sum().reset_index()
    mo['ms'] = mo['month'].astype(str)
    ax2b.bar(range(len(mo)), mo['pnl_net'],
             color=[C_GREEN if v >= 0 else C_RED for v in mo['pnl_net']],
             alpha=0.8, width=0.7)
    ax2b.axhline(0, color='black', lw=0.8)
    ax2b.set_xticks(range(len(mo)))
    ax2b.set_xticklabels(mo['ms'], rotation=70, fontsize=7)
    ax2b.set_title('月度盈亏', fontsize=11, fontweight='bold')
    ax2b.set_ylabel('盈亏（元）', fontsize=9)
    ax2b.grid(axis='y', alpha=0.25, ls='--')

    # ③ 平仓原因 × CP
    ax3b = fig2.add_subplot(gs[1, 1])
    ax3b.set_facecolor('#fdfdfd')
    pivot = trades_df.groupby(['close_reason', 'call_put'])['pnl_net'].sum().unstack(fill_value=0)
    pivot.index = [{'force_close': '强平', 'signal_revert': '信号回归',
                    'end_of_data': '期末清仓'}.get(i, i) for i in pivot.index]
    for col in ['C', 'P']:
        if col not in pivot.columns:
            pivot[col] = 0
    x = np.arange(len(pivot)); w = 0.35
    ax3b.bar(x - w/2, pivot['C'], w, label='Call',
             color=[C_GREEN if v >= 0 else C_RED for v in pivot['C']], alpha=0.85)
    ax3b.bar(x + w/2, pivot['P'], w, label='Put',
             color=['#2980b9' if v >= 0 else '#e67e22' for v in pivot['P']], alpha=0.85)
    ax3b.axhline(0, color='black', lw=0.8)
    ax3b.set_xticks(x); ax3b.set_xticklabels(pivot.index, fontsize=9)
    ax3b.set_title('平仓原因 × 期权类型', fontsize=11, fontweight='bold')
    ax3b.legend(fontsize=9); ax3b.grid(axis='y', alpha=0.25, ls='--')

    # ④ z-score vs 单笔 PnL
    ax4b = fig2.add_subplot(gs[1, 2])
    ax4b.set_facecolor('#fdfdfd')
    for cp, mk in [('C', 'o'), ('P', 's')]:
        sub = trades_df[trades_df['call_put'] == cp]
        ax4b.scatter(sub['z_at_open'], sub['pnl_net'],
                     c=[C_GREEN if v > 0 else C_RED for v in sub['pnl_net']],
                     marker=mk, s=40, alpha=0.65, edgecolors='white', lw=0.3,
                     label=f'{"Call" if cp=="C" else "Put"}')
    if len(trades_df) > 2:
        z_ = np.polyfit(trades_df['z_at_open'], trades_df['pnl_net'], 1)
        xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
        ax4b.plot(xs, np.poly1d(z_)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7)
    ax4b.axhline(0, color='black', lw=0.8)
    ax4b.axvline( sigma, color='#e67e22', lw=1, ls=':', alpha=0.9, label=f'+{sigma}σ')
    ax4b.axvline(-sigma, color='#e67e22', lw=1, ls=':', alpha=0.9, label=f'-{sigma}σ')
    ax4b.set_title('开仓 z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
    ax4b.set_xlabel('z-score@open'); ax4b.set_ylabel('净利（元）', fontsize=9)
    ax4b.legend(fontsize=8); ax4b.grid(True, alpha=0.25, ls='--')

    # ⑤ 持仓分钟数分布
    ax5b = fig2.add_subplot(gs[2, 0])
    ax5b.set_facecolor('#fdfdfd')
    for reason, c, lb in [('force_close', C_RED, '强平'),
                           ('signal_revert', C_GREEN, '信号回归')]:
        sub = trades_df[trades_df['close_reason'] == reason]['hold_minutes']
        if len(sub):
            ax5b.hist(sub, bins=30, alpha=0.7, color=c,
                      label=f'{lb} (n={len(sub)})', edgecolor='white', lw=0.4)
    ax5b.set_title('持仓分钟数分布', fontsize=11, fontweight='bold')
    ax5b.set_xlabel('持仓分钟数'); ax5b.set_ylabel('笔数', fontsize=9)
    ax5b.legend(fontsize=9); ax5b.grid(axis='y', alpha=0.25, ls='--')

    # ⑥ 单腿贡献
    ax6b = fig2.add_subplot(gs[2, 1])
    ax6b.set_facecolor('#fdfdfd')
    pm0w = trades_df[trades_df['pnl_m0'] >= 0]['pnl_m0'].sum()
    pm0l = trades_df[trades_df['pnl_m0'] < 0]['pnl_m0'].sum()
    pm1w = trades_df[trades_df['pnl_m1'] >= 0]['pnl_m1'].sum()
    pm1l = trades_df[trades_df['pnl_m1'] < 0]['pnl_m1'].sum()
    bars6 = ax6b.bar(['M+0盈', 'M+0亏', 'M+1盈', 'M+1亏'],
                     [pm0w, pm0l, pm1w, pm1l],
                     color=[C_GREEN, C_RED, '#2980b9', '#e67e22'],
                     alpha=0.85, edgecolor='white', lw=0.8)
    ax6b.axhline(0, color='black', lw=0.8)
    for bar, val in zip(bars6, [pm0w, pm0l, pm1w, pm1l]):
        ax6b.text(bar.get_x() + bar.get_width()/2,
                  val + (100 if val >= 0 else -300),
                  f'{val:+,.1f}', ha='center', fontsize=8, fontweight='bold')
    ax6b.set_title('单腿 P&L 贡献', fontsize=11, fontweight='bold')
    ax6b.set_ylabel('总盈亏（点）', fontsize=9)
    ax6b.grid(axis='y', alpha=0.25, ls='--')

    # ⑦ 方向 × CP
    ax7b = fig2.add_subplot(gs[2, 2])
    ax7b.set_facecolor('#fdfdfd')
    grp = (trades_df.groupby(['direction', 'call_put'])['pnl_net']
           .agg(['sum', 'count']).reset_index())
    grp['label'] = (
        grp['direction'].map({'sell_near': '卖近/买远', 'buy_near': '买近/卖远'})
        + '\n' + grp['call_put'].map({'C': 'Call', 'P': 'Put'})
    )
    bars7 = ax7b.barh(grp['label'], grp['sum'],
                      color=[C_GREEN if v >= 0 else C_RED for v in grp['sum']],
                      alpha=0.85, edgecolor='white')
    ax7b.axvline(0, color='black', lw=0.8)
    for bar, row in zip(bars7, grp.itertuples()):
        ax7b.text(
            row.sum + (50 if row.sum >= 0 else -50),
            bar.get_y() + bar.get_height()/2,
            f'{row.sum:+,.0f}元 ({row.count}笔)',
            va='center', ha='left' if row.sum >= 0 else 'right', fontsize=8,
        )
    ax7b.set_title('方向 × 期权类型', fontsize=11, fontweight='bold')
    ax7b.set_xlabel('总盈亏（元）', fontsize=9)
    ax7b.grid(axis='x', alpha=0.25, ls='--')

    fig2.suptitle(
        f'S3 多维度分析  |  σ={sigma}  |  IV Ratio 均值回归  |  '
        f'滚动{ROLLING_WIN}分钟  |  {all_trade_dates[0].year}–{all_trade_dates[-1].year}',
        fontsize=13, fontweight='bold', color=C_DARK, y=0.975,
    )
    out_fig2 = BASE_DIR / f's3_analysis_{sigma}sigma.png'
    fig2.savefig(out_fig2, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig2)
    print(f'  → 多维分析图 σ={sigma}：{out_fig2}')

# ══════════════════════════════════════════════════
#  打印对比摘要表
# ══════════════════════════════════════════════════
print('\n' + '=' * 75)
print(' S3 多σ回测对比摘要')
print('=' * 75)
hdr = f"{'σ':>5} {'笔数':>7} {'净利(元)':>12} {'胜率':>7} {'Sharpe':>8} {'最大回撤':>12} {'盈亏比':>7}"
print(hdr)
print('-' * 75)
for r in summary_rows:
    print(f"  {r['sigma']:>4.1f}σ  {r['n_trades']:>6}  "
          f"{r['total_pnl']:>11,.0f}  {r['win_rate']:>6.1%}  "
          f"{r['sharpe']:>7.3f}  {r['max_dd']:>11,.0f}  {r['profit_factor']:>6.2f}")
print('=' * 75)

print('\n[完成]')
print(f'  CSV：{BASE_DIR}/s3_trades_*.csv  |  s3_trades_all.csv')
print(f'  图表：{BASE_DIR}/s3_pnl_curve.png  |  s3_analysis_*sigma.png')