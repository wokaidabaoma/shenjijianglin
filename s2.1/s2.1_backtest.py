#!/usr/bin/env python3
"""
S2.1 Scanner Backtest — 分钟级 IV 差值均值回归
=================================================
与 S2 核心差异：
  ① 数据：mo_greeks_minute（分钟级 parquet），非日线 CSV
  ② 信号：IV 差值（M+0 ATM - M+1 ATM 中位数），非 M+1/M+0 比值
  ③ 滚动窗口：4800 分钟（约 19 个交易日）
  ④ 强平：交割前第 5 个交易日 ≥ 14:01 开始搜价，有价即平（sticky 队列）
           之后该到期日不再开新仓，直到换月
  ⑤ 成本：bid1/ask1 直接执行（无额外 tick 滑点），15 元/手/侧
  ⑥ 仓位：最多 10 仓（call+put 合计），每仓 1 手
  ⑦ 成交量：M+0 前日该行权价 bid1_volume 合计 > 1000
  ⑧ 禁仓期：交割前 7 个交易日内不开新仓
  ⑨ 方向：
       iv_diff > mean+σ → sell_near（卖 M+0、买 M+1）
       iv_diff < mean-σ → buy_near（买 M+0、卖 M+1）
  ⑩ 平仓阈值：|z_exit| ≤ 0.3（以开仓时的 roll_mean/roll_std 为基准）

严格无未来函数：t 时刻信号仅用 t-1 及之前数据（shift(1) + rolling）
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

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR.parent / 'mo_greeks_minute'
OUT_TRADES = BASE_DIR / 's2.1_trades.csv'
OUT_FIG    = BASE_DIR / 's2.1_pnl_curve.png'
OUT_MULTI  = BASE_DIR / 's2.1_pnl_multi.png'

# ── 信号 ────────────────────────────────────────
ROLLING_WIN        = 4800   # 滚动窗口（分钟）
MIN_PERIODS        = 100    # 最小有效样本数
ENTRY_SIGMA        = 1.0    # 开仓 z-score 阈值
EXIT_ZSCORE        = 0.2    # 平仓阈值（基于开仓时统计量）

# ── ATM 筛选 ─────────────────────────────────────
KS_LO, KS_HI      = 0.95, 1.05

# ── 流动性 & 交割约束 ────────────────────────────
MIN_VOLUME_M0      = 1000   # M+0 前日成交量门槛（手）
NO_OPEN_DAYS       = 7      # 交割前 N 交易日内禁止开仓
FORCE_CLOSE_DAYS   = 5      # 交割前 N 交易日触发强平
FORCE_CLOSE_HOUR   = 14     # 强平起始（时）
FORCE_CLOSE_MIN    = 1      # 强平起始（分）

# ── 仓位 & 成本 ──────────────────────────────────
MAX_POSITIONS      = 10     # 最多同时持仓数（call+put 合计）
COMMISSION_PER_LEG = 15     # 元/手/侧（每笔 4 侧 = 60 元）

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
df['bid1_volume']   = pd.to_numeric(df['bid1_volume'], errors='coerce').fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()
df = df.sort_values('minute').reset_index(drop=True)
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

# ══════════════════════════════════════════════════
#  2. 预计算 IV diff 信号序列（无未来函数）
# ══════════════════════════════════════════════════
print('[2/7] 构建 IV diff 信号序列（shift(1) + 4800分钟滚动）...')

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
sig_df['iv_diff'] = sig_df['iv_m0'] - sig_df['iv_m1']
sig_df = sig_df.sort_values(['call_put', 'minute']).reset_index(drop=True)

# shift(1) 严格避免当期数据进入滚动统计
for cp in ['C', 'P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_diff'].shift(1)
    sig_df.loc[mask, 'roll_mean'] = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).mean()
    sig_df.loc[mask, 'roll_std']  = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).std()

sig_df['z_score'] = (
    (sig_df['iv_diff'] - sig_df['roll_mean'])
    / sig_df['roll_std'].replace(0, np.nan)
)
sig_df = sig_df.dropna(subset=['z_score']).copy()

# 构建查找字典 (minute, cp) -> signal_info
signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_diff':   row.iv_diff,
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
print(f'  z-score：mean={z_all.mean():.3f}  std={z_all.std():.3f}  '
      f'|z|>{ENTRY_SIGMA} 次数：{(z_all.abs() > ENTRY_SIGMA).sum():,}')

# ══════════════════════════════════════════════════
#  3. 分钟级 GroupBy（执行价格查询）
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

# _days_cache[(trade_date_norm, delivery_date_norm)] = 剩余交易日数
_days_cache: dict[tuple, int] = {}
for dd in all_delivery_dates:
    dd_norm = pd.Timestamp(dd.year, dd.month, dd.day)
    dd_idx  = bisect_right(all_trade_dates, dd_norm)
    for td in all_trade_dates:
        _days_cache[(td, dd_norm)] = dd_idx - bisect_right(all_trade_dates, td)

# 每个 delivery_date 对应的强平窗口起始时刻（14:01 on the 5th-last trading day）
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
    """买入执行价：ask1 → mid_price → None"""
    row = ms[
        (ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == del_d)
    ]
    if len(row) == 0:
        return None
    r = row.iloc[0]
    v = r['ask1']
    if pd.notna(v) and v > 0:
        return float(v)
    v = r['mid_price']
    return float(v) if pd.notna(v) and v > 0 else None


def _exec_sell(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> float | None:
    """卖出执行价：bid1 → mid_price → None"""
    row = ms[
        (ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == del_d)
    ]
    if len(row) == 0:
        return None
    r = row.iloc[0]
    v = r['bid1']
    if pd.notna(v) and v > 0:
        return float(v)
    v = r['mid_price']
    return float(v) if pd.notna(v) and v > 0 else None


def _make_record(pos, close_time, pk, px_m0, px_m1, reason) -> dict:
    cp, K, del_m0, del_m1 = pk
    if pos['direction'] == 'sell_near':
        pnl_m0 = pos['open_px_m0'] - px_m0
        pnl_m1 = px_m1 - pos['open_px_m1']
    else:
        pnl_m0 = px_m0 - pos['open_px_m0']
        pnl_m1 = pos['open_px_m1'] - px_m1
    gross = pnl_m0 + pnl_m1
    comm  = COMMISSION_PER_LEG * 4
    net   = gross - comm
    return {
        'open_time':      pos['open_time'],
        'close_time':     close_time,
        'close_date':     close_time.normalize(),
        'call_put':       cp,
        'K':              K,
        'del_m0':         del_m0.date(),
        'del_m1':         del_m1.date(),
        'direction':      pos['direction'],
        'open_px_m0':     round(pos['open_px_m0'], 4),
        'open_px_m1':     round(pos['open_px_m1'], 4),
        'close_px_m0':    round(px_m0, 4),
        'close_px_m1':    round(px_m1, 4),
        'pnl_m0':         round(pnl_m0, 4),
        'pnl_m1':         round(pnl_m1, 4),
        'pnl_gross':      round(gross, 2),
        'commission':     comm,
        'pnl_net':        round(net, 2),
        'close_reason':   reason,
        'z_at_open':      round(pos['z_open'], 4),
        'iv_diff_open':   round(pos['iv_diff_open'], 6),
        'roll_mean_open': round(pos['roll_mean_open'], 6),
        'roll_std_open':  round(pos['roll_std_open'], 6),
        'hold_minutes':   int((close_time - pos['open_time']).total_seconds() / 60),
    }, net


# ══════════════════════════════════════════════════
#  6. 回测主循环
# ══════════════════════════════════════════════════
print('[6/7] 执行回测...')

positions:         dict[tuple, dict]         = {}  # (cp, K, del_m0, del_m1) -> pos
force_pending:     set[tuple]                = set()
no_open_del_dates: set[pd.Timestamp]         = set()
closed_trades:     list[dict]                = []
daily_pnl:         dict[pd.Timestamp, float] = {}

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        print(f'  [{i:>7,}/{len(all_minutes):,}]  '
              f'持仓={len(positions)}  已平={len(closed_trades)}')

    ms     = gb.get_group(t)
    t_date = t.normalize()
    min_pnl = 0.0

    # ── A：标记进入强平窗口的仓位 ────────────────────────────────────────
    for pk, pos in positions.items():
        dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
        fc_start = fc_window_start.get(dd_norm)
        if fc_start is not None and t >= fc_start:
            force_pending.add(pk)
            no_open_del_dates.add(dd_norm)

    # ── B：强平执行（有报价即平，否则等下一分钟）────────────────────────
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
        rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'force_close')
        closed_trades.append(rec)
        min_pnl += net

    # ── C：信号平仓 ───────────────────────────────────────────────────────
    sig_close = []
    for pk, pos in positions.items():
        if pk in force_pending:
            continue
        cp  = pk[0]
        sig = signal_lk.get((t, cp))
        if sig is None:
            continue
        # 当前 iv_diff 对开仓时统计量的偏离
        z_exit = (sig['iv_diff'] - pos['roll_mean_open']) / pos['roll_std_open']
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
        rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'signal_revert')
        closed_trades.append(rec)
        min_pnl += net

    # ── D：新开仓 ────────────────────────────────────────────────────────
    if len(positions) < MAX_POSITIONS:
        for cp in ['C', 'P']:
            if len(positions) >= MAX_POSITIONS:
                break

            sig = signal_lk.get((t, cp))
            if sig is None:
                continue
            z = sig['z_score']
            if abs(z) < ENTRY_SIGMA:
                continue

            direction = 'sell_near' if z > 0 else 'buy_near'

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
            if del_m0_norm in no_open_del_dates:
                continue
            if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS:
                continue

            # 按 ATM 距离排序，找可执行合约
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
                else:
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
                    'iv_diff_open':   sig['iv_diff'],
                    'roll_mean_open': sig['roll_mean'],
                    'roll_std_open':  sig['roll_std'],
                }
                break   # 每个 CP 每分钟只开一仓

    daily_pnl[t_date] = daily_pnl.get(t_date, 0.0) + min_pnl

# 期末未平仓 → 按最后一分钟价格清仓
if positions:
    print(f'  ⚠ 期末仍有 {len(positions)} 笔未平仓，按最后分钟价格清仓')
    t_last  = all_minutes[-1]
    ms_last = gb.get_group(t_last)
    for pk, pos in list(positions.items()):
        cp, K, del_m0, del_m1 = pk
        if pos['direction'] == 'sell_near':
            px_m0 = _exec_buy(ms_last, cp, K, del_m0)  or pos['open_px_m0']
            px_m1 = _exec_sell(ms_last, cp, K, del_m1) or pos['open_px_m1']
        else:
            px_m0 = _exec_sell(ms_last, cp, K, del_m0) or pos['open_px_m0']
            px_m1 = _exec_buy(ms_last, cp, K, del_m1)  or pos['open_px_m1']
        rec, net = _make_record(pos, t_last, pk, px_m0, px_m1, 'end_of_data')
        closed_trades.append(rec)
        daily_pnl[t_last.normalize()] = daily_pnl.get(t_last.normalize(), 0.0) + net

print(f'  已平仓：{len(closed_trades)} 笔  |  期末持仓：{len(positions)}')

# ══════════════════════════════════════════════════
#  7. 统计 & 输出
# ══════════════════════════════════════════════════
print('[7/7] 统计与输出...')

trades_df = pd.DataFrame(closed_trades)
if trades_df.empty:
    print('  ⚠ 无已平仓交易，请检查参数或数据')
    sys.exit()

trades_df['open_time']  = pd.to_datetime(trades_df['open_time'])
trades_df['close_time'] = pd.to_datetime(trades_df['close_time'])
trades_df['close_date'] = pd.to_datetime(trades_df['close_date'])

total_pnl     = trades_df['pnl_net'].sum()
win_mask      = trades_df['pnl_net'] > 0
win_rate      = win_mask.mean()
avg_win       = trades_df.loc[win_mask,  'pnl_net'].mean()
avg_loss      = trades_df.loc[~win_mask, 'pnl_net'].mean()
profit_factor = (
    trades_df.loc[win_mask,  'pnl_net'].sum()
    / abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
    if (~win_mask).any() else float('inf')
)
avg_hold_min  = trades_df['hold_minutes'].mean()
pnl_by_cp     = trades_df.groupby('call_put')['pnl_net'].sum()
pnl_by_dir    = trades_df.groupby('direction')['pnl_net'].sum()
pnl_by_rsn    = trades_df.groupby('close_reason')['pnl_net'].sum()
n_by_rsn      = trades_df.groupby('close_reason')['pnl_net'].count()

# 日级 PnL & 净值曲线
pnl_ts  = (pd.Series(daily_pnl)
           .sort_index()
           .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0))
cum_pnl = pnl_ts.cumsum()

non_zero  = pnl_ts[pnl_ts != 0]
sharpe    = (non_zero.mean() / non_zero.std() * np.sqrt(252)
             if len(non_zero) > 1 and non_zero.std() > 0 else 0)
roll_max  = cum_pnl.cummax()
drawdown  = cum_pnl - roll_max
max_dd    = drawdown.min()

# ── 打印摘要 ──────────────────────────────────────
print('\n' + '=' * 62)
print(' S2.1 Scanner 回测结果摘要')
print('=' * 62)
print(f'  策略参数：滚动窗口 {ROLLING_WIN}分钟，开仓 ±{ENTRY_SIGMA}σ，'
      f'平仓 |z|≤{EXIT_ZSCORE}，强平 = 交割前第{FORCE_CLOSE_DAYS}日 {FORCE_CLOSE_HOUR}:{FORCE_CLOSE_MIN:02d}')
print(f'  数据区间：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
print(f'  总交易笔数：{len(trades_df)}  '
      f'(Call {(trades_df["call_put"]=="C").sum()}  Put {(trades_df["call_put"]=="P").sum()})')
print(f'  总 P&L（净）：{total_pnl:,.0f} 元  '
      f'（毛利 {trades_df["pnl_gross"].sum():,.0f}  手续费 {trades_df["commission"].sum():,.0f}）')
print(f'  胜率：{win_rate:.1%}  |  平均盈利：{avg_win:,.0f} 元  |  平均亏损：{avg_loss:,.0f} 元')
print(f'  盈亏比（Profit Factor）：{profit_factor:.2f}')
print(f'  平均持仓：{avg_hold_min:.0f} 分钟')
print(f'  Sharpe（年化）：{sharpe:.3f}')
print(f'  最大回撤：{max_dd:,.0f} 元')

print('\n  P&L 按方向：')
for d, v in pnl_by_dir.items():
    n = (trades_df['direction'] == d).sum()
    print(f'    {d:<12}：{v:>10,.0f} 元  ({n} 笔)')

print('\n  P&L 按平仓原因：')
for r, v in pnl_by_rsn.items():
    n = n_by_rsn[r]
    print(f'    {r:<20}：{v:>10,.0f} 元  ({n} 笔)')

print('\n  P&L 按 Call/Put：')
for cp, v in pnl_by_cp.items():
    n = (trades_df['call_put'] == cp).sum()
    print(f'    {"Call" if cp=="C" else "Put ":<5}：{v:>10,.0f} 元  ({n} 笔)')

# ── 分月度绩效 ────────────────────────────────────
print('\n  分月度绩效：')
trades_df['month'] = trades_df['close_time'].dt.to_period('M')
mo_perf = trades_df.groupby('month').agg(
    n_trades=('pnl_net', 'count'),
    total_pnl=('pnl_net', 'sum'),
    win_rate=('pnl_net', lambda x: (x > 0).mean()),
).reset_index()
for _, row in mo_perf.iterrows():
    fc = ((trades_df['month'] == row['month']) & (trades_df['close_reason'] == 'force_close')).sum()
    sr = ((trades_df['month'] == row['month']) & (trades_df['close_reason'] == 'signal_revert')).sum()
    print(f'  {row["month"]}: {int(row["n_trades"]):3d}笔 | '
          f'PnL {row["total_pnl"]:>9,.0f}元 | 胜率{row["win_rate"]:.0%} | '
          f'强平{fc}/信号{sr}')

# ── 保存 CSV ──────────────────────────────────────
col_order = [
    'open_time', 'close_time', 'call_put', 'K', 'direction',
    'del_m0', 'del_m1', 'hold_minutes', 'close_reason',
    'open_px_m0', 'open_px_m1', 'close_px_m0', 'close_px_m1',
    'pnl_m0', 'pnl_m1', 'pnl_gross', 'commission', 'pnl_net',
    'z_at_open', 'iv_diff_open', 'roll_mean_open', 'roll_std_open',
]
trades_df[col_order].sort_values('open_time').to_csv(
    OUT_TRADES, index=False, encoding='utf-8-sig'
)
print(f'\n  → 交易明细：{OUT_TRADES}')

# ══════════════════════════════════════════════════
#  图1：3 面板净值曲线
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(14, 12),
                         gridspec_kw={'height_ratios': [3, 1.2, 1.2]})
fig.suptitle(
    f'S2.1 Scanner 回测净值曲线\n'
    f'IV 差值均值回归 | 分钟级 | 滚动{ROLLING_WIN}分钟 | '
    f'开仓±{ENTRY_SIGMA}σ | 强平=交割前第{FORCE_CLOSE_DAYS}日{FORCE_CLOSE_HOUR}:{FORCE_CLOSE_MIN:02d}',
    fontsize=11, fontweight='bold', y=1.01,
)

# -- 累计 PnL --
ax = axes[0]
ax.plot(cum_pnl.index, cum_pnl.values / 1e4, color='#2563eb', lw=1.8, label='累计P&L（万元）')
ax.fill_between(cum_pnl.index, 0, cum_pnl.values / 1e4, alpha=0.08, color='#2563eb')
if len(cum_pnl) > 0 and max_dd < 0:
    dd_end  = drawdown.idxmin()
    dd_peak = cum_pnl[:dd_end].idxmax()
    ax.fill_between(
        cum_pnl[dd_peak:dd_end].index,
        cum_pnl[dd_peak:dd_end].values / 1e4,
        roll_max[dd_peak:dd_end].values / 1e4,
        alpha=0.25, color='#dc2626',
        label=f'最大回撤 {max_dd/1e4:.2f}万元',
    )
ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax.set_ylabel('累计 P&L（万元）', fontsize=10)
ax.set_title('(a) 累计 P&L 曲线', fontsize=10)
ax.legend(fontsize=9)
ax.set_facecolor('#f9fafb')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.tick_params(axis='x', rotation=30)

# -- 月度 PnL --
ax2 = axes[1]
monthly_pnl = pnl_ts.resample('ME').sum() / 1e4
colors_m = ['#16a34a' if v >= 0 else '#dc2626' for v in monthly_pnl.values]
ax2.bar(monthly_pnl.index, monthly_pnl.values, width=20,
        color=colors_m, alpha=0.8, edgecolor='white', lw=0.5)
ax2.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax2.set_ylabel('月度 P&L（万元）', fontsize=9)
ax2.set_title('(b) 月度 P&L', fontsize=10)
ax2.set_facecolor('#f9fafb')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.tick_params(axis='x', rotation=30)

# -- IV diff 信号序列 --
ax3 = axes[2]
for cp, c, ls_ in [('C', '#2563eb', '-'), ('P', '#dc2626', '--')]:
    sub = sig_df[sig_df['call_put'] == cp].sort_values('minute')
    if sub.empty:
        continue
    ax3.plot(sub['minute'], sub['iv_diff'],
             color=c, lw=0.7, ls=ls_, alpha=0.7,
             label=f'{"Call" if cp=="C" else "Put"} IV diff（M+0−M+1）')
    ax3.plot(sub['minute'], sub['roll_mean'],
             color=c, lw=1.3, ls=':', alpha=0.5)
ax3.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax3.set_ylabel('IV 差值（M+0−M+1）', fontsize=9)
ax3.set_title(f'(c) 信号序列（点线=滚动均值）', fontsize=10)
ax3.legend(fontsize=8)
ax3.set_facecolor('#f9fafb')
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax3.tick_params(axis='x', rotation=30)

plt.tight_layout()
fig.savefig(OUT_FIG, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'  → 净值曲线：{OUT_FIG}')

# ══════════════════════════════════════════════════
#  图2：7 面板多维度分析
# ══════════════════════════════════════════════════
C_GREEN  = '#2ecc71'; C_RED    = '#e74c3c'
C_BLUE   = '#2980b9'; C_ORANGE = '#e67e22'
C_GRAY   = '#95a5a6'; C_DARK   = '#2c3e50'

trades_df = trades_df.sort_values('close_time').reset_index(drop=True)
trades_df['cum_pnl']  = trades_df['pnl_net'].cumsum()
trades_df['trade_no'] = range(1, len(trades_df) + 1)
trades_df['year']     = trades_df['close_time'].dt.year

fig2 = plt.figure(figsize=(22, 18))
fig2.patch.set_facecolor('#f8f9fa')
gs = gridspec.GridSpec(3, 3, figure=fig2,
                       hspace=0.42, wspace=0.38,
                       left=0.06, right=0.97, top=0.93, bottom=0.05)

# ① 累积净值（按交易笔序）
ax1 = fig2.add_subplot(gs[0, :])
ax1.set_facecolor('#fdfdfd')
ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                 where=trades_df['cum_pnl'] >= 0, alpha=0.25, color=C_GREEN)
ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                 where=trades_df['cum_pnl'] < 0, alpha=0.25, color=C_RED)
ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)

for _, row in trades_df.iterrows():
    color  = C_GREEN if row['pnl_net'] > 0 else C_RED
    marker = 'o' if row['close_reason'] == 'signal_revert' else '^'
    ax1.scatter(row['trade_no'], row['cum_pnl'],
                color=color, marker=marker, s=40, zorder=6, alpha=0.7)

for yr in sorted(trades_df['year'].unique()):
    idx = trades_df[trades_df['year'] == yr].index
    if len(idx) == 0:
        continue
    x     = trades_df.loc[idx[0], 'trade_no']
    total = trades_df[trades_df['year'] == yr]['pnl_net'].sum()
    last_x = trades_df.loc[idx[-1], 'trade_no']
    last_c = trades_df.loc[idx[-1], 'cum_pnl']
    color  = C_GREEN if total >= 0 else C_RED
    ax1.axvline(x, color=C_GRAY, ls=':', lw=1.2, alpha=0.7)
    ax1.annotate(f'{yr}\n{total:+,.0f}元\n({len(idx)}笔)',
                 xy=(last_x, last_c), xytext=(last_x + 1, last_c + 200),
                 fontsize=8, color=color, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color, lw=0.8))

legend_p = [
    mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈利'),
    mpatches.Patch(color=C_RED,   alpha=0.7, label='亏损'),
    plt.scatter([], [], marker='o', color=C_GRAY, s=40, label='信号回归平仓'),
    plt.scatter([], [], marker='^', color=C_GRAY, s=40, label='强平'),
]
ax1.legend(handles=legend_p, loc='upper left', fontsize=9, framealpha=0.8)
ax1.set_title('S2.1 策略累积净值曲线（按交易笔序）', fontsize=13, fontweight='bold', pad=8)
ax1.set_xlabel('交易笔序号', fontsize=10)
ax1.set_ylabel('累积盈亏（元）', fontsize=10)
ax1.set_xlim(0.5, len(trades_df) + 1)
ax1.grid(True, alpha=0.3, ls='--')

# ② 月度 PnL 柱图
ax2b = fig2.add_subplot(gs[1, 0])
ax2b.set_facecolor('#fdfdfd')
monthly = trades_df.groupby('month')['pnl_net'].sum().reset_index()
monthly['month_str'] = monthly['month'].astype(str)
colors_bar = [C_GREEN if v >= 0 else C_RED for v in monthly['pnl_net']]
ax2b.bar(range(len(monthly)), monthly['pnl_net'], color=colors_bar, alpha=0.8, width=0.7)
ax2b.axhline(0, color='black', lw=0.8)
ax2b.set_xticks(range(len(monthly)))
ax2b.set_xticklabels(monthly['month_str'], rotation=70, fontsize=7)
ax2b.set_title('月度盈亏汇总', fontsize=11, fontweight='bold')
ax2b.set_ylabel('盈亏（元）', fontsize=9)
ax2b.grid(axis='y', alpha=0.3, ls='--')

# ③ 平仓原因 × CP
ax3b = fig2.add_subplot(gs[1, 1])
ax3b.set_facecolor('#fdfdfd')
pivot = trades_df.groupby(['close_reason', 'call_put'])['pnl_net'].sum().unstack(fill_value=0)
pivot.index = [{'force_close': '强平', 'signal_revert': '信号回归', 'end_of_data': '期末清仓'}.get(i, i)
               for i in pivot.index]
for col in ['C', 'P']:
    if col not in pivot.columns:
        pivot[col] = 0
x = np.arange(len(pivot)); w = 0.35
b1 = ax3b.bar(x - w/2, pivot['C'], w, label='认购(Call)',
              color=[C_GREEN if v >= 0 else C_RED for v in pivot['C']], alpha=0.85)
b2 = ax3b.bar(x + w/2, pivot['P'], w, label='认沽(Put)',
              color=[C_BLUE if v >= 0 else C_ORANGE for v in pivot['P']], alpha=0.85)
ax3b.axhline(0, color='black', lw=0.8)
ax3b.set_xticks(x); ax3b.set_xticklabels(pivot.index, fontsize=9)
ax3b.set_title('平仓原因 × 期权类型', fontsize=11, fontweight='bold')
ax3b.set_ylabel('总盈亏（元）', fontsize=9)
ax3b.legend(fontsize=9)
ax3b.grid(axis='y', alpha=0.3, ls='--')
for bg in [b1, b2]:
    for bar in bg:
        h = bar.get_height()
        if abs(h) > 50:
            ax3b.text(bar.get_x() + bar.get_width()/2, h + (60 if h >= 0 else -200),
                      f'{h:+.0f}', ha='center', fontsize=8, fontweight='bold')

# ④ z-score vs 单笔 PnL
ax4b = fig2.add_subplot(gs[1, 2])
ax4b.set_facecolor('#fdfdfd')
for cp, mk, lb in [('C', 'o', '认购Call'), ('P', 's', '认沽Put')]:
    sub = trades_df[trades_df['call_put'] == cp]
    sc  = [C_GREEN if v > 0 else C_RED for v in sub['pnl_net']]
    ax4b.scatter(sub['z_at_open'], sub['pnl_net'],
                 c=sc, marker=mk, s=50, alpha=0.7, label=lb,
                 edgecolors='white', lw=0.4)
if len(trades_df) > 1:
    z_ = np.polyfit(trades_df['z_at_open'], trades_df['pnl_net'], 1)
    xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
    ax4b.plot(xs, np.poly1d(z_)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7, label='趋势线')
ax4b.axhline(0, color='black', lw=0.8)
ax4b.axvline(ENTRY_SIGMA,  color=C_ORANGE, lw=1, ls=':', alpha=0.8, label=f'开仓阈值 ±{ENTRY_SIGMA}σ')
ax4b.axvline(-ENTRY_SIGMA, color=C_ORANGE, lw=1, ls=':', alpha=0.8)
ax4b.set_title('开仓 z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
ax4b.set_xlabel('开仓时 z-score', fontsize=9)
ax4b.set_ylabel('单笔盈亏（元）', fontsize=9)
ax4b.legend(fontsize=8)
ax4b.grid(True, alpha=0.3, ls='--')

# ⑤ 持仓分钟数分布
ax5b = fig2.add_subplot(gs[2, 0])
ax5b.set_facecolor('#fdfdfd')
for reason, color, label in [
    ('force_close',   C_RED,   '强平'),
    ('signal_revert', C_GREEN, '信号回归'),
]:
    sub = trades_df[trades_df['close_reason'] == reason]['hold_minutes']
    if len(sub) == 0:
        continue
    ax5b.hist(sub, bins=30, alpha=0.7, color=color,
              label=f'{label} (n={len(sub)})', edgecolor='white', lw=0.5)
ax5b.set_title('持仓分钟数分布', fontsize=11, fontweight='bold')
ax5b.set_xlabel('持仓分钟数', fontsize=9)
ax5b.set_ylabel('笔数', fontsize=9)
ax5b.legend(fontsize=9)
ax5b.grid(axis='y', alpha=0.3, ls='--')

# ⑥ 单腿 PnL 贡献
ax6b = fig2.add_subplot(gs[2, 1])
ax6b.set_facecolor('#fdfdfd')
pm0w = trades_df[trades_df['pnl_m0'] >= 0]['pnl_m0'].sum()
pm0l = trades_df[trades_df['pnl_m0'] < 0]['pnl_m0'].sum()
pm1w = trades_df[trades_df['pnl_m1'] >= 0]['pnl_m1'].sum()
pm1l = trades_df[trades_df['pnl_m1'] < 0]['pnl_m1'].sum()
cats = ['M+0盈利腿', 'M+0亏损腿', 'M+1盈利腿', 'M+1亏损腿']
vals = [pm0w, pm0l, pm1w, pm1l]
cols = [C_GREEN, C_RED, C_BLUE, C_ORANGE]
bars6 = ax6b.bar(cats, vals, color=cols, alpha=0.85, edgecolor='white', lw=0.8)
ax6b.axhline(0, color='black', lw=0.8)
for bar, val in zip(bars6, vals):
    ax6b.text(bar.get_x() + bar.get_width()/2,
              val + (100 if val >= 0 else -300),
              f'{val:+,.2f}', ha='center', fontsize=9, fontweight='bold', color=C_DARK)
ax6b.set_title('单腿 PnL 贡献（M+0 vs M+1）', fontsize=11, fontweight='bold')
ax6b.set_ylabel('总盈亏（点）', fontsize=9)
ax6b.set_xticklabels(cats, fontsize=8.5)
ax6b.grid(axis='y', alpha=0.3, ls='--')

# ⑦ 方向 × CP 横柱归因
ax7b = fig2.add_subplot(gs[2, 2])
ax7b.set_facecolor('#fdfdfd')
grp = (trades_df.groupby(['direction', 'call_put'])['pnl_net']
       .agg(['sum', 'count']).reset_index())
grp['label'] = (
    grp['direction'].map({'sell_near': '卖近/买远', 'buy_near': '买近/卖远'})
    + '\n'
    + grp['call_put'].map({'C': 'Call', 'P': 'Put'})
)
cols_g = [C_GREEN if v >= 0 else C_RED for v in grp['sum']]
bars7  = ax7b.barh(grp['label'], grp['sum'], color=cols_g, alpha=0.85, edgecolor='white')
ax7b.axvline(0, color='black', lw=0.8)
for bar, row in zip(bars7, grp.itertuples()):
    ax7b.text(
        row.sum + (60 if row.sum >= 0 else -60),
        bar.get_y() + bar.get_height()/2,
        f'{row.sum:+,.0f}元 ({row.count}笔)',
        va='center', ha='left' if row.sum >= 0 else 'right',
        fontsize=8.5, fontweight='bold',
    )
ax7b.set_title('方向 × 期权类型盈亏归因', fontsize=11, fontweight='bold')
ax7b.set_xlabel('总盈亏（元）', fontsize=9)
ax7b.grid(axis='x', alpha=0.3, ls='--')

fig2.suptitle(
    f'S2.1 策略回测多维度分析\n'
    f'（IV 差值均值回归 | 分钟级日历价差 | ±{ENTRY_SIGMA}σ | '
    f'交割前第{FORCE_CLOSE_DAYS}日强平 | {all_trade_dates[0].year}–{all_trade_dates[-1].year}）',
    fontsize=14, fontweight='bold', color=C_DARK, y=0.975,
)
fig2.savefig(OUT_MULTI, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
plt.close(fig2)
print(f'  → 多维度分析图：{OUT_MULTI}')

print('\n[完成]')
print(f'  输出：{OUT_TRADES}  |  {OUT_FIG}  |  {OUT_MULTI}')
