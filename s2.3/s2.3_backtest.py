#!/usr/bin/env python3
"""
S2.3 Scanner Backtest — IV Ratio 均值回归 | 资金管理 + 流动性惩罚
====================================================================
在 S3（s2_2_backtest.py）基础上的改动：

  【新增①】真实资金管理（初始 1000 万）
    - 开仓资金占用：
        买方腿（买期权）  = 权利金 × 100（全额占用）
        卖方腿（卖期权）  = 权利金 × 100 × MARGIN_RATIO（保证金，
                            策略同时对冲享 0.5 折扣，默认 MARGIN_RATIO=0.5）
    - 平仓资金变动：
        买回腿（平空头）  = -权利金 × 100（占用释放）
        卖出腿（平多头）  = +权利金 × 100（回收权利金）
    - 开仓约束：若开仓后总占用 > MAX_CAPITAL，跳过本笔

  【新增②】卖出期权权利金 30 分钟冷却
    - 卖出期权平仓（买回空头腿）后，回收的权利金放入冷却队列
    - 冷却 COOLDOWN_MIN=30 分钟后才计入可用资金
    - 每分钟循环开始时先解锁到期的冷却资金

  【新增③】流动性惩罚函数（基于 bid-ask spread 分档加 tick）
    spread_pct = (ask1 - bid1) / mid_price
    ├─ spread_pct ≤ 0.5%  → +1 tick（原有）
    ├─ 0.5% < spread ≤ 1.5% → +2 tick
    └─ spread > 1.5%       → +3 tick（流动性极差）
    买入加 tick，卖出减 tick（tick惩罚相同）
    若 mid_price=0 或 spread 无法计算，退回 +2 tick

  其余逻辑完全继承 S3：
    信号：IV Ratio = iv_m1/iv_m0，2400分钟滚动，shift(1)无未来函数
    多σ扫描：[2.0, 2.5, 3.0]，各自独立账户
    开仓条件：|z|>σ，days_left≥7，前日成交量≥1000
    平仓条件：|z_exit|≤0.3 或 强平（交割前第5日14:01）
    手续费：15元/手/侧

输出：
    s2.3_trades_{sigma}sigma.csv  —— 每笔交易明细（新增资金字段）
    s2.3_trades_all.csv           —— 三σ合并
    s2.3_capital_{sigma}sigma.csv —— 按日资金占用时序
    s2.3_pnl_curve.png            —— 三σ净值对比 + 资金占用曲线
    s2.3_analysis_{sigma}sigma.png—— 多维度分析
"""

from __future__ import annotations

import glob
import sys
import warnings
from bisect import bisect_right
from collections import deque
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
ROLLING_WIN         = 2400
MIN_PERIODS         = 100
ENTRY_SIGMA_LIST    = [2.0, 2.5, 3.0]
EXIT_ZSCORE         = 0.3

# ── ATM 筛选 ─────────────────────────────────────
KS_LO, KS_HI       = 0.95, 1.05

# ── 执行价格 ─────────────────────────────────────
TICK_SIZE           = 0.2           # 最小变动价位（点）
CONTRACT_MULT       = 100           # 合约乘数（元/点）

# ── 流动性 & 交割约束 ────────────────────────────
MIN_VOLUME_M0       = 1000
NO_OPEN_DAYS        = 7
FORCE_CLOSE_DAYS    = 5
FORCE_CLOSE_HOUR    = 14
FORCE_CLOSE_MIN     = 1

# ── 资金管理（新增）────────────────────────────
INITIAL_CAPITAL     = 10_000_000    # 初始资金：1000 万元
MARGIN_RATIO        = 0.5           # 卖出期权保证金折扣（日历价差对冲优惠）
COOLDOWN_MIN        = 30            # 卖出权利金冷却时间（分钟）

# ── 成本 ────────────────────────────────────────
COMMISSION_PER_LEG  = 15            # 元/手/侧

# ── 流动性惩罚 spread 分档阈值 ───────────────────
SPREAD_TIER1        = 0.005         # ≤0.5%  → +1 tick
SPREAD_TIER2        = 0.015         # ≤1.5%  → +2 tick
                                    # >1.5%  → +3 tick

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

for cp in ['C','P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)
    sig_df.loc[mask, 'roll_mean'] = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).mean()
    sig_df.loc[mask, 'roll_std']  = shifted.rolling(ROLLING_WIN, min_periods=MIN_PERIODS).std()

sig_df['z_score'] = (
    (sig_df['iv_ratio'] - sig_df['roll_mean'])
    / sig_df['roll_std'].replace(0, np.nan)
)
sig_df = sig_df.dropna(subset=['z_score']).copy()

signal_lk: dict[tuple, dict] = {
    (row.minute, row.call_put): {
        'iv_ratio': row.iv_ratio, 'roll_mean': row.roll_mean,
        'roll_std': row.roll_std, 'z_score': row.z_score,
    }
    for row in sig_df.itertuples()
}
print(f'  有效信号：Call {sum(1 for k in signal_lk if k[1]=="C"):,}  Put {sum(1 for k in signal_lk if k[1]=="P"):,}')
z_all = pd.Series([v['z_score'] for v in signal_lk.values()])
print(f'  z-score：mean={z_all.mean():.3f}  std={z_all.std():.3f}')
for sig in ENTRY_SIGMA_LIST:
    print(f'    |z|>{sig}σ：{(z_all.abs()>sig).sum():,} 次')

# ══════════════════════════════════════════════════
#  3. 分钟索引
# ══════════════════════════════════════════════════
print('[3/7] 建立分钟索引...')
gb          = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
print(f'  总分钟数：{len(all_minutes):,}')

# ══════════════════════════════════════════════════
#  4. 前日成交量查询表
# ══════════════════════════════════════════════════
print('[4/7] 构建前日成交量查询表...')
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

# ══════════════════════════════════════════════════
#  5. 交易日计数 & 强平窗口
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

def _spread_ticks(ms_row: pd.Series) -> int:
    """
    流动性惩罚：根据 bid-ask spread 相对价格的比例，返回额外 tick 数。
    ≤0.5%  → 1 tick（流动性好）
    ≤1.5%  → 2 tick（流动性一般）
    >1.5%  → 3 tick（流动性差）
    无法计算时 → 2 tick（保守默认）
    """
    try:
        bid = float(ms_row['bid1'])
        ask = float(ms_row['ask1'])
        mid = float(ms_row['mid_price'])
        if mid > 0 and bid > 0 and ask >= bid:
            spread_pct = (ask - bid) / mid
            if spread_pct <= SPREAD_TIER1:
                return 1
            elif spread_pct <= SPREAD_TIER2:
                return 2
            else:
                return 3
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return 2   # fallback


def _get_row(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> pd.Series | None:
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return rows.iloc[0] if len(rows) > 0 else None


def _exec_buy(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> tuple[float|None, int]:
    """
    买入执行价 = bid1 + n*TICK（n由流动性分档决定）
    返回 (价格, tick数) 或 (None, 0)
    """
    r = _get_row(ms, cp, K, del_d)
    if r is None:
        return None, 0
    n = _spread_ticks(r)
    v = r['bid1']
    if pd.notna(v) and v > 0:
        return float(v) + n * TICK_SIZE, n
    v = r['mid_price']
    return ((float(v) + n * TICK_SIZE), n) if (pd.notna(v) and v > 0) else (None, 0)


def _exec_sell(ms: pd.DataFrame, cp: str, K: int, del_d: pd.Timestamp) -> tuple[float|None, int]:
    """
    卖出执行价 = ask1 - n*TICK（n由流动性分档决定）
    返回 (价格, tick数) 或 (None, 0)
    """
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
    """
    开仓时的资金占用（元）。
    sell_near：卖m0（保证金），买m1（权利金）
    buy_near： 买m0（权利金），卖m1（保证金）
    保证金 = 权利金 × MARGIN_RATIO（日历价差对冲折扣）
    """
    premium_m0 = px_m0 * CONTRACT_MULT
    premium_m1 = px_m1 * CONTRACT_MULT
    if direction == 'sell_near':
        # m0 空头（卖）→ 保证金；m1 多头（买）→ 权利金
        return premium_m0 * MARGIN_RATIO + premium_m1
    else:
        # m0 多头（买）→ 权利金；m1 空头（卖）→ 保证金
        return premium_m0 + premium_m1 * MARGIN_RATIO


def _capital_close_delta(pos: dict, px_m0: float, px_m1: float) -> tuple[float, float]:
    """
    平仓时的资金变动（元）。
    返回 (立即释放的资金, 需冷却30分钟才可用的资金)。

    规则：
      平仓买回空头腿（支出权利金）→ 立即减少占用（支付现金）
      平仓卖出多头腿（回收权利金）→ 进入冷却队列 30 分钟后可用

    sell_near 持仓：
      平仓买回m0（买入空头）：-px_m0*100（现金支出，立即释放m0保证金）
      平仓卖出m1（卖出多头）：+px_m1*100（现金回收，冷却30min）
    buy_near 持仓：
      平仓卖出m0（卖出多头）：+px_m0*100（现金回收，冷却30min）
      平仓买回m1（买入空头）：-px_m1*100（现金支出，立即释放m1保证金）
    """
    premium_m0 = px_m0 * CONTRACT_MULT
    premium_m1 = px_m1 * CONTRACT_MULT

    if pos['direction'] == 'sell_near':
        # 释放m0保证金（原来占用 open_px_m0*100*MARGIN_RATIO）
        # 支出买m0权利金（现金减少，净释放 = 保证金 - 买回成本，可能为负）
        # 简化：平仓后立即释放全部m0保证金占用，买m0是现金支出（不在占用里）
        # 回收m1权利金 → 冷却
        immediate   = pos['open_px_m0'] * CONTRACT_MULT * MARGIN_RATIO  # 释放m0保证金
        cooled      = premium_m1                                         # 回收m1权利金（冷却）
    else:  # buy_near
        # 释放m1保证金
        immediate   = pos['open_px_m1'] * CONTRACT_MULT * MARGIN_RATIO  # 释放m1保证金
        cooled      = premium_m0                                         # 回收m0权利金（冷却）
    return immediate, cooled


def _make_record(pos: dict, close_time: pd.Timestamp, pk: tuple,
                 px_m0: float, px_m1: float, reason: str,
                 sigma: float, ticks_m0: int, ticks_m1: int) -> tuple[dict, float]:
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
        'open_ticks_m0':   pos.get('open_ticks_m0', 1),
        'open_ticks_m1':   pos.get('open_ticks_m1', 1),
        'close_ticks_m0':  ticks_m0,
        'close_ticks_m1':  ticks_m1,
        'capital_used':    round(pos['capital_used'], 2),
    }
    return rec, net


# ══════════════════════════════════════════════════
#  6. 回测主循环（三个 σ 并行）
# ══════════════════════════════════════════════════
print(f'[6/7] 执行回测（σ = {ENTRY_SIGMA_LIST}，单次循环，资金管理+流动性惩罚）...')

# 每个 σ 分配独立状态
positions_all       = {s: {} for s in ENTRY_SIGMA_LIST}
force_pending_all   = {s: set() for s in ENTRY_SIGMA_LIST}
no_open_dates_all   = {s: set() for s in ENTRY_SIGMA_LIST}
closed_trades_all   = {s: [] for s in ENTRY_SIGMA_LIST}
daily_pnl_all       = {s: {} for s in ENTRY_SIGMA_LIST}

# ── 资金管理状态 ─────────────────────────────────
# available_cash[s]  : 当前可用现金（元）
# capital_used[s]    : 当前已占用资金（元，仓位保证金+权利金之和）
# cooldown_queue[s]  : deque of (unlock_time: pd.Timestamp, amount: float)
available_cash  = {s: float(INITIAL_CAPITAL) for s in ENTRY_SIGMA_LIST}
capital_used    = {s: 0.0                    for s in ENTRY_SIGMA_LIST}
cooldown_queue  = {s: deque()               for s in ENTRY_SIGMA_LIST}

# ── 资金追踪序列（每日快照） ─────────────────────
daily_capital_all = {s: {} for s in ENTRY_SIGMA_LIST}  # date -> capital_used

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        info = '  '.join(
            f'σ{s}:pos={len(positions_all[s])}'
            f'/closed={len(closed_trades_all[s])}'
            f'/cash={available_cash[s]/1e4:.0f}万'
            for s in ENTRY_SIGMA_LIST
        )
        print(f'  [{i:>7,}/{len(all_minutes):,}]  {info}')

    ms     = gb.get_group(t)
    t_date = t.normalize()

    for sigma in ENTRY_SIGMA_LIST:
        positions     = positions_all[sigma]
        force_pending = force_pending_all[sigma]
        no_open_dates = no_open_dates_all[sigma]
        closed_trades = closed_trades_all[sigma]
        daily_pnl     = daily_pnl_all[sigma]
        cq            = cooldown_queue[sigma]
        min_pnl       = 0.0

        # ── 0: 解锁冷却资金 ─────────────────────────
        while cq and cq[0][0] <= t:
            _, amount = cq.popleft()
            available_cash[sigma] += amount

        # ── A：标记强平 ──────────────────────────────
        for pk, pos in positions.items():
            dd_norm  = pd.Timestamp(pos['del_m0'].year, pos['del_m0'].month, pos['del_m0'].day)
            fc_start = fc_window_start.get(dd_norm)
            if fc_start is not None and t >= fc_start:
                force_pending.add(pk)
                no_open_dates.add(dd_norm)

        # ── B：强平执行 ─────────────────────────────
        done_fc = []
        for pk in list(force_pending):
            if pk not in positions:
                force_pending.discard(pk)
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
                done_fc.append((pk, px_m0, px_m1, tk0, tk1))

        for pk, px_m0, px_m1, tk0, tk1 in done_fc:
            pos = positions.pop(pk)
            force_pending.discard(pk)
            # 资金释放
            immediate, cooled = _capital_close_delta(pos, px_m0, px_m1)
            capital_used[sigma]    -= pos['capital_used']
            available_cash[sigma]  += immediate
            if cooled > 0:
                unlock_time = t + pd.Timedelta(minutes=COOLDOWN_MIN)
                cq.append((unlock_time, cooled))
            rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'force_close', sigma, tk0, tk1)
            closed_trades.append(rec)
            min_pnl += net

        # ── C：信号平仓 ─────────────────────────────
        sig_close = []
        for pk, pos in positions.items():
            if pk in force_pending:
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
            force_pending.discard(pk)
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                if px_m0 is None:
                    px_m0, tk0 = pos['open_px_m0'], 1
                (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)
                if px_m1 is None:
                    px_m1, tk1 = pos['open_px_m1'], 1
            else:
                (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                if px_m0 is None:
                    px_m0, tk0 = pos['open_px_m0'], 1
                (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                if px_m1 is None:
                    px_m1, tk1 = pos['open_px_m1'], 1
            # 资金释放
            immediate, cooled = _capital_close_delta(pos, px_m0, px_m1)
            capital_used[sigma]    -= pos['capital_used']
            available_cash[sigma]  += immediate
            if cooled > 0:
                unlock_time = t + pd.Timedelta(minutes=COOLDOWN_MIN)
                cq.append((unlock_time, cooled))
            rec, net = _make_record(pos, t, pk, px_m0, px_m1, 'signal_revert', sigma, tk0, tk1)
            closed_trades.append(rec)
            min_pnl += net

        # ── D：新开仓（资金约束替换仓位数量约束）──────
        for cp in ['C', 'P']:
            sig = signal_lk.get((t, cp))
            if sig is None:
                continue
            z = sig['z_score']
            if abs(z) < sigma:
                continue

            direction = 'buy_near' if z > 0 else 'sell_near'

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

                ms_m1 = ms[
                    (ms['exp_slot']==2) & (ms['call_put']==cp) & (ms['strike_price']==K)
                ]
                if len(ms_m1) == 0:
                    continue
                del_m1 = sorted(ms_m1['delivery_date'].unique())[0]

                pk = (cp, K, del_m0, del_m1)
                if pk in positions:
                    continue

                if direction == 'sell_near':
                    (px_m0, tk0) = _exec_sell(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_buy(ms, cp, K, del_m1)
                else:
                    (px_m0, tk0) = _exec_buy(ms, cp, K, del_m0)
                    (px_m1, tk1) = _exec_sell(ms, cp, K, del_m1)

                if px_m0 is None or px_m1 is None:
                    continue

                # ── 资金约束检查 ────────────────────
                cap_needed = _capital_open(direction, px_m0, px_m1)
                if cap_needed > available_cash[sigma]:
                    continue   # 资金不足，跳过本笔

                # 开仓成功：更新资金状态
                available_cash[sigma]  -= cap_needed
                capital_used[sigma]    += cap_needed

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
                    'open_ticks_m0':  tk0,
                    'open_ticks_m1':  tk1,
                    'capital_used':   cap_needed,
                }
                break  # 每个 CP 每分钟只开一仓

        daily_pnl[t_date]             = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_capital_all[sigma][t_date] = capital_used[sigma]

# 期末未平仓
t_last  = all_minutes[-1]
ms_last = gb.get_group(t_last)
for sigma in ENTRY_SIGMA_LIST:
    if positions_all[sigma]:
        print(f'  ⚠ σ={sigma}：期末 {len(positions_all[sigma])} 笔未平仓，按最后分钟价格清仓')
        for pk, pos in list(positions_all[sigma].items()):
            cp, K, del_m0, del_m1 = pk
            if pos['direction'] == 'sell_near':
                (px_m0, tk0) = _exec_buy(ms_last, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 1
                (px_m1, tk1) = _exec_sell(ms_last, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 1
            else:
                (px_m0, tk0) = _exec_sell(ms_last, cp, K, del_m0)
                if px_m0 is None: px_m0, tk0 = pos['open_px_m0'], 1
                (px_m1, tk1) = _exec_buy(ms_last, cp, K, del_m1)
                if px_m1 is None: px_m1, tk1 = pos['open_px_m1'], 1
            immediate, cooled = _capital_close_delta(pos, px_m0, px_m1)
            capital_used[sigma] -= pos['capital_used']
            available_cash[sigma] += immediate + cooled  # 期末不再冷却
            rec, net = _make_record(pos, t_last, pk, px_m0, px_m1, 'end_of_data', sigma, tk0, tk1)
            closed_trades_all[sigma].append(rec)
            daily_pnl_all[sigma][t_last.normalize()] = (
                daily_pnl_all[sigma].get(t_last.normalize(), 0.0) + net
            )

for sigma in ENTRY_SIGMA_LIST:
    print(f'  σ={sigma}：已平仓 {len(closed_trades_all[sigma])} 笔  '
          f'期末现金 {available_cash[sigma]/1e4:.1f}万')

# ══════════════════════════════════════════════════
#  7. 统计 & 输出
# ══════════════════════════════════════════════════
print('[7/7] 统计与输出...')

SIGMA_COLORS = {2.0: '#2563eb', 2.5: '#16a34a', 3.0: '#dc2626'}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'

summary_rows   = []
all_trades_dfs = {}
all_pnl_ts     = {}
all_cap_ts     = {}

for sigma in ENTRY_SIGMA_LIST:
    trades_df = pd.DataFrame(closed_trades_all[sigma])
    if trades_df.empty:
        print(f'  ⚠ σ={sigma}：无已平仓交易')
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

    # 资金占用时序
    cap_ts = (pd.Series(daily_capital_all[sigma]).sort_index()
               .reindex(pd.DatetimeIndex(all_trade_dates), fill_value=0.0)
               .ffill().fillna(0))

    total_pnl     = trades_df['pnl_net'].sum()
    win_mask      = trades_df['pnl_net'] > 0
    win_rate      = win_mask.mean()
    avg_win       = trades_df.loc[win_mask,  'pnl_net'].mean() if win_mask.any() else 0
    avg_loss      = trades_df.loc[~win_mask, 'pnl_net'].mean() if (~win_mask).any() else 0
    profit_factor = (
        trades_df.loc[win_mask, 'pnl_net'].sum() /
        abs(trades_df.loc[~win_mask, 'pnl_net'].sum())
        if (~win_mask).any() and trades_df.loc[~win_mask, 'pnl_net'].sum() != 0 else float('inf')
    )
    avg_hold     = trades_df['hold_minutes'].mean()
    max_cap_used = cap_ts.max()
    ann_days     = (pd.Timestamp(all_trade_dates[-1]) - pd.Timestamp(all_trade_dates[0])).days
    ann_ret      = (total_pnl / max(max_cap_used, 1)) * (365 / max(ann_days, 1)) * 100

    # tick 惩罚统计
    avg_open_tick  = (trades_df['open_ticks_m0'] + trades_df['open_ticks_m1']).mean() / 2
    avg_close_tick = (trades_df['close_ticks_m0'] + trades_df['close_ticks_m1']).mean() / 2
    total_tick_cost = ((trades_df['open_ticks_m0'] + trades_df['open_ticks_m1'] +
                        trades_df['close_ticks_m0'] + trades_df['close_ticks_m1']).sum()
                       * TICK_SIZE * CONTRACT_MULT)

    all_trades_dfs[sigma] = trades_df
    all_pnl_ts[sigma]     = (pnl_ts, cum_pnl, drawdown, roll_max)
    all_cap_ts[sigma]     = cap_ts

    summary_rows.append({
        'sigma': sigma, 'n_trades': len(trades_df),
        'total_pnl': total_pnl, 'win_rate': win_rate,
        'sharpe': sharpe, 'max_dd': max_dd,
        'max_cap': max_cap_used, 'ann_ret': ann_ret,
        'avg_hold': avg_hold, 'tick_cost': total_tick_cost,
    })

    # ── 打印摘要 ────────────────────────────────
    sep = '=' * 66
    print(f'\n{sep}')
    print(f' S2.3 回测摘要  |  σ = {sigma}')
    print(sep)
    print(f'  数据区间：{all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}')
    print(f'  初始资金：{INITIAL_CAPITAL/1e4:.0f} 万元  |  卖方保证金折扣：{MARGIN_RATIO}')
    print(f'  流动性惩罚：≤{SPREAD_TIER1:.1%}→1tick  ≤{SPREAD_TIER2:.1%}→2tick  >→3tick')
    print(f'  冷却期：{COOLDOWN_MIN}分钟')
    print(f'  总交易笔数：{len(trades_df)}  '
          f'(C {(trades_df["call_put"]=="C").sum()}  P {(trades_df["call_put"]=="P").sum()})')
    print(f'  总净利：{total_pnl:,.0f} 元  (毛利 {trades_df["pnl_gross"].sum():,.0f}  '
          f'手续费 {trades_df["commission"].sum():,.0f})')
    print(f'  胜率：{win_rate:.1%}  盈：{avg_win:,.0f}元  亏：{avg_loss:,.0f}元  '
          f'盈亏比：{profit_factor:.2f}')
    print(f'  Sharpe：{sharpe:.3f}  最大回撤：{max_dd:,.0f}元')
    print(f'  最大资金占用：{max_cap_used:,.0f} 元 ({max_cap_used/INITIAL_CAPITAL*100:.1f}%)')
    print(f'  年化收益率（基于最大占用）：{ann_ret:.1f}%')
    print(f'  平均持仓：{avg_hold:.0f} 分钟')
    print(f'  Tick惩罚汇总：开仓均{avg_open_tick:.2f}tick  平仓均{avg_close_tick:.2f}tick  '
          f'总tick成本：{total_tick_cost:,.0f}元')
    print(f'  期末可用现金：{available_cash[sigma]/1e4:.2f} 万元')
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

    # ── 保存 CSV ────────────────────────────────
    col_order = [
        'open_time','close_time','call_put','K','direction',
        'del_m0','del_m1','hold_minutes','close_reason',
        'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
        'pnl_m0','pnl_m1','pnl_gross','commission','pnl_net',
        'z_at_open','iv_ratio_open','roll_mean_open','roll_std_open',
        'entry_sigma','capital_used',
        'open_ticks_m0','open_ticks_m1','close_ticks_m0','close_ticks_m1',
    ]
    out_csv = BASE_DIR / f's2.3_trades_{sigma}sigma.csv'
    trades_df[[c for c in col_order if c in trades_df.columns]].sort_values('open_time').to_csv(
        out_csv, index=False, encoding='utf-8-sig'
    )
    # 资金占用时序
    cap_df = cap_ts.reset_index()
    cap_df.columns = ['date', 'capital_used']
    cap_df['available_cash'] = INITIAL_CAPITAL - cap_df['capital_used']
    cap_df['utilization_pct'] = cap_df['capital_used'] / INITIAL_CAPITAL * 100
    out_cap = BASE_DIR / f's2.3_capital_{sigma}sigma.csv'
    cap_df.to_csv(out_cap, index=False, encoding='utf-8-sig')
    print(f'\n  → 交易明细：{out_csv}')
    print(f'  → 资金时序：{out_cap}')

# 合并 CSV
combined = pd.concat([all_trades_dfs[s] for s in ENTRY_SIGMA_LIST if s in all_trades_dfs], ignore_index=True)
combined.sort_values(['entry_sigma','open_time']).to_csv(
    BASE_DIR / 's2.3_trades_all.csv', index=False, encoding='utf-8-sig'
)

# ══════════════════════════════════════════════════
#  图1：净值曲线 + 资金占用对比
# ══════════════════════════════════════════════════
fig1, axes = plt.subplots(4, 1, figsize=(16, 18),
                           gridspec_kw={'height_ratios': [3, 1.5, 1.2, 1.2]})
fig1.suptitle(
    f'S2.3 策略回测  |  IV Ratio 均值回归  |  资金管理 + 流动性惩罚\n'
    f'初始资金 {INITIAL_CAPITAL/1e4:.0f}万  |  卖方保证金折扣 {MARGIN_RATIO}  |  '
    f'冷却 {COOLDOWN_MIN}min  |  σ = {ENTRY_SIGMA_LIST}',
    fontsize=11, fontweight='bold', y=1.01,
)

# (a) 累计净值
ax_eq = axes[0]
ax_eq.set_facecolor('#f9fafb')
ax_eq.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_pnl_ts:
        continue
    _, cum, _, _ = all_pnl_ts[sigma]
    n     = len(all_trades_dfs[sigma]) if sigma in all_trades_dfs else 0
    total = all_trades_dfs[sigma]['pnl_net'].sum() if sigma in all_trades_dfs else 0
    sr    = next((r['sharpe'] for r in summary_rows if r['sigma']==sigma), 0)
    ax_eq.plot(cum.index, cum.values/1e4, color=SIGMA_COLORS[sigma], lw=1.8,
               label=f'{sigma}σ  n={n}  净利={total:+,.0f}元  Sharpe={sr:.2f}')
ax_eq.set_ylabel('累计 P&L（万元）', fontsize=10)
ax_eq.set_title('(a) 三 σ 累计净值曲线', fontsize=10)
ax_eq.legend(fontsize=9)
ax_eq.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_eq.tick_params(axis='x', rotation=30)
ax_eq.grid(True, alpha=0.2, ls='--')

# (b) 月度 PnL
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
ax_mo.set_title('(b) 月度 P&L 对比', fontsize=10)
ax_mo.legend(fontsize=8)
ax_mo.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_mo.tick_params(axis='x', rotation=30)
ax_mo.grid(True, alpha=0.2, ls='--')

# (c) 资金占用率
ax_cap = axes[2]
ax_cap.set_facecolor('#f9fafb')
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_cap_ts:
        continue
    cap = all_cap_ts[sigma]
    ax_cap.fill_between(cap.index, 0, cap.values/1e4, alpha=0.25, color=SIGMA_COLORS[sigma])
    ax_cap.plot(cap.index, cap.values/1e4, color=SIGMA_COLORS[sigma], lw=1.0,
                label=f'{sigma}σ (峰值={cap.max()/1e4:.0f}万)')
ax_cap.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.7, label='初始资金')
ax_cap.set_ylabel('资金占用（万元）', fontsize=9)
ax_cap.set_title('(c) 逐日资金占用', fontsize=10)
ax_cap.legend(fontsize=8)
ax_cap.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_cap.tick_params(axis='x', rotation=30)
ax_cap.grid(True, alpha=0.2, ls='--')

# (d) IV Ratio 信号序列
ax_sig = axes[3]
ax_sig.set_facecolor('#f9fafb')
for cp, c, ls_ in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = sig_df[sig_df['call_put']==cp].sort_values('minute')
    if not sub.empty:
        ax_sig.plot(sub['minute'], sub['iv_ratio'],
                    color=c, lw=0.6, ls=ls_, alpha=0.5,
                    label=f'{"Call" if cp=="C" else "Put"} IV Ratio')
        ax_sig.plot(sub['minute'], sub['roll_mean'],
                    color=c, lw=1.1, ls=':', alpha=0.4)
ax_sig.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax_sig.set_ylabel('IV Ratio (m1/m0)', fontsize=9)
ax_sig.set_title(f'(d) 信号序列（窗口={ROLLING_WIN}分钟）', fontsize=9)
ax_sig.legend(fontsize=8)
ax_sig.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_sig.tick_params(axis='x', rotation=30)
ax_sig.grid(True, alpha=0.2, ls='--')

plt.tight_layout()
out_fig1 = BASE_DIR / 's2.3_pnl_curve.png'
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
    trades_df['trade_no'] = range(1, len(trades_df)+1)
    pnl_ts, cum_pnl, drawdown, roll_max = all_pnl_ts[sigma]
    cap_ts = all_cap_ts[sigma]
    sr     = next((r['sharpe'] for r in summary_rows if r['sigma']==sigma), 0)
    mc     = next((r['max_cap'] for r in summary_rows if r['sigma']==sigma), 0)
    ar     = next((r['ann_ret'] for r in summary_rows if r['sigma']==sigma), 0)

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
    for _, row in trades_df.iterrows():
        mc_ = C_GREEN if row['pnl_net'] > 0 else C_RED
        mk  = 'o' if row['close_reason']=='signal_revert' else '^'
        ax1.scatter(row['trade_no'], row['cum_pnl'], color=mc_, marker=mk, s=25, zorder=6, alpha=0.7)
    ax1.set_title(
        f'S2.3 σ={sigma} | 总净利={trades_df["pnl_net"].sum():+,.0f}元  '
        f'胜率={(trades_df["pnl_net"]>0).mean():.1%}  Sharpe={sr:.3f}  '
        f'最大占用={mc/1e4:.0f}万  年化={ar:.1f}%',
        fontsize=10, fontweight='bold')
    ax1.set_xlabel('交易笔序号', fontsize=10)
    ax1.set_ylabel('累积盈亏（元）', fontsize=10)
    ax1.legend(handles=[
        mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈利'),
        mpatches.Patch(color=C_RED, alpha=0.7, label='亏损'),
        plt.scatter([],[],marker='o',color=C_GRAY,s=25,label='信号平仓'),
        plt.scatter([],[],marker='^',color=C_GRAY,s=25,label='强平'),
    ], fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.25, ls='--')

    # ② 月度 PnL
    ax2b = fig2.add_subplot(gs[1,0])
    ax2b.set_facecolor('#fdfdfd')
    mo = trades_df.groupby('month')['pnl_net'].sum().reset_index()
    mo['ms'] = mo['month'].astype(str)
    ax2b.bar(range(len(mo)), mo['pnl_net'],
             color=[C_GREEN if v>=0 else C_RED for v in mo['pnl_net']],
             alpha=0.8, width=0.7)
    ax2b.axhline(0, color='black', lw=0.8)
    ax2b.set_xticks(range(len(mo))); ax2b.set_xticklabels(mo['ms'], rotation=70, fontsize=7)
    ax2b.set_title('月度盈亏', fontsize=11, fontweight='bold')
    ax2b.set_ylabel('盈亏（元）', fontsize=9)
    ax2b.grid(axis='y', alpha=0.25, ls='--')

    # ③ Tick 惩罚分布（新增）
    ax3b = fig2.add_subplot(gs[1,1])
    ax3b.set_facecolor('#fdfdfd')
    all_ticks = pd.concat([
        trades_df['open_ticks_m0'].rename('tick'),
        trades_df['open_ticks_m1'].rename('tick'),
        trades_df['close_ticks_m0'].rename('tick'),
        trades_df['close_ticks_m1'].rename('tick'),
    ])
    tick_counts = all_ticks.value_counts().sort_index()
    bars = ax3b.bar(tick_counts.index, tick_counts.values,
                    color=['#2ecc71','#e67e22','#e74c3c'], alpha=0.85, edgecolor='white', width=0.6)
    for bar, (ti, cnt) in zip(bars, tick_counts.items()):
        pct = cnt / len(all_ticks) * 100
        ax3b.text(bar.get_x() + bar.get_width()/2, cnt+5, f'{pct:.0f}%',
                  ha='center', fontsize=10, fontweight='bold')
    ax3b.set_xticks([1,2,3])
    ax3b.set_xticklabels(['1tick\n(spread≤0.5%)', '2tick\n(0.5-1.5%)', '3tick\n(>1.5%)'], fontsize=9)
    ax3b.set_title(f'流动性惩罚分布  总tick成本={next((r["tick_cost"] for r in summary_rows if r["sigma"]==sigma),0):,.0f}元', fontsize=10, fontweight='bold')
    ax3b.set_ylabel('次数', fontsize=9)
    ax3b.grid(axis='y', alpha=0.25, ls='--')

    # ④ z-score vs PnL
    ax4b = fig2.add_subplot(gs[1,2])
    ax4b.set_facecolor('#fdfdfd')
    for cp, mk in [('C','o'),('P','s')]:
        sub = trades_df[trades_df['call_put']==cp]
        ax4b.scatter(sub['z_at_open'], sub['pnl_net'],
                     c=[C_GREEN if v>0 else C_RED for v in sub['pnl_net']],
                     marker=mk, s=35, alpha=0.65, edgecolors='white', lw=0.3,
                     label=f'{"Call" if cp=="C" else "Put"}')
    if len(trades_df) > 2:
        z_ = np.polyfit(trades_df['z_at_open'], trades_df['pnl_net'], 1)
        xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
        ax4b.plot(xs, np.poly1d(z_)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7)
    ax4b.axhline(0, color='black', lw=0.8)
    ax4b.axvline(sigma,  color='#e67e22', lw=1, ls=':', alpha=0.9)
    ax4b.axvline(-sigma, color='#e67e22', lw=1, ls=':', alpha=0.9)
    ax4b.set_title('开仓 z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
    ax4b.set_xlabel('z-score@open'); ax4b.set_ylabel('净利（元）', fontsize=9)
    ax4b.legend(fontsize=8); ax4b.grid(True, alpha=0.25, ls='--')

    # ⑤ 持仓分布
    ax5b = fig2.add_subplot(gs[2,0])
    ax5b.set_facecolor('#fdfdfd')
    for reason, c, lb in [('force_close',C_RED,'强平'),('signal_revert',C_GREEN,'信号回归')]:
        sub = trades_df[trades_df['close_reason']==reason]['hold_minutes']
        if len(sub):
            ax5b.hist(sub, bins=30, alpha=0.7, color=c,
                      label=f'{lb} (n={len(sub)})', edgecolor='white', lw=0.4)
    ax5b.set_title('持仓分钟数分布', fontsize=11, fontweight='bold')
    ax5b.set_xlabel('持仓分钟数'); ax5b.set_ylabel('笔数', fontsize=9)
    ax5b.legend(fontsize=9); ax5b.grid(axis='y', alpha=0.25, ls='--')

    # ⑥ 资金占用历史（新增）
    ax6b = fig2.add_subplot(gs[2,1])
    ax6b.set_facecolor('#fdfdfd')
    ax6b.fill_between(cap_ts.index, 0, cap_ts.values/1e4, alpha=0.3, color=clr)
    ax6b.plot(cap_ts.index, cap_ts.values/1e4, color=clr, lw=1.2)
    ax6b.axhline(INITIAL_CAPITAL/1e4, color='gray', lw=0.8, ls=':', alpha=0.7, label='总资金上限')
    ax6b.set_title(f'逐日资金占用  峰值={cap_ts.max()/1e4:.0f}万  '
                   f'利用率={cap_ts.max()/INITIAL_CAPITAL*100:.1f}%', fontsize=10, fontweight='bold')
    ax6b.set_ylabel('占用（万元）', fontsize=9)
    ax6b.legend(fontsize=8)
    ax6b.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax6b.tick_params(axis='x', rotation=30)
    ax6b.grid(True, alpha=0.25, ls='--')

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
    ax7b.axvline(0, color='black', lw=0.8)
    for bar, row in zip(bars7, grp.itertuples()):
        ax7b.text(row.sum + (50 if row.sum>=0 else -50),
                  bar.get_y() + bar.get_height()/2,
                  f'{row.sum:+,.0f}元 ({row.count}笔)',
                  va='center', ha='left' if row.sum>=0 else 'right', fontsize=8)
    ax7b.set_title('方向 × 期权类型盈亏', fontsize=11, fontweight='bold')
    ax7b.set_xlabel('总盈亏（元）', fontsize=9)
    ax7b.grid(axis='x', alpha=0.25, ls='--')

    fig2.suptitle(
        f'S2.3 多维度分析  |  σ={sigma}  |  IV Ratio 均值回归  |  '
        f'资金管理 + 流动性惩罚  |  {all_trade_dates[0].year}–{all_trade_dates[-1].year}',
        fontsize=13, fontweight='bold', color=C_DARK, y=0.975,
    )
    out_fig2 = BASE_DIR / f's2.3_analysis_{sigma}sigma.png'
    fig2.savefig(out_fig2, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig2)
    print(f'  → 多维分析图 σ={sigma}：{out_fig2}')

# ── 对比摘要 ───────────────────────────────────────
print('\n' + '='*75)
print(f' S2.3 多σ回测对比摘要  |  初始资金={INITIAL_CAPITAL/1e4:.0f}万  |  保证金折扣={MARGIN_RATIO}')
print('='*75)
print(f"  {'σ':>4}  {'笔数':>6}  {'净利(元)':>12}  {'胜率':>6}  {'Sharpe':>7}  "
      f"{'最大回撤':>10}  {'峰值占用':>10}  {'年化%':>7}  {'tick成本':>10}")
print('-'*75)
for r in summary_rows:
    print(f"  {r['sigma']:>4.1f}σ  {r['n_trades']:>6}  {r['total_pnl']:>11,.0f}  "
          f"{r['win_rate']:>5.1%}  {r['sharpe']:>7.3f}  "
          f"{r['max_dd']:>10,.0f}  {r['max_cap']:>10,.0f}  "
          f"{r['ann_ret']:>6.1f}%  {r['tick_cost']:>10,.0f}")
print('='*75)
print('\n[完成]')
print(f'  交易明细：s2.3_trades_*.csv  |  s2.3_trades_all.csv')
print(f'  资金时序：s2.3_capital_*.csv')
print(f'  图表：s2.3_pnl_curve.png  |  s2.3_analysis_*.png')