"""
S1 Scanner Backtest
===================
策略：MO 期权 ATM 区间（K/S 0.95-1.05）M+1/M+0 IV 比值均值回归日历价差
信号：M+1/M+0 IV 比值偏离滚动均值 ± N×std 时开仓
平仓：比值均值回归（穿越 0 轴），或 M+0 剩余天数 ≤ 5
方向：比值过高（>mean+N×std） → 卖 M+1 买 M+0（short_far）
      比值过低（<mean−N×std） → 买 M+1 卖 M+0（long_far）
假设：等手数，无 delta/vega 对冲，无交易成本，用结算价成交
严格无未来函数：T日信号仅使用 T-1 及之前的滚动均值/标准差
数据：../option_greeks_b76.csv（完整数据库，取 exp_slot 1 & 2）
"""

import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════
#  参数配置
# ══════════════════════════════════════════════════
ROLLING_WIN     = 30      # 滚动窗口（交易日）
ENTRY_SIGMA     = 1.5     # 开仓 z-score 阈值
EXIT_ZSCORE     = 0.3     # 平仓 |z-score| 阈值（回归均值附近）
KS_LO, KS_HI   = 0.95, 1.05  # ATM 区间
MIN_VOLUME_M0   = 1000    # M+0 前日成交量门槛
MIN_T_DAYS_OPEN = 7       # M+0 T_days 最小开仓门槛
FORCE_CLOSE_T   = 5       # M+0 T_days ≤ 此值时强制平仓
CONTRACT_MULT   = 100     # MO 期权合约乘数（元/点）
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_FILE       = os.path.join(BASE_DIR, '..', 'option_greeks_b76.csv')
OUT_TRADES      = os.path.join(BASE_DIR, 's1_trades.csv')
OUT_FIG         = os.path.join(BASE_DIR, 's1_pnl_curve.png')

# ══════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════
print('[1/6] 加载数据...')
df = pd.read_csv(DATA_FILE)
df['trade_date']    = pd.to_datetime(df['trade_date'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
df = df.sort_values(['trade_date','call_put','delivery_date','strike_price']).reset_index(drop=True)

# 只保留 M+0 / M+1（exp_slot 1 & 2）及有效 IV
df = df[df['exp_slot'].isin([1, 2]) & df['iv'].notna() & (df['s_dq_settle'] > 0)].copy()
# 标记前日成交量（避免未来函数：T日只能看T-1的量）
df = df.sort_values(['call_put','delivery_date','strike_price','trade_date'])
df['volume_prev'] = df.groupby(['call_put','delivery_date','strike_price'])['s_dq_volume'].shift(1)
print(f'  有效行数: {len(df):,}  |  日期: {df["trade_date"].min().date()} ~ {df["trade_date"].max().date()}')

# ══════════════════════════════════════════════════
#  2. 构建每日 ATM 配对 (M+0, M+1 同 K 同日)
# ══════════════════════════════════════════════════
print('[2/6] 构建 ATM 配对（K/S 0.95-1.05）...')

m0 = df[df['exp_slot'] == 1][[
    'trade_date','call_put','strike_price','delivery_date',
    'moneyness','s_dq_settle','iv','T_days','volume_prev','index_close'
]].rename(columns={
    'delivery_date':'del_m0','s_dq_settle':'px_m0',
    'iv':'iv_m0','T_days':'t_m0','volume_prev':'vol_prev_m0',
    'moneyness':'mono_m0'
})

m1 = df[df['exp_slot'] == 2][[
    'trade_date','call_put','strike_price','delivery_date',
    's_dq_settle','iv','T_days'
]].rename(columns={
    'delivery_date':'del_m1','s_dq_settle':'px_m1',
    'iv':'iv_m1','T_days':'t_m1'
})

pairs = m0.merge(m1, on=['trade_date','call_put','strike_price'])

# ATM 筛选
pairs = pairs[(pairs['mono_m0'] >= KS_LO) & (pairs['mono_m0'] <= KS_HI)].copy()
pairs['iv_ratio'] = pairs['iv_m1'] / pairs['iv_m0']   # M+1/M+0

# 过滤极端比值
pairs = pairs[pairs['iv_ratio'].between(0.3, 5.0)].copy()
print(f'  ATM 配对行数: {len(pairs):,}  |  K/S [{KS_LO},{KS_HI}]')

# ══════════════════════════════════════════════════
#  3. 每日截面中位 IV 比值（信号序列）
# ══════════════════════════════════════════════════
print('[3/6] 构建日度信号序列（滚动均值回归）...')

# 对每个 (trade_date, call_put) 取中位 IV 比值 —— 横截面聚合
daily_ratio = (
    pairs.groupby(['trade_date','call_put'])
         .agg(iv_ratio_med=('iv_ratio','median'),
              n_pairs=('iv_ratio','count'))
         .reset_index()
)
daily_ratio = daily_ratio.sort_values(['call_put','trade_date'])

# 滚动均值/标准差（shift(1)：T日只能看T-1及之前）
for cp in ['C','P']:
    mask = daily_ratio['call_put'] == cp
    sub  = daily_ratio.loc[mask, 'iv_ratio_med']
    daily_ratio.loc[mask, 'roll_mean'] = (
        sub.shift(1).rolling(ROLLING_WIN, min_periods=10).mean()
    )
    daily_ratio.loc[mask, 'roll_std'] = (
        sub.shift(1).rolling(ROLLING_WIN, min_periods=10).std()
    )

daily_ratio['z_score'] = (
    (daily_ratio['iv_ratio_med'] - daily_ratio['roll_mean'])
    / daily_ratio['roll_std'].replace(0, np.nan)
)

# 剔除滚动期不足的行（无有效统计）
daily_ratio = daily_ratio.dropna(subset=['roll_mean','roll_std','z_score']).copy()

# 日期→信号字典（快速查询）
signal_dict = {}
for _, row in daily_ratio.iterrows():
    signal_dict[(row['trade_date'], row['call_put'])] = {
        'iv_ratio_med': row['iv_ratio_med'],
        'roll_mean':    row['roll_mean'],
        'roll_std':     row['roll_std'],
        'z_score':      row['z_score'],
    }

print(f'  信号日期数: Call {(daily_ratio["call_put"]=="C").sum()}  Put {(daily_ratio["call_put"]=="P").sum()}')
print(f'  Call z-score分布: mean={daily_ratio[daily_ratio["call_put"]=="C"]["z_score"].mean():.3f}  '
      f'std={daily_ratio[daily_ratio["call_put"]=="C"]["z_score"].std():.3f}  '
      f'|z|>{ENTRY_SIGMA} 天数: {(daily_ratio[daily_ratio["call_put"]=="C"]["z_score"].abs()>ENTRY_SIGMA).sum()}')
print(f'  Put  z-score分布: mean={daily_ratio[daily_ratio["call_put"]=="P"]["z_score"].mean():.3f}  '
      f'std={daily_ratio[daily_ratio["call_put"]=="P"]["z_score"].std():.3f}  '
      f'|z|>{ENTRY_SIGMA} 天数: {(daily_ratio[daily_ratio["call_put"]=="P"]["z_score"].abs()>ENTRY_SIGMA).sum()}')

# ══════════════════════════════════════════════════
#  4. 价格查询表（按合约快速取日结算价和T_days）
# ══════════════════════════════════════════════════
# key: (trade_date, call_put, strike_price, delivery_date) -> (settle, T_days)
print('[4/6] 构建价格查询表...')
price_lookup = {}
for row in df[['trade_date','call_put','strike_price','delivery_date',
               's_dq_settle','T_days']].itertuples(index=False):
    price_lookup[(row.trade_date, row.call_put, row.strike_price, row.delivery_date)] = (
        row.s_dq_settle, row.T_days
    )

# 所有交易日
all_dates = sorted(df['trade_date'].unique())
print(f'  总交易日: {len(all_dates)}  |  价格记录: {len(price_lookup):,}')

# ══════════════════════════════════════════════════
#  5. 回测主循环
# ══════════════════════════════════════════════════
print('[5/6] 执行回测...')

# 持仓：key = (cp, K, del_m0, del_m1)
# value = {direction, open_date, open_px_m0, open_px_m1,
#          roll_mean_open, roll_std_open, z_open}
positions = {}
closed_trades = []
daily_pnl_series = {}  # trade_date → realized PnL that day

for today in all_dates:
    day_pnl = 0.0

    # ─ 5-A: 检查已持仓的平仓条件 ─────────────────
    to_close = []
    for pos_key, pos in positions.items():
        cp, K, del_m0, del_m1 = pos_key

        # 取今日 M+0 T_days
        px_m0_today, t_m0_today = price_lookup.get(
            (today, cp, K, del_m0), (None, None))
        px_m1_today, _          = price_lookup.get(
            (today, cp, K, del_m1), (None, None))

        # 无法定价（节假日或合约已退市）→ 跳过（等下一交易日）
        if px_m0_today is None or px_m1_today is None:
            continue

        # 强制平仓：M+0 到期前 ≤ FORCE_CLOSE_T 天
        force_close = (t_m0_today is not None and t_m0_today <= FORCE_CLOSE_T)

        # 信号回归平仓：z-score 回到 ±EXIT_ZSCORE 以内
        sig = signal_dict.get((today, cp))
        signal_close = False
        if sig is not None:
            z_today = sig['z_score']
            if pos['direction'] == 'short_far' and z_today <= EXIT_ZSCORE:
                signal_close = True
            elif pos['direction'] == 'long_far' and z_today >= -EXIT_ZSCORE:
                signal_close = True

        if force_close or signal_close:
            close_reason = 'force_close' if force_close else 'signal_revert'

            # P&L 计算（点数）
            if pos['direction'] == 'short_far':
                pnl_m1 = pos['open_px_m1'] - px_m1_today   # 空 M+1
                pnl_m0 = px_m0_today - pos['open_px_m0']   # 多 M+0
            else:  # long_far
                pnl_m1 = px_m1_today - pos['open_px_m1']   # 多 M+1
                pnl_m0 = pos['open_px_m0'] - px_m0_today   # 空 M+0

            total_pnl_pt  = pnl_m0 + pnl_m1
            total_pnl_cny = total_pnl_pt * CONTRACT_MULT

            closed_trades.append({
                'open_date':      pos['open_date'],
                'close_date':     today,
                'call_put':       cp,
                'K':              K,
                'direction':      pos['direction'],
                'open_px_m0':     pos['open_px_m0'],
                'open_px_m1':     pos['open_px_m1'],
                'close_px_m0':    px_m0_today,
                'close_px_m1':    px_m1_today,
                'pnl_m0_pt':      round(pnl_m0, 4),
                'pnl_m1_pt':      round(pnl_m1, 4),
                'total_pnl_pt':   round(total_pnl_pt, 4),
                'total_pnl_cny':  round(total_pnl_cny, 2),
                'close_reason':   close_reason,
                'z_at_open':      round(pos['z_open'], 4),
                'roll_mean_open': round(pos['roll_mean_open'], 5),
                'roll_std_open':  round(pos['roll_std_open'], 5),
                'threshold_sigma':ENTRY_SIGMA,
                'hold_days':      (today - pos['open_date']).days,
                'del_m0':         str(del_m0.date()),
                'del_m1':         str(del_m1.date()),
            })
            day_pnl += total_pnl_cny
            to_close.append(pos_key)

    for pk in to_close:
        del positions[pk]

    # ─ 5-B: 检查新开仓信号 ────────────────────────
    for cp in ['C', 'P']:
        sig = signal_dict.get((today, cp))
        if sig is None:
            continue

        z = sig['z_score']

        if abs(z) < ENTRY_SIGMA:
            continue  # 信号不足

        direction = 'short_far' if z > ENTRY_SIGMA else 'long_far'

        # 取今日所有 ATM 配对（Call 或 Put）
        day_pairs = pairs[
            (pairs['trade_date'] == today) & (pairs['call_put'] == cp)
        ]

        # 按 K/S 最接近 1.0 排序（取最 ATM 的合约）
        day_pairs = day_pairs.copy()
        day_pairs['atm_dist'] = abs(day_pairs['mono_m0'] - 1.0)
        day_pairs = day_pairs.sort_values('atm_dist')

        for _, pr in day_pairs.iterrows():
            K      = pr['strike_price']
            del_m0 = pr['del_m0']
            del_m1 = pr['del_m1']
            pos_key = (cp, K, del_m0, del_m1)

            # 已有持仓则跳过
            if pos_key in positions:
                continue

            # 前日 M+0 成交量 > 门槛
            if pd.isna(pr['vol_prev_m0']) or pr['vol_prev_m0'] < MIN_VOLUME_M0:
                continue

            # M+0 T_days ≥ 最小开仓天数
            if pr['t_m0'] < MIN_T_DAYS_OPEN:
                continue

            # 开仓
            positions[pos_key] = {
                'direction':       direction,
                'open_date':       today,
                'open_px_m0':      pr['px_m0'],
                'open_px_m1':      pr['px_m1'],
                'roll_mean_open':  sig['roll_mean'],
                'roll_std_open':   sig['roll_std'],
                'z_open':          z,
            }
            # 每个 (call_put, del_m0, del_m1) 组合只取最 ATM 的一个 K
            break

    daily_pnl_series[today] = day_pnl

print(f'  已平仓交易笔数: {len(closed_trades)}  |  期末持仓: {len(positions)}')

# ══════════════════════════════════════════════════
#  6. 统计与输出
# ══════════════════════════════════════════════════
print('[6/6] 统计与输出...')

trades_df = pd.DataFrame(closed_trades)
if trades_df.empty:
    print('  ⚠ 无已平仓交易，请检查参数或数据')
    exit()

# ── 基础统计 ──────────────────────────────────────
total_pnl   = trades_df['total_pnl_cny'].sum()
win_mask    = trades_df['total_pnl_cny'] > 0
win_rate    = win_mask.mean()
avg_win     = trades_df.loc[win_mask, 'total_pnl_cny'].mean()
avg_loss    = trades_df.loc[~win_mask, 'total_pnl_cny'].mean()
profit_factor = (
    trades_df.loc[win_mask,'total_pnl_cny'].sum() /
    abs(trades_df.loc[~win_mask,'total_pnl_cny'].sum())
    if (~win_mask).any() else np.inf
)
avg_hold    = trades_df['hold_days'].mean()

pnl_by_cp   = trades_df.groupby('call_put')['total_pnl_cny'].sum()
pnl_by_dir  = trades_df.groupby('direction')['total_pnl_cny'].sum()
pnl_by_rsn  = trades_df.groupby('close_reason')['total_pnl_cny'].sum()
n_by_rsn    = trades_df.groupby('close_reason')['total_pnl_cny'].count()

# ── 每日 P&L 序列（用于 Sharpe / Drawdown）──────
pnl_ts = (pd.Series(daily_pnl_series)
           .sort_index()
           .reindex(pd.DatetimeIndex(all_dates), fill_value=0.0))
cum_pnl  = pnl_ts.cumsum()
nav      = 1.0 + cum_pnl / max(abs(cum_pnl).max(), 1.0)  # 归一化净值

# Sharpe (daily, annualized, 252 trd days)
daily_ret_arr = pnl_ts[pnl_ts != 0]  # 只用有 PnL 的日
sharpe = (daily_ret_arr.mean() / daily_ret_arr.std() * np.sqrt(252)
          if daily_ret_arr.std() > 0 else 0)

# Max drawdown
roll_max = cum_pnl.cummax()
drawdown = cum_pnl - roll_max
max_dd   = drawdown.min()

# ── 打印摘要 ──────────────────────────────────────
print('\n' + '='*60)
print(' S1 Scanner 回测结果摘要')
print('='*60)
print(f'  策略参数：滚动窗口 {ROLLING_WIN}日，入场阈值 ±{ENTRY_SIGMA}σ，'
      f'出场阈值 |z|≤{EXIT_ZSCORE}，强制平仓 T≤{FORCE_CLOSE_T}')
print(f'  数据区间：{all_dates[0].date()} ~ {all_dates[-1].date()}')
print(f'  总交易笔数：{len(trades_df)}  (Call {(trades_df["call_put"]=="C").sum()}  '
      f'Put {(trades_df["call_put"]=="P").sum()})')
print(f'  总 P&L：{total_pnl:,.0f} 元（×{CONTRACT_MULT}元/点）')
print(f'  胜率：{win_rate:.1%}  |  平均盈利：{avg_win:,.0f}元  |  平均亏损：{avg_loss:,.0f}元')
print(f'  盈亏比（Profit Factor）：{profit_factor:.2f}')
print(f'  平均持仓天数：{avg_hold:.1f}天')
print(f'  Sharpe 比率（年化）：{sharpe:.3f}')
print(f'  最大回撤：{max_dd:,.0f} 元')
print(f'\n  P&L 按方向：')
for d,v in pnl_by_dir.items():
    n = (trades_df['direction']==d).sum()
    print(f'    {d:<12}：{v:>10,.0f} 元  ({n} 笔)')
print(f'\n  P&L 按平仓原因：')
for r,v in pnl_by_rsn.items():
    n = n_by_rsn[r]
    print(f'    {r:<20}：{v:>10,.0f} 元  ({n} 笔)')
print(f'\n  P&L 按 Call/Put：')
for cp,v in pnl_by_cp.items():
    n = (trades_df['call_put']==cp).sum()
    print(f'    {"Call" if cp=="C" else "Put ":<5}：{v:>10,.0f} 元  ({n} 笔)')

# ── 保存交易明细 CSV ──────────────────────────────
col_order = [
    'open_date','close_date','call_put','K','direction',
    'del_m0','del_m1','hold_days','close_reason',
    'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
    'pnl_m0_pt','pnl_m1_pt','total_pnl_pt','total_pnl_cny',
    'z_at_open','roll_mean_open','roll_std_open','threshold_sigma',
]
trades_df[col_order].sort_values('open_date').to_csv(OUT_TRADES, index=False, encoding='utf-8-sig')
print(f'\n  → 交易明细已保存: {OUT_TRADES}')

# ── 生成图表 ──────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 12),
                          gridspec_kw={'height_ratios': [3, 1.2, 1.2]})
fig.suptitle(f'S1 Scanner 回测净值曲线\n'
             f'策略：MO ATM 日历价差 IV 比值均值回归  |  入场阈值 ±{ENTRY_SIGMA}σ（滚动{ROLLING_WIN}日）  |  '
             f'K/S [{KS_LO},{KS_HI}]  |  M+0 前日量>{MIN_VOLUME_M0}手',
             fontsize=11, fontweight='bold', y=1.01)

# -- 净值曲线 --
ax = axes[0]
ax.plot(cum_pnl.index, cum_pnl.values / 1e4, color='#2563eb', lw=1.8, label='累计P&L（万元）')
ax.fill_between(cum_pnl.index, 0, cum_pnl.values / 1e4, alpha=0.08, color='#2563eb')

# 最大回撤着色
dd_end   = drawdown.idxmin()
dd_peak  = cum_pnl[:dd_end].idxmax()
ax.fill_between(cum_pnl[dd_peak:dd_end].index,
                cum_pnl[dd_peak:dd_end].values / 1e4,
                roll_max[dd_peak:dd_end].values / 1e4,
                alpha=0.25, color='#dc2626', label=f'最大回撤 {max_dd/1e4:.1f}万元')

# 标注事件（来自 put_backwardation_events）
events = {
    '2022-09-15': '美联储\n加息恐慌',
    '2023-09-07': '碧桂园\n外资大逃离',
    '2024-02-05': '量化地震',
    '2024-09-30': '924\n政策刺激',
}
for dt_str, label in events.items():
    dt = pd.Timestamp(dt_str)
    if cum_pnl.index.min() <= dt <= cum_pnl.index.max():
        val = cum_pnl.get(dt, 0) / 1e4
        ax.axvline(dt, color='#f59e0b', lw=1, ls=':', alpha=0.7)
        ax.text(dt, val, f' {label}', fontsize=7, color='#92400e', va='bottom')

ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax.set_ylabel('累计 P&L（万元）', fontsize=10)
ax.set_title('(a) 累计 P&L 曲线', fontsize=10)
ax.legend(fontsize=9); ax.set_facecolor('#f9fafb')
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
ax.tick_params(axis='x', rotation=30)

# -- 每月 P&L 柱状图 --
ax2 = axes[1]
monthly_pnl = pnl_ts.resample('ME').sum() / 1e4
colors_m = ['#16a34a' if v >= 0 else '#dc2626' for v in monthly_pnl.values]
ax2.bar(monthly_pnl.index, monthly_pnl.values, width=20,
        color=colors_m, alpha=0.8, edgecolor='white', lw=0.5)
ax2.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax2.set_ylabel('月度 P&L（万元）', fontsize=9)
ax2.set_title('(b) 月度 P&L', fontsize=10)
ax2.set_facecolor('#f9fafb')
ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
ax2.tick_params(axis='x', rotation=30)

# -- IV 比值信号序列（Call, Put 各一条）--
ax3 = axes[2]
for cp, c, ls in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = daily_ratio[daily_ratio['call_put'] == cp].sort_values('trade_date')
    if sub.empty:
        continue
    ax3.plot(sub['trade_date'], sub['iv_ratio_med'],
             color=c, lw=0.9, ls=ls, alpha=0.8, label=f'{("Call" if cp=="C" else "Put")} IV比值中位数（M+1/M+0）')
    ax3.plot(sub['trade_date'], sub['roll_mean'],
             color=c, lw=1.5, ls=':', alpha=0.5)
    ax3.fill_between(sub['trade_date'],
                     sub['roll_mean'] - ENTRY_SIGMA * sub['roll_std'],
                     sub['roll_mean'] + ENTRY_SIGMA * sub['roll_std'],
                     alpha=0.06, color=c)

ax3.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax3.set_ylabel(f'IV 比值（M+1/M+0）', fontsize=9)
ax3.set_title(f'(c) 信号序列（虚线=滚动均值，带状={ENTRY_SIGMA}σ区间）', fontsize=10)
ax3.legend(fontsize=8); ax3.set_facecolor('#f9fafb')
ax3.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
ax3.tick_params(axis='x', rotation=30)

# 在信号图上标注开仓点
open_dates_short = trades_df[trades_df['direction']=='short_far']['open_date']
open_dates_long  = trades_df[trades_df['direction']=='long_far']['open_date']
for dt in pd.DatetimeIndex(open_dates_short):
    ax3.axvline(dt, color='#dc2626', lw=0.4, alpha=0.25)
for dt in pd.DatetimeIndex(open_dates_long):
    ax3.axvline(dt, color='#16a34a', lw=0.4, alpha=0.25)

plt.tight_layout()
fig.savefig(OUT_FIG, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'  → P&L 净值曲线已保存: {OUT_FIG}')

# ── 补充：分年度绩效 ──────────────────────────────
print('\n  分年度绩效：')
trades_df['close_year'] = trades_df['close_date'].dt.year
yr_perf = trades_df.groupby('close_year').agg(
    n_trades=('total_pnl_cny','count'),
    total_pnl=('total_pnl_cny','sum'),
    win_rate=('total_pnl_cny', lambda x: (x>0).mean()),
    avg_pnl=('total_pnl_cny','mean')
)
print(yr_perf.to_string())

print('\n[完成]')
print(f'  输出: {OUT_TRADES}  |  {OUT_FIG}')
