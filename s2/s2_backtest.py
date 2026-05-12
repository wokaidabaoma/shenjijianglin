"""
S2 Scanner Backtest
===================
策略：MO 期权 ATM 区间（K/S 0.95-1.05）M+1/M+0 IV 比值均值回归日历价差
信号：M+1/M+0 IV 比值偏离滚动均值 ± 1.0σ 时开仓（vs S1的1.5σ）
平仓：信号回归（|z| ≤ EXIT_ZSCORE），或持到 M+0 交割日强平
方向：比值过高（>mean+σ） → 卖 M+1 买 M+0（short_far）
      比值过低（<mean−σ） → 买 M+1 卖 M+0（long_far）
S2 vs S1 核心差异：
  ① 开仓阈值更低：1.0σ（S1=1.5σ），信号更频繁
  ② 无最小T天数限制（S1不可在T<7天开仓）
  ③ 强平触发：M+0交割日（S1是T≤5天强平）
假设：等手数，无 delta/vega 对冲，无交易成本，用结算价成交
严格无未来函数：T日信号仅使用 T-1 及之前的滚动均值/标准差
数据：../option_greeks_b76.csv（完整数据库，取 exp_slot 1 & 2）
"""

import os, sys, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
warnings.filterwarnings('ignore')

# ── 中文字体 ────────────────────────────────────────────────────
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════
#  参数配置
# ══════════════════════════════════════════════════
ROLLING_WIN     = 30       # 滚动窗口（交易日）
ENTRY_SIGMA     = 1.0      # 开仓 z-score 阈值（S2 = 1.0，S1 = 1.5）
EXIT_ZSCORE     = 0.3      # 平仓 |z-score| 阈值（回归均值附近）
KS_LO, KS_HI   = 0.95, 1.05  # ATM 区间
MIN_VOLUME_M0   = 1000     # M+0 前日成交量门槛
# S2：无 MIN_T_DAYS_OPEN 限制，无 FORCE_CLOSE_T 限制
# 强平：M+0 交割日（del_m0 == today）
CONTRACT_MULT   = 100      # MO 期权合约乘数（元/点）

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, '..', 'option_greeks_b76.csv')
OUT_TRADES = os.path.join(BASE_DIR, 's2_trades.csv')
OUT_FIG    = os.path.join(BASE_DIR, 's2_pnl_curve.png')
OUT_MULTI  = os.path.join(BASE_DIR, 's2_pnl_multi.png')

# ══════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════
print('[1/6] 加载数据...')
df = pd.read_csv(DATA_FILE)
df['trade_date']    = pd.to_datetime(df['trade_date'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
df = df.sort_values(['trade_date','call_put','delivery_date','strike_price']).reset_index(drop=True)

df = df[df['exp_slot'].isin([1, 2]) & df['iv'].notna() & (df['s_dq_settle'] > 0)].copy()
df = df.sort_values(['call_put','delivery_date','strike_price','trade_date'])
df['volume_prev'] = df.groupby(['call_put','delivery_date','strike_price'])['s_dq_volume'].shift(1)
print(f'  有效行数: {len(df):,}  |  日期: {df["trade_date"].min().date()} ~ {df["trade_date"].max().date()}')

# ══════════════════════════════════════════════════
#  2. 构建每日 ATM 配对（M+0, M+1 同K同日）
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
pairs = pairs[(pairs['mono_m0'] >= KS_LO) & (pairs['mono_m0'] <= KS_HI)].copy()
pairs['iv_ratio'] = pairs['iv_m1'] / pairs['iv_m0']
pairs = pairs[pairs['iv_ratio'].between(0.3, 5.0)].copy()
print(f'  ATM 配对行数: {len(pairs):,}')

# ══════════════════════════════════════════════════
#  3. 每日截面中位 IV 比值（信号序列）
# ══════════════════════════════════════════════════
print('[3/6] 构建日度信号序列（滚动均值回归）...')

daily_ratio = (
    pairs.groupby(['trade_date','call_put'])
         .agg(iv_ratio_med=('iv_ratio','median'),
              n_pairs=('iv_ratio','count'))
         .reset_index()
)
daily_ratio = daily_ratio.sort_values(['call_put','trade_date'])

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
daily_ratio = daily_ratio.dropna(subset=['roll_mean','roll_std','z_score']).copy()

signal_dict = {}
for _, row in daily_ratio.iterrows():
    signal_dict[(row['trade_date'], row['call_put'])] = {
        'iv_ratio_med': row['iv_ratio_med'],
        'roll_mean':    row['roll_mean'],
        'roll_std':     row['roll_std'],
        'z_score':      row['z_score'],
    }

print(f'  信号日期数: Call {(daily_ratio["call_put"]=="C").sum()}  Put {(daily_ratio["call_put"]=="P").sum()}')
for cp in ['C','P']:
    sub = daily_ratio[daily_ratio['call_put']==cp]['z_score']
    print(f'  {"Call" if cp=="C" else "Put "} z-score: mean={sub.mean():.3f} std={sub.std():.3f} '
          f'|z|>{ENTRY_SIGMA}天: {(sub.abs()>ENTRY_SIGMA).sum()}')

# ══════════════════════════════════════════════════
#  4. 价格查询表
# ══════════════════════════════════════════════════
print('[4/6] 构建价格查询表...')
price_lookup = {}
for row in df[['trade_date','call_put','strike_price','delivery_date',
               's_dq_settle','T_days']].itertuples(index=False):
    price_lookup[(row.trade_date, row.call_put, row.strike_price, row.delivery_date)] = (
        row.s_dq_settle, row.T_days
    )

all_dates = sorted(df['trade_date'].unique())
print(f'  总交易日: {len(all_dates)}  |  价格记录: {len(price_lookup):,}')

# ══════════════════════════════════════════════════
#  5. 回测主循环
# ══════════════════════════════════════════════════
print('[5/6] 执行回测...')

positions    = {}
closed_trades = []
daily_pnl_series = {}

for today in all_dates:
    day_pnl = 0.0

    # ─ 5-A：检查已持仓的平仓条件 ─────────────────
    to_close = []
    for pos_key, pos in positions.items():
        cp, K, del_m0, del_m1 = pos_key

        px_m0_today, t_m0_today = price_lookup.get((today, cp, K, del_m0), (None, None))
        px_m1_today, _          = price_lookup.get((today, cp, K, del_m1), (None, None))

        if px_m0_today is None or px_m1_today is None:
            # M+0 合约已到期找不到价格 → 用最后已知价格（跳过）
            # 如果 today >= del_m0 则以交割日价格强平（已在前一日处理）
            if today >= del_m0:
                # 合约已过交割日，用0价格清仓（理论上不应出现）
                to_close.append(pos_key)
            continue

        # S2 强平：M+0 交割日当天
        force_close = (today == del_m0)

        # 信号回归平仓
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

            if pos['direction'] == 'short_far':
                pnl_m1 = pos['open_px_m1'] - px_m1_today
                pnl_m0 = px_m0_today - pos['open_px_m0']
            else:
                pnl_m1 = px_m1_today - pos['open_px_m1']
                pnl_m0 = pos['open_px_m0'] - px_m0_today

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
                'threshold_sigma': ENTRY_SIGMA,
                'hold_days':      (today - pos['open_date']).days,
                'del_m0':         str(del_m0.date()),
                'del_m1':         str(del_m1.date()),
                't_m0_at_open':   pos.get('t_m0_at_open', np.nan),
            })
            day_pnl += total_pnl_cny
            to_close.append(pos_key)

    for pk in to_close:
        del positions[pk]

    # ─ 5-B：检查新开仓信号 ────────────────────────
    for cp in ['C', 'P']:
        sig = signal_dict.get((today, cp))
        if sig is None:
            continue

        z = sig['z_score']
        if abs(z) < ENTRY_SIGMA:
            continue

        direction = 'short_far' if z > ENTRY_SIGMA else 'long_far'

        day_pairs = pairs[
            (pairs['trade_date'] == today) & (pairs['call_put'] == cp)
        ].copy()

        day_pairs['atm_dist'] = abs(day_pairs['mono_m0'] - 1.0)
        day_pairs = day_pairs.sort_values('atm_dist')

        for _, pr in day_pairs.iterrows():
            K      = pr['strike_price']
            del_m0 = pr['del_m0']
            del_m1 = pr['del_m1']
            pos_key = (cp, K, del_m0, del_m1)

            if pos_key in positions:
                continue

            # M+0 前日成交量门槛
            if pd.isna(pr['vol_prev_m0']) or pr['vol_prev_m0'] < MIN_VOLUME_M0:
                continue

            # S2：无 MIN_T_DAYS_OPEN 限制
            # 但不在交割日当天开仓（开了就马上强平）
            if today == del_m0:
                continue

            positions[pos_key] = {
                'direction':       direction,
                'open_date':       today,
                'open_px_m0':      pr['px_m0'],
                'open_px_m1':      pr['px_m1'],
                'roll_mean_open':  sig['roll_mean'],
                'roll_std_open':   sig['roll_std'],
                'z_open':          z,
                't_m0_at_open':    pr['t_m0'],
            }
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
    sys.exit()

total_pnl    = trades_df['total_pnl_cny'].sum()
win_mask     = trades_df['total_pnl_cny'] > 0
win_rate     = win_mask.mean()
avg_win      = trades_df.loc[win_mask,  'total_pnl_cny'].mean()
avg_loss     = trades_df.loc[~win_mask, 'total_pnl_cny'].mean()
profit_factor = (
    trades_df.loc[win_mask,'total_pnl_cny'].sum() /
    abs(trades_df.loc[~win_mask,'total_pnl_cny'].sum())
    if (~win_mask).any() else np.inf
)
avg_hold     = trades_df['hold_days'].mean()
pnl_by_cp    = trades_df.groupby('call_put')['total_pnl_cny'].sum()
pnl_by_dir   = trades_df.groupby('direction')['total_pnl_cny'].sum()
pnl_by_rsn   = trades_df.groupby('close_reason')['total_pnl_cny'].sum()
n_by_rsn     = trades_df.groupby('close_reason')['total_pnl_cny'].count()

pnl_ts  = (pd.Series(daily_pnl_series)
            .sort_index()
            .reindex(pd.DatetimeIndex(all_dates), fill_value=0.0))
cum_pnl = pnl_ts.cumsum()

daily_ret_arr = pnl_ts[pnl_ts != 0]
sharpe = (daily_ret_arr.mean() / daily_ret_arr.std() * np.sqrt(252)
          if daily_ret_arr.std() > 0 else 0)

roll_max = cum_pnl.cummax()
drawdown = cum_pnl - roll_max
max_dd   = drawdown.min()

# ── 打印摘要 ──────────────────────────────────────
print('\n' + '='*60)
print(' S2 Scanner 回测结果摘要')
print('='*60)
print(f'  策略参数：滚动窗口 {ROLLING_WIN}日，入场阈值 ±{ENTRY_SIGMA}σ，'
      f'出场阈值 |z|≤{EXIT_ZSCORE}，强平=交割日')
print(f'  数据区间：{all_dates[0].date()} ~ {all_dates[-1].date()}')
print(f'  总交易笔数：{len(trades_df)}  '
      f'(Call {(trades_df["call_put"]=="C").sum()}  Put {(trades_df["call_put"]=="P").sum()})')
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

# ── 保存交易明细 ──────────────────────────────────
col_order = [
    'open_date','close_date','call_put','K','direction',
    'del_m0','del_m1','hold_days','close_reason','t_m0_at_open',
    'open_px_m0','open_px_m1','close_px_m0','close_px_m1',
    'pnl_m0_pt','pnl_m1_pt','total_pnl_pt','total_pnl_cny',
    'z_at_open','roll_mean_open','roll_std_open','threshold_sigma',
]
trades_df[col_order].sort_values('open_date').to_csv(OUT_TRADES, index=False, encoding='utf-8-sig')
print(f'\n  → 交易明细已保存: {OUT_TRADES}')

# ── 分年度绩效 ────────────────────────────────────
print('\n  分年度绩效：')
trades_df['year'] = pd.to_datetime(trades_df['close_date']).dt.year
yr_perf = trades_df.groupby('year').agg(
    n_trades=('total_pnl_cny','count'),
    total_pnl=('total_pnl_cny','sum'),
    win_rate=('total_pnl_cny', lambda x: (x>0).mean()),
).reset_index()
for _, row in yr_perf.iterrows():
    fc = len(trades_df[(trades_df['year']==row['year']) & (trades_df['close_reason']=='force_close')])
    sr = len(trades_df[(trades_df['year']==row['year']) & (trades_df['close_reason']=='signal_revert')])
    print(f'  {int(row["year"])}: 共{int(row["n_trades"]):3d}笔 | '
          f'总PnL {row["total_pnl"]:>10,.0f}元 | '
          f'胜率{row["win_rate"]:.0%} | '
          f'强平{fc}笔/信号回归{sr}笔')

# ══════════════════════════════════════════════════
#  7. 净值曲线图（3面板）
# ══════════════════════════════════════════════════
import matplotlib.dates as mdates

fig, axes = plt.subplots(3, 1, figsize=(14, 12),
                          gridspec_kw={'height_ratios': [3, 1.2, 1.2]})
fig.suptitle(f'S2 Scanner 回测净值曲线\n'
             f'策略：MO ATM 日历价差 IV 比值均值回归  |  '
             f'入场阈值 ±{ENTRY_SIGMA}σ（滚动{ROLLING_WIN}日）  |  '
             f'K/S [{KS_LO},{KS_HI}]  |  强平=交割日',
             fontsize=11, fontweight='bold', y=1.01)

# -- 净值曲线 --
ax = axes[0]
ax.plot(cum_pnl.index, cum_pnl.values / 1e4, color='#2563eb', lw=1.8, label='累计P&L（万元）')
ax.fill_between(cum_pnl.index, 0, cum_pnl.values / 1e4, alpha=0.08, color='#2563eb')

dd_end  = drawdown.idxmin()
dd_peak = cum_pnl[:dd_end].idxmax()
ax.fill_between(cum_pnl[dd_peak:dd_end].index,
                cum_pnl[dd_peak:dd_end].values / 1e4,
                roll_max[dd_peak:dd_end].values / 1e4,
                alpha=0.25, color='#dc2626', label=f'最大回撤 {max_dd/1e4:.2f}万元')

events = {
    '2022-09-15': '美联储加息恐慌',
    '2023-09-07': '碧桂园外资大逃离',
    '2024-02-05': '量化地震',
    '2024-09-30': '924政策刺激',
}
for dt_str, label in events.items():
    dt = pd.Timestamp(dt_str)
    if cum_pnl.index.min() <= dt <= cum_pnl.index.max():
        val = cum_pnl.get(dt, 0) / 1e4
        ax.axvline(dt, color='#f59e0b', lw=1, ls=':', alpha=0.7)
        ax.text(dt, val + 0.02, f' {label}', fontsize=7, color='#92400e')

ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
ax.set_ylabel('累计 P&L（万元）', fontsize=10)
ax.set_title('(a) 累计 P&L 曲线', fontsize=10)
ax.legend(fontsize=9)
ax.set_facecolor('#f9fafb')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.tick_params(axis='x', rotation=30)

# -- 月度 P&L --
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

# -- IV 比值信号序列 --
ax3 = axes[2]
for cp, c, ls in [('C','#2563eb','-'), ('P','#dc2626','--')]:
    sub = daily_ratio[daily_ratio['call_put'] == cp].sort_values('trade_date')
    if sub.empty: continue
    ax3.plot(sub['trade_date'], sub['iv_ratio_med'],
             color=c, lw=0.9, ls=ls, alpha=0.8,
             label=f'{"Call" if cp=="C" else "Put"} IV比值中位数（M+1/M+0）')
    ax3.plot(sub['trade_date'], sub['roll_mean'],
             color=c, lw=1.5, ls=':', alpha=0.5)
    ax3.fill_between(sub['trade_date'],
                     sub['roll_mean'] - ENTRY_SIGMA * sub['roll_std'],
                     sub['roll_mean'] + ENTRY_SIGMA * sub['roll_std'],
                     alpha=0.06, color=c)

ax3.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.4)
ax3.set_ylabel('IV 比值（M+1/M+0）', fontsize=9)
ax3.set_title(f'(c) 信号序列（虚线=滚动均值，带状={ENTRY_SIGMA}σ区间）', fontsize=10)
ax3.legend(fontsize=8)
ax3.set_facecolor('#f9fafb')
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax3.tick_params(axis='x', rotation=30)

for dt in pd.DatetimeIndex(trades_df[trades_df['direction']=='short_far']['open_date']):
    ax3.axvline(dt, color='#dc2626', lw=0.4, alpha=0.2)
for dt in pd.DatetimeIndex(trades_df[trades_df['direction']=='long_far']['open_date']):
    ax3.axvline(dt, color='#16a34a', lw=0.4, alpha=0.2)

plt.tight_layout()
fig.savefig(OUT_FIG, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'  → 净值曲线已保存: {OUT_FIG}')

# ══════════════════════════════════════════════════
#  8. 多角度可视化（7面板，同 S1 风格）
# ══════════════════════════════════════════════════
C_GREEN  = '#2ecc71'; C_RED    = '#e74c3c'
C_BLUE   = '#2980b9'; C_ORANGE = '#e67e22'
C_GRAY   = '#95a5a6'; C_DARK   = '#2c3e50'

trades_df = trades_df.sort_values('close_date').reset_index(drop=True)
trades_df['cum_pnl']   = trades_df['total_pnl_cny'].cumsum()
trades_df['trade_no']  = range(1, len(trades_df)+1)
trades_df['month']     = pd.to_datetime(trades_df['open_date']).dt.to_period('M')

fig2 = plt.figure(figsize=(22, 18))
fig2.patch.set_facecolor('#f8f9fa')
gs = gridspec.GridSpec(3, 3, figure=fig2,
                       hspace=0.42, wspace=0.38,
                       left=0.06, right=0.97, top=0.93, bottom=0.05)

# ① 累积净值曲线
ax1 = fig2.add_subplot(gs[0, :])
ax1.set_facecolor('#fdfdfd')
ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                 where=trades_df['cum_pnl'] >= 0, alpha=0.25, color=C_GREEN)
ax1.fill_between(trades_df['trade_no'], trades_df['cum_pnl'], 0,
                 where=trades_df['cum_pnl'] < 0,  alpha=0.25, color=C_RED)
ax1.plot(trades_df['trade_no'], trades_df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)

for _, row in trades_df.iterrows():
    color  = C_GREEN if row['total_pnl_cny'] > 0 else C_RED
    marker = 'o' if row['close_reason'] == 'signal_revert' else '^'
    ax1.scatter(row['trade_no'], row['cum_pnl'],
                color=color, marker=marker, s=50, zorder=6, alpha=0.8)

trades_df['year'] = pd.to_datetime(trades_df['open_date']).dt.year
for yr in [2023, 2024, 2025]:
    idx = trades_df[trades_df['year'] == yr].index
    if len(idx):
        x = trades_df.loc[idx[0], 'trade_no']
        ax1.axvline(x, color=C_GRAY, ls=':', lw=1.2, alpha=0.7)

for yr in sorted(trades_df['year'].unique()):
    sub = trades_df[trades_df['year'] == yr]
    total = sub['total_pnl_cny'].sum()
    last_x = sub['trade_no'].iloc[-1]
    last_c = sub['cum_pnl'].iloc[-1]
    color  = C_GREEN if total >= 0 else C_RED
    ax1.annotate(f'{yr}\n{total:+,.0f}元\n({len(sub)}笔)',
                 xy=(last_x, last_c), xytext=(last_x+1, last_c+400),
                 fontsize=8, color=color, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color, lw=0.8))

legend_p = [
    mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈利'),
    mpatches.Patch(color=C_RED,   alpha=0.7, label='亏损'),
    plt.scatter([], [], marker='o', color=C_GRAY, s=45, label='信号回归平仓'),
    plt.scatter([], [], marker='^', color=C_GRAY, s=45, label='交割日强平'),
]
ax1.legend(handles=legend_p, loc='upper left', fontsize=9, framealpha=0.8)
ax1.set_title('S2策略累积净值曲线（按交易笔序）', fontsize=13, fontweight='bold', pad=8)
ax1.set_xlabel('交易笔序号', fontsize=10)
ax1.set_ylabel('累积盈亏（元）', fontsize=10)
ax1.set_xlim(0.5, len(trades_df)+1)
ax1.grid(True, alpha=0.3, ls='--')

# ② 月度PnL
ax2 = fig2.add_subplot(gs[1, 0])
ax2.set_facecolor('#fdfdfd')
monthly = trades_df.groupby('month')['total_pnl_cny'].sum().reset_index()
monthly['month_str'] = monthly['month'].astype(str)
colors_bar = [C_GREEN if v >= 0 else C_RED for v in monthly['total_pnl_cny']]
ax2.bar(range(len(monthly)), monthly['total_pnl_cny'], color=colors_bar, alpha=0.8, width=0.7)
ax2.axhline(0, color='black', lw=0.8)
ax2.set_xticks(range(len(monthly)))
ax2.set_xticklabels(monthly['month_str'], rotation=70, fontsize=7)
ax2.set_title('月度盈亏汇总', fontsize=11, fontweight='bold')
ax2.set_ylabel('盈亏（元）', fontsize=9)
ax2.grid(axis='y', alpha=0.3, ls='--')

# ③ 亏损来源：平仓原因 × CP
ax3 = fig2.add_subplot(gs[1, 1])
ax3.set_facecolor('#fdfdfd')
pivot = trades_df.groupby(['close_reason','call_put'])['total_pnl_cny'].sum().unstack(fill_value=0)
pivot.index = ['交割日强平' if i == 'force_close' else '信号回归' for i in pivot.index]
for col in ['C','P']:
    if col not in pivot.columns: pivot[col] = 0
x = np.arange(len(pivot)); w = 0.35
b1 = ax3.bar(x-w/2, pivot['C'], w, label='认购(Call)',
             color=[C_GREEN if v>=0 else C_RED   for v in pivot['C']], alpha=0.85)
b2 = ax3.bar(x+w/2, pivot['P'], w, label='认沽(Put)',
             color=[C_BLUE  if v>=0 else C_ORANGE for v in pivot['P']], alpha=0.85)
ax3.axhline(0, color='black', lw=0.8)
ax3.set_xticks(x); ax3.set_xticklabels(pivot.index, fontsize=9)
ax3.set_title('亏损来源：平仓原因 × 期权类型', fontsize=11, fontweight='bold')
ax3.set_ylabel('总盈亏（元）', fontsize=9)
ax3.legend(fontsize=9)
ax3.grid(axis='y', alpha=0.3, ls='--')
for bg in [b1, b2]:
    for bar in bg:
        h = bar.get_height()
        if abs(h) > 50:
            ax3.text(bar.get_x()+bar.get_width()/2, h+(80 if h>=0 else -250),
                     f'{h:+.0f}', ha='center', fontsize=8, fontweight='bold')

# ④ z-score vs 单笔PnL散点
ax4 = fig2.add_subplot(gs[1, 2])
ax4.set_facecolor('#fdfdfd')
for cp, mk, lb in [('C','o','认购Call'), ('P','s','认沽Put')]:
    sub = trades_df[trades_df['call_put']==cp]
    sc  = [C_GREEN if v > 0 else C_RED for v in sub['total_pnl_cny']]
    ax4.scatter(sub['z_at_open'], sub['total_pnl_cny'],
                c=sc, marker=mk, s=55, alpha=0.75, label=lb,
                edgecolors='white', lw=0.4)
z_ = np.polyfit(trades_df['z_at_open'], trades_df['total_pnl_cny'], 1)
xs = np.linspace(trades_df['z_at_open'].min(), trades_df['z_at_open'].max(), 100)
ax4.plot(xs, np.poly1d(z_)(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7, label='趋势线')
ax4.axhline(0, color='black', lw=0.8)
ax4.axvline(ENTRY_SIGMA,  color=C_ORANGE, lw=1, ls=':', alpha=0.8, label=f'开仓阈值 ±{ENTRY_SIGMA}σ')
ax4.axvline(-ENTRY_SIGMA, color=C_ORANGE, lw=1, ls=':', alpha=0.8)
ax4.set_title('开仓z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
ax4.set_xlabel('开仓时z-score', fontsize=9)
ax4.set_ylabel('单笔盈亏（元）', fontsize=9)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3, ls='--')

# ⑤ 持仓天数分布
ax5 = fig2.add_subplot(gs[2, 0])
ax5.set_facecolor('#fdfdfd')
for reason, color, label in [
    ('force_close',   C_RED,   '交割日强平'),
    ('signal_revert', C_GREEN, '信号回归'),
]:
    sub = trades_df[trades_df['close_reason']==reason]['hold_days']
    if len(sub) == 0: continue
    max_h = int(sub.max())
    ax5.hist(sub, bins=range(1, max_h+2), alpha=0.7, color=color,
             label=f'{label} (n={len(sub)})', edgecolor='white', lw=0.5)
ax5.set_title('持仓天数分布（按平仓原因）', fontsize=11, fontweight='bold')
ax5.set_xlabel('持仓天数', fontsize=9)
ax5.set_ylabel('笔数', fontsize=9)
ax5.legend(fontsize=9)
ax5.grid(axis='y', alpha=0.3, ls='--')

# ⑥ 单腿PnL贡献分解
ax6 = fig2.add_subplot(gs[2, 1])
ax6.set_facecolor('#fdfdfd')
pm0w = trades_df[trades_df['pnl_m0_pt']>=0]['pnl_m0_pt'].sum()*100
pm0l = trades_df[trades_df['pnl_m0_pt']<0]['pnl_m0_pt'].sum()*100
pm1w = trades_df[trades_df['pnl_m1_pt']>=0]['pnl_m1_pt'].sum()*100
pm1l = trades_df[trades_df['pnl_m1_pt']<0]['pnl_m1_pt'].sum()*100
cats = ['M+0盈利腿','M+0亏损腿','M+1盈利腿','M+1亏损腿']
vals = [pm0w, pm0l, pm1w, pm1l]
cols = [C_GREEN, C_RED, C_BLUE, C_ORANGE]
bars6 = ax6.bar(cats, vals, color=cols, alpha=0.85, edgecolor='white', lw=0.8)
ax6.axhline(0, color='black', lw=0.8)
for bar, val in zip(bars6, vals):
    ax6.text(bar.get_x()+bar.get_width()/2,
             val+(150 if val>=0 else -350),
             f'{val:+,.0f}', ha='center', fontsize=9, fontweight='bold', color=C_DARK)
ax6.set_title('单腿PnL贡献分解（M+0 vs M+1）', fontsize=11, fontweight='bold')
ax6.set_ylabel('总盈亏（元）', fontsize=9)
ax6.set_xticklabels(cats, fontsize=8.5)
ax6.grid(axis='y', alpha=0.3, ls='--')

# ⑦ 方向 × CP归因（横柱）
ax7 = fig2.add_subplot(gs[2, 2])
ax7.set_facecolor('#fdfdfd')
grp = trades_df.groupby(['direction','call_put'])['total_pnl_cny'].agg(['sum','count']).reset_index()
grp['label'] = grp['direction'].map({'short_far':'卖远/买近','long_far':'买远/卖近'}) + '\n' + grp['call_put'].map({'C':'Call','P':'Put'})
cols_g = [C_GREEN if v>=0 else C_RED for v in grp['sum']]
bars7  = ax7.barh(grp['label'], grp['sum'], color=cols_g, alpha=0.85, edgecolor='white')
ax7.axvline(0, color='black', lw=0.8)
for bar, row in zip(bars7, grp.itertuples()):
    ax7.text(row.sum+(80 if row.sum>=0 else -80),
             bar.get_y()+bar.get_height()/2,
             f'{row.sum:+,.0f}元 ({row.count}笔)',
             va='center', ha='left' if row.sum>=0 else 'right',
             fontsize=8.5, fontweight='bold')
ax7.set_title('方向 × 期权类型盈亏归因', fontsize=11, fontweight='bold')
ax7.set_xlabel('总盈亏（元）', fontsize=9)
ax7.grid(axis='x', alpha=0.3, ls='--')

fig2.suptitle(f'S2策略回测多维度分析\n（IV期限结构均值回归 | 日历价差 | 阈值1.0σ | 强平=交割日 | 2022-2025）',
              fontsize=15, fontweight='bold', color=C_DARK, y=0.975)

fig2.savefig(OUT_MULTI, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
plt.close(fig2)
print(f'  → 多角度分析图已保存: {OUT_MULTI}')

print('\n[完成]')
print(f'  输出: {OUT_TRADES}  |  {OUT_FIG}  |  {OUT_MULTI}')
