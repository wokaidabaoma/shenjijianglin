"""
S1策略回测结果多角度可视化
- 使用STHeiti中文字体
- 多维度分析收益和亏损来源
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ── 中文字体设置 ──────────────────────────────────────────────
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# ── 加载数据 ──────────────────────────────────────────────────
df = pd.read_csv('/Users/anniecao/Desktop/各种离谱策略/mo-data/s1/s1_trades.csv', parse_dates=['open_date','close_date'])
df['year'] = df['open_date'].dt.year
df['month'] = df['open_date'].dt.to_period('M')
df['open_month_num'] = df['open_date'].dt.month
df['pnl_sign'] = df['total_pnl_cny'].apply(lambda x: '盈利' if x > 0 else '亏损')

# 按时间排序，计算累积PnL
df = df.sort_values('close_date').reset_index(drop=True)
df['cum_pnl'] = df['total_pnl_cny'].cumsum()
df['trade_no'] = range(1, len(df)+1)

# ── 颜色定义 ──────────────────────────────────────────────────
C_GREEN  = '#2ecc71'
C_RED    = '#e74c3c'
C_BLUE   = '#2980b9'
C_ORANGE = '#e67e22'
C_PURPLE = '#8e44ad'
C_GRAY   = '#95a5a6'
C_DARK   = '#2c3e50'

# ── 开始绘图：3×3布局 ─────────────────────────────────────────
fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#f8f9fa')
gs = gridspec.GridSpec(3, 3, figure=fig,
                       hspace=0.42, wspace=0.38,
                       left=0.06, right=0.97, top=0.93, bottom=0.05)

# ═══════════════════════════════════════════════════════════════
# 图1 (1×3宽)：累积净值曲线 + 区分盈亏笔
# ═══════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor('#fdfdfd')

# 填充盈亏区域
ax1.fill_between(df['trade_no'], df['cum_pnl'], 0,
                 where=df['cum_pnl'] >= 0, alpha=0.25, color=C_GREEN, label='')
ax1.fill_between(df['trade_no'], df['cum_pnl'], 0,
                 where=df['cum_pnl'] < 0,  alpha=0.25, color=C_RED,   label='')
ax1.plot(df['trade_no'], df['cum_pnl'], color=C_DARK, lw=2, zorder=5)
ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)

# 标注每笔交易（颜色=盈亏，形状=平仓原因）
for _, row in df.iterrows():
    color = C_GREEN if row['total_pnl_cny'] > 0 else C_RED
    marker = 'o' if row['close_reason'] == 'signal_revert' else '^'
    ax1.scatter(row['trade_no'], row['cum_pnl'],
                color=color, marker=marker, s=60, zorder=6, alpha=0.85)

# 年份分隔线
for yr in [2023, 2024, 2025]:
    idx = df[df['year'] == yr].index
    if len(idx):
        x = df.loc[idx[0], 'trade_no']
        ax1.axvline(x, color=C_GRAY, ls=':', lw=1.2, alpha=0.7)
        ax1.text(x+0.3, ax1.get_ylim()[0]*0.85 if ax1.get_ylim()[0] < 0 else -600,
                 str(yr), fontsize=9, color=C_GRAY)

# 年度汇总注释
for yr in [2022, 2023, 2024, 2025]:
    sub = df[df['year'] == yr]
    if len(sub) == 0: continue
    total = sub['total_pnl_cny'].sum()
    n = len(sub)
    last_x = sub['trade_no'].iloc[-1]
    last_cum = sub['cum_pnl'].iloc[-1]
    color = C_GREEN if total >= 0 else C_RED
    ax1.annotate(f'{yr}\n{total:+,.0f}元\n({n}笔)',
                 xy=(last_x, last_cum), xytext=(last_x+1, last_cum + 600),
                 fontsize=8, color=color, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color, lw=0.8))

legend_patches = [
    mpatches.Patch(color=C_GREEN, alpha=0.7, label='盈利'),
    mpatches.Patch(color=C_RED,   alpha=0.7, label='亏损'),
    plt.scatter([], [], marker='o', color=C_GRAY, s=50, label='信号回归平仓'),
    plt.scatter([], [], marker='^', color=C_GRAY, s=50, label='强平（T=5天）'),
]
ax1.legend(handles=legend_patches, loc='upper left', fontsize=9, framealpha=0.8)
ax1.set_title('S1策略累积净值曲线（按交易笔序）', fontsize=13, fontweight='bold', pad=8)
ax1.set_xlabel('交易笔序号', fontsize=10)
ax1.set_ylabel('累积盈亏（元）', fontsize=10)
ax1.set_xlim(0.5, len(df)+1)
ax1.grid(True, alpha=0.3, ls='--')

# ═══════════════════════════════════════════════════════════════
# 图2 (左下)：月度PnL柱状图（按月份聚合）
# ═══════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor('#fdfdfd')

monthly = df.groupby('month')['total_pnl_cny'].sum().reset_index()
monthly['month_str'] = monthly['month'].astype(str)
colors = [C_GREEN if v >= 0 else C_RED for v in monthly['total_pnl_cny']]
bars = ax2.bar(range(len(monthly)), monthly['total_pnl_cny'], color=colors, alpha=0.8, width=0.7)
ax2.axhline(0, color='black', lw=0.8)
ax2.set_xticks(range(len(monthly)))
ax2.set_xticklabels(monthly['month_str'], rotation=70, fontsize=7)
ax2.set_title('月度盈亏汇总', fontsize=11, fontweight='bold')
ax2.set_ylabel('盈亏（元）', fontsize=9)
ax2.grid(axis='y', alpha=0.3, ls='--')
# 标注非零月份
for i, (_, row) in enumerate(monthly.iterrows()):
    if abs(row['total_pnl_cny']) >= 800:
        ax2.text(i, row['total_pnl_cny'] + (150 if row['total_pnl_cny'] >= 0 else -300),
                 f"{row['total_pnl_cny']:+.0f}", ha='center', fontsize=7,
                 color=C_DARK, fontweight='bold')

# ═══════════════════════════════════════════════════════════════
# 图3 (中下)：亏损来源分解—平仓原因 × Call/Put
# ═══════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor('#fdfdfd')

pivot = df.groupby(['close_reason', 'call_put'])['total_pnl_cny'].sum().unstack(fill_value=0)
pivot.index = ['强平（T=5）' if i == 'force_close' else '信号回归' for i in pivot.index]
# 重排列
for col in ['C', 'P']:
    if col not in pivot.columns:
        pivot[col] = 0

x = np.arange(len(pivot))
w = 0.35
b1 = ax3.bar(x - w/2, pivot['C'], w, label='认购(Call)',
             color=[C_GREEN if v >= 0 else C_RED for v in pivot['C']], alpha=0.85)
b2 = ax3.bar(x + w/2, pivot['P'], w, label='认沽(Put)',
             color=[C_BLUE  if v >= 0 else C_ORANGE for v in pivot['P']], alpha=0.85)
ax3.axhline(0, color='black', lw=0.8)
ax3.set_xticks(x)
ax3.set_xticklabels(pivot.index, fontsize=9)
ax3.set_title('亏损来源：平仓原因 × 期权类型', fontsize=11, fontweight='bold')
ax3.set_ylabel('总盈亏（元）', fontsize=9)
ax3.legend(fontsize=9)
ax3.grid(axis='y', alpha=0.3, ls='--')
for bar_group in [b1, b2]:
    for bar in bar_group:
        h = bar.get_height()
        if abs(h) > 50:
            ax3.text(bar.get_x() + bar.get_width()/2, h + (80 if h >= 0 else -250),
                     f'{h:+.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# ═══════════════════════════════════════════════════════════════
# 图4 (右下)：开仓z-score分布 vs 盈亏（散点+趋势线）
# ═══════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 2])
ax4.set_facecolor('#fdfdfd')

for cp, marker, label in [('C', 'o', 'Call'), ('P', 's', 'Put')]:
    sub = df[df['call_put'] == cp]
    sc_colors = [C_GREEN if v > 0 else C_RED for v in sub['total_pnl_cny']]
    ax4.scatter(sub['z_at_open'], sub['total_pnl_cny'],
                c=sc_colors, marker=marker, s=55, alpha=0.75, label=f'认购 {label}' if cp == 'C' else f'认沽 {label}',
                edgecolors='white', lw=0.4)

# 总体趋势线
z = np.polyfit(df['z_at_open'], df['total_pnl_cny'], 1)
p = np.poly1d(z)
xs = np.linspace(df['z_at_open'].min(), df['z_at_open'].max(), 100)
ax4.plot(xs, p(xs), color=C_DARK, lw=1.5, ls='--', alpha=0.7, label='趋势线')
ax4.axhline(0, color='black', lw=0.8, ls='-')
ax4.axvline(1.5, color=C_ORANGE, lw=1, ls=':', alpha=0.8, label='开仓阈值 ±1.5σ')
ax4.axvline(-1.5, color=C_ORANGE, lw=1, ls=':', alpha=0.8)
ax4.set_title('开仓z-score vs 单笔盈亏', fontsize=11, fontweight='bold')
ax4.set_xlabel('开仓时z-score', fontsize=9)
ax4.set_ylabel('单笔盈亏（元）', fontsize=9)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3, ls='--')

# ═══════════════════════════════════════════════════════════════
# 图5 (左底)：持仓天数分布（分平仓原因）
# ═══════════════════════════════════════════════════════════════
ax5 = fig.add_subplot(gs[2, 0])
ax5.set_facecolor('#fdfdfd')

for reason, color, label in [
    ('force_close',    C_RED,   '强平（T=5）'),
    ('signal_revert',  C_GREEN, '信号回归'),
]:
    sub = df[df['close_reason'] == reason]['hold_days']
    ax5.hist(sub, bins=range(1, sub.max()+2), alpha=0.7, color=color,
             label=f'{label} (n={len(sub)})', edgecolor='white', lw=0.5)

ax5.set_title('持仓天数分布（按平仓原因）', fontsize=11, fontweight='bold')
ax5.set_xlabel('持仓天数', fontsize=9)
ax5.set_ylabel('笔数', fontsize=9)
ax5.legend(fontsize=9)
ax5.grid(axis='y', alpha=0.3, ls='--')

# ═══════════════════════════════════════════════════════════════
# 图6 (中底)：单腿PnL贡献分解（M+0 vs M+1）
# ═══════════════════════════════════════════════════════════════
ax6 = fig.add_subplot(gs[2, 1])
ax6.set_facecolor('#fdfdfd')

pnl_m0_win  = df[df['pnl_m0_pt'] >= 0]['pnl_m0_pt'].sum() * 100
pnl_m0_loss = df[df['pnl_m0_pt'] <  0]['pnl_m0_pt'].sum() * 100
pnl_m1_win  = df[df['pnl_m1_pt'] >= 0]['pnl_m1_pt'].sum() * 100
pnl_m1_loss = df[df['pnl_m1_pt'] <  0]['pnl_m1_pt'].sum() * 100

cats = ['M+0盈利腿', 'M+0亏损腿', 'M+1盈利腿', 'M+1亏损腿']
vals = [pnl_m0_win, pnl_m0_loss, pnl_m1_win, pnl_m1_loss]
cols = [C_GREEN, C_RED, C_BLUE, C_ORANGE]
bars6 = ax6.bar(cats, vals, color=cols, alpha=0.85, edgecolor='white', lw=0.8)
ax6.axhline(0, color='black', lw=0.8)
for bar, val in zip(bars6, vals):
    ax6.text(bar.get_x() + bar.get_width()/2,
             val + (150 if val >= 0 else -350),
             f'{val:+,.0f}', ha='center', fontsize=9, fontweight='bold', color=C_DARK)
ax6.set_title('单腿PnL贡献分解（M+0 vs M+1）', fontsize=11, fontweight='bold')
ax6.set_ylabel('总盈亏（元）', fontsize=9)
ax6.set_xticklabels(cats, fontsize=8.5)
ax6.grid(axis='y', alpha=0.3, ls='--')

# ═══════════════════════════════════════════════════════════════
# 图7 (右底)：年度盈亏漏斗（仅方向×CP×原因4格）
# ═══════════════════════════════════════════════════════════════
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor('#fdfdfd')

# 按 direction × call_put 分组
group = df.groupby(['direction', 'call_put'])['total_pnl_cny'].agg(['sum','count']).reset_index()
group['label'] = group['direction'].map({'short_far':'卖远/买近','long_far':'买远/卖近'}) + '\n' + group['call_put'].map({'C':'Call','P':'Put'})
colors_g = [C_GREEN if v >= 0 else C_RED for v in group['sum']]
bars7 = ax7.barh(group['label'], group['sum'], color=colors_g, alpha=0.85, edgecolor='white')
ax7.axvline(0, color='black', lw=0.8)
for bar, row in zip(bars7, group.itertuples()):
    ax7.text(row.sum + (80 if row.sum >= 0 else -80),
             bar.get_y() + bar.get_height()/2,
             f'{row.sum:+,.0f}元 ({row.count}笔)',
             va='center', ha='left' if row.sum >= 0 else 'right',
             fontsize=8.5, fontweight='bold')
ax7.set_title('方向 × 期权类型盈亏归因', fontsize=11, fontweight='bold')
ax7.set_xlabel('总盈亏（元）', fontsize=9)
ax7.grid(axis='x', alpha=0.3, ls='--')

# ── 总标题 ────────────────────────────────────────────────────
fig.suptitle('S1策略回测多维度分析\n（IV期限结构均值回归 | 日历价差 | 2022-2025）',
             fontsize=15, fontweight='bold', color=C_DARK, y=0.975)

out_path = '/Users/anniecao/Desktop/各种离谱策略/mo-data/s1_pnl_multi.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
plt.close()
print(f"图表已保存至: {out_path}")

# ── 打印关键统计 ───────────────────────────────────────────────
print("\n=== 关键统计 ===")
print(f"总交易笔数: {len(df)}")
print(f"信号回归: {len(df[df['close_reason']=='signal_revert'])}笔, PnL={df[df['close_reason']=='signal_revert']['total_pnl_cny'].sum():+,.0f}元")
print(f"强平:     {len(df[df['close_reason']=='force_close'])}笔, PnL={df[df['close_reason']=='force_close']['total_pnl_cny'].sum():+,.0f}元")
print(f"\nM+0腿合计: {df['pnl_m0_pt'].sum()*100:+,.0f}元")
print(f"M+1腿合计: {df['pnl_m1_pt'].sum()*100:+,.0f}元")
print(f"\n按方向:")
for d, label in [('short_far','卖远/买近'), ('long_far','买远/卖近')]:
    sub = df[df['direction']==d]
    print(f"  {label}: {len(sub)}笔, PnL={sub['total_pnl_cny'].sum():+,.0f}元")
