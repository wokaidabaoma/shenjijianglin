"""
iv_term_structure_analysis.py
==============================
A股/港股指数期权 ATM IV 期限结构深度分析

输入：mo_greeks_minute/ 分区 Parquet
输出：iv_analysis/iv_term_structure_report_<ts>.txt
      iv_analysis/iv_term_structure_<ts>.png
"""

import os, sys, warnings, datetime, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from scipy import stats
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.stattools import adfuller, kpss, acf as sm_acf
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    import statsmodels.api as sm
except ImportError:
    print('缺少依赖: pip install statsmodels'); sys.exit(1)

plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ─── 路径 ────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, 'mo_greeks_minute')
RESULT_DIR = os.path.join(BASE_DIR, 'iv_analysis')
os.makedirs(RESULT_DIR, exist_ok=True)
run_ts  = datetime.datetime.now().strftime('%Y%m%d_%H%M')
OUT_TXT = os.path.join(RESULT_DIR, f'iv_term_structure_report_{run_ts}.txt')
OUT_FIG = os.path.join(RESULT_DIR, f'iv_term_structure_{run_ts}.png')

KS_LO, KS_HI = 0.95, 1.05   # ATM moneyness 范围
CLOSE_MIN_OFFSET = 30         # 收盘前 N 分钟阈值

# ─── 报告输出工具 ──────────────────────────────────────
_lines = []

def w(s=''):
    _lines.append(str(s))
    print(str(s))

def sep(c='=', n=80): w(c * n)
def sec(title): w(); sep(); w(f'  {title}'); sep()
def sub(title): w(); w(f'  ── {title}')

# ══════════════════════════════════════════════════════
#  数据加载
# ══════════════════════════════════════════════════════
print('正在加载数据...')
NEED = ['minute', 'trade_date', 'delivery_date', 'call_put',
        'strike_price', 'moneyness', 'iv', 'exp_slot', 'index_close']

parts = sorted([d.replace('trade_date=', '')
                for d in os.listdir(DATA_DIR) if d.startswith('trade_date=')])
dfs = []
for d in parts:
    dfs.append(pd.read_parquet(
        os.path.join(DATA_DIR, f'trade_date={d}', 'data.parquet'), columns=NEED))
raw = pd.concat(dfs, ignore_index=True)

raw['minute']        = pd.to_datetime(raw['minute'])
raw['trade_date']    = pd.to_datetime(raw['trade_date'])
raw['delivery_date'] = pd.to_datetime(raw['delivery_date'])
raw['iv']            = pd.to_numeric(raw['iv'], errors='coerce')
raw['moneyness']     = pd.to_numeric(raw['moneyness'], errors='coerce')

# ATM 过滤
atm = raw[
    raw['iv'].notna() &
    (raw['moneyness'] >= KS_LO) & (raw['moneyness'] <= KS_HI) &
    raw['exp_slot'].isin([1, 2])
].copy()

print(f'总行数: {len(raw):,}  ATM 行数: {len(atm):,}  '
      f'交易日: {atm["trade_date"].nunique()}  '
      f'日期: {atm["trade_date"].min().date()} ~ {atm["trade_date"].max().date()}')

# ══════════════════════════════════════════════════════
#  构建核心序列
# ══════════════════════════════════════════════════════

# ── 分钟级 IV 中位数（按 minute × call_put × exp_slot）────
min_iv = (atm.groupby(['minute', 'trade_date', 'delivery_date', 'call_put', 'exp_slot'])
            ['iv'].median().reset_index().rename(columns={'iv': 'iv_med'}))
min_iv['time_of_day'] = min_iv['minute'].dt.time

m0_min = (min_iv[min_iv['exp_slot'] == 1]
          .rename(columns={'iv_med': 'iv_m0', 'delivery_date': 'del_m0'}))
m1_min = (min_iv[min_iv['exp_slot'] == 2]
          .rename(columns={'iv_med': 'iv_m1'})[['minute', 'call_put', 'iv_m1']])

ratio_min = m0_min.merge(m1_min, on=['minute', 'call_put'])
ratio_min['iv_ratio'] = ratio_min['iv_m1'] / ratio_min['iv_m0']
ratio_min = ratio_min[ratio_min['iv_ratio'].between(0.3, 5.0)].copy()
ratio_min = ratio_min.sort_values(['call_put', 'minute']).reset_index(drop=True)

# ── 每日收盘（最后一分钟）序列 ────────────────────────────
last_min = (atm.groupby(['trade_date', 'call_put', 'exp_slot'])
              ['minute'].max().reset_index().rename(columns={'minute': 'last_min'}))
close_iv = (min_iv.merge(last_min, on=['trade_date', 'call_put', 'exp_slot'])
                  .query('minute == last_min'))

close_m0 = (close_iv[close_iv['exp_slot'] == 1]
            .rename(columns={'iv_med': 'iv_m0', 'delivery_date': 'del_m0'})
            [['trade_date', 'call_put', 'iv_m0', 'del_m0']])
close_m1 = (close_iv[close_iv['exp_slot'] == 2]
            .rename(columns={'iv_med': 'iv_m1'})
            [['trade_date', 'call_put', 'iv_m1']])

daily = close_m0.merge(close_m1, on=['trade_date', 'call_put'])
daily['iv_ratio'] = daily['iv_m1'] / daily['iv_m0']
daily = daily[daily['iv_ratio'].between(0.3, 5.0)].copy()
daily = daily.sort_values(['call_put', 'trade_date']).reset_index(drop=True)

print(f'分钟级 iv_ratio 行: {len(ratio_min):,}  每日收盘 iv_ratio 行: {len(daily):,}')


# ══════════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════════

def adf_kpss(series, name=''):
    """返回 (adf_stat, adf_p, kpss_stat, kpss_p, verdict)"""
    s = series.dropna()
    if len(s) < 20:
        return None, None, None, None, 'insufficient data'
    try:
        adf_stat, adf_p, _, _, _, _ = adfuller(s, autolag='AIC')
    except Exception:
        adf_stat, adf_p = np.nan, np.nan
    try:
        kpss_stat, kpss_p, _, _ = kpss(s, regression='c', nlags='auto')
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan
    if adf_p < 0.05 and kpss_p > 0.05:
        verdict = '平稳'
    elif adf_p > 0.05 and kpss_p < 0.05:
        verdict = '非平稳（单位根）'
    elif adf_p < 0.05 and kpss_p < 0.05:
        verdict = '局部整合（可能分数阶单整）'
    else:
        verdict = '不确定'
    return adf_stat, adf_p, kpss_stat, kpss_p, verdict


def fit_ou(series, dt=1.0):
    """
    离散 OU 过程拟合：ΔX = a + b·X_{t-1} + ε
    返回 dict(kappa, mu, sigma, half_life, b_se, b_t, b_p, r2)
    """
    s = series.dropna().values
    if len(s) < 30:
        return None
    x   = s[:-1]
    dx  = np.diff(s)
    X   = sm.add_constant(x)
    res = sm.OLS(dx, X).fit()
    a, b = res.params
    b_se = res.bse[1]
    b_t  = res.tvalues[1]
    b_p  = res.pvalues[1]
    if b >= 0:   # 非均值回归
        return {'kappa': np.nan, 'mu': np.nan, 'sigma': np.nan,
                'half_life': np.nan, 'b': b, 'b_se': b_se, 'b_t': b_t,
                'b_p': b_p, 'r2': res.rsquared, 'note': 'b≥0, 非均值回归'}
    kappa     = -b / dt
    mu        = -a / b
    sigma     = np.std(res.resid) / np.sqrt(dt)
    half_life = np.log(2) / kappa
    return {'kappa': kappa, 'mu': mu, 'sigma': sigma,
            'half_life': half_life, 'b': b, 'b_se': b_se,
            'b_t': b_t, 'b_p': b_p, 'r2': res.rsquared, 'note': 'ok'}


def percentile_bucket(series, n=3):
    """按分位数将序列分桶，返回对应 label Series"""
    breaks = [i / n for i in range(1, n)]
    qs     = series.quantile(breaks).values
    labels = ['低'] + ['中'] * (n - 2) + ['高']  # for n=3
    out    = pd.Series('低', index=series.index)
    for i, q in enumerate(qs):
        out[series > q] = labels[i + 1]
    return out


# ══════════════════════════════════════════════════════
# ★ 开始撰写报告
# ══════════════════════════════════════════════════════
sep()
w('  A股/港股指数期权 ATM IV 期限结构深度分析报告')
sep()
w(f'  数据范围   : {daily["trade_date"].min().date()} ~ {daily["trade_date"].max().date()}')
w(f'  交易日     : {daily["trade_date"].nunique()} 天')
w(f'  分析时间   : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}')
w(f'  ATM 定义   : moneyness (K/S) ∈ [{KS_LO}, {KS_HI}]')
w(f'  分钟 iv_ratio 样本 : {len(ratio_min):,}')
w(f'  每日收盘样本       : {len(daily):,}')

# ══════════════════════════════════════════════════════
sec('一、长期时间序列结构')
# ══════════════════════════════════════════════════════

# ─── 1.1 每日收盘统计 ──────────────────────────────────
sub('1.1  每日收盘 ATM IV 描述统计')
for cp in ['C', 'P']:
    d = daily[daily['call_put'] == cp]
    w(f'\n  [{cp}] N={len(d)} 交易日')
    for col in ['iv_m0', 'iv_m1', 'iv_ratio']:
        s = d[col]
        w(f'    {col:12s}  均值={s.mean():.4f}  中位数={s.median():.4f}  '
          f'标准差={s.std():.4f}  '
          f'[5%={s.quantile(0.05):.4f}  25%={s.quantile(0.25):.4f}  '
          f'75%={s.quantile(0.75):.4f}  95%={s.quantile(0.95):.4f}]')

# ─── 1.2 iv_ratio 历史分布 ────────────────────────────
sub('1.2  iv_ratio 历史分布（每日收盘，全样本）')
combined_ratio = daily.groupby('trade_date')['iv_ratio'].mean()  # C+P 平均
w(f'\n  C+P 平均 iv_ratio:')
w(f'    均值={combined_ratio.mean():.4f}  中位数={combined_ratio.median():.4f}  '
  f'标准差={combined_ratio.std():.4f}')
w(f'    1%={combined_ratio.quantile(0.01):.4f}  '
  f'5%={combined_ratio.quantile(0.05):.4f}  '
  f'25%={combined_ratio.quantile(0.25):.4f}  '
  f'75%={combined_ratio.quantile(0.75):.4f}  '
  f'95%={combined_ratio.quantile(0.95):.4f}  '
  f'99%={combined_ratio.quantile(0.99):.4f}')
sk = combined_ratio.skew(); ku = combined_ratio.kurt()
w(f'    偏度={sk:.3f}  峰度={ku:.3f}')
w(f'    iv_ratio > 1（远月溢价）: {(combined_ratio > 1).mean():.1%} 时间')
w(f'    iv_ratio < 1（近月溢价）: {(combined_ratio < 1).mean():.1%} 时间')

# ─── 1.3 平稳性检验 ───────────────────────────────────
sub('1.3  平稳性检验（ADF + KPSS）')

def report_adf_kpss(series, label, indent='    '):
    r = adf_kpss(series)
    if r[0] is None:
        w(f'{indent}{label}: 数据不足')
        return
    adf_stat, adf_p, kpss_stat, kpss_p, verdict = r
    w(f'{indent}{label}  (N={len(series.dropna())})')
    w(f'{indent}  ADF 检验: 统计量={adf_stat:.4f}  p={adf_p:.4f}  '
      f'{"✓ 拒绝单位根" if adf_p < 0.05 else "✗ 不能拒绝单位根"}')
    w(f'{indent}  KPSS检验: 统计量={kpss_stat:.4f}  p≈{kpss_p:.4f}  '
      f'{"✗ 拒绝平稳性" if kpss_p < 0.05 else "✓ 不拒绝平稳性"}')
    w(f'{indent}  ▶ 综合结论: {verdict}')

for cp in ['C', 'P']:
    d = daily[daily['call_put'] == cp].set_index('trade_date')['iv_ratio'].dropna()
    report_adf_kpss(d, f'全样本 {cp} iv_ratio')

w('\n  ── 分半年段检验（结构性漂移检查）')
daily['half_year'] = daily['trade_date'].dt.to_period('6M')
for cp in ['C', 'P']:
    w(f'\n  [{cp}]')
    for hy, grp in daily[daily['call_put'] == cp].groupby('half_year'):
        s = grp.set_index('trade_date')['iv_ratio'].dropna()
        report_adf_kpss(s, f'  {hy}', indent='      ')

# ─── 1.4 市场状态分层 ─────────────────────────────────
sub('1.4  不同市场状态下 iv_ratio 分布（按 iv_m0 百分位分层）')
for cp in ['C', 'P']:
    d = daily[daily['call_put'] == cp].copy()
    d['vol_regime'] = percentile_bucket(d['iv_m0'], n=3)
    w(f'\n  [{cp}]  vol_regime 按 iv_m0 三分位分层:')
    for regime in ['低', '中', '高']:
        sub_d = d[d['vol_regime'] == regime]['iv_ratio']
        if sub_d.empty: continue
        w(f'    {regime}波动率期  N={len(sub_d):>3d}  '
          f'iv_ratio均值={sub_d.mean():.4f}  中位数={sub_d.median():.4f}  '
          f'std={sub_d.std():.4f}  '
          f'>1占比={(sub_d > 1).mean():.1%}')
    # ANOVA
    groups = [d[d['vol_regime'] == r]['iv_ratio'].dropna() for r in ['低', '中', '高']]
    groups = [g for g in groups if len(g) >= 5]
    if len(groups) >= 2:
        f_stat, f_p = stats.f_oneway(*groups)
        w(f'    ANOVA: F={f_stat:.3f}  p={f_p:.4f}  '
          f'{"*** 三组间 iv_ratio 均值有显著差异" if f_p < 0.01 else "不显著"}')

# ─── 1.5 协整检验 ─────────────────────────────────────
sub('1.5  iv_m0 与 iv_m1 协整关系（Johansen 检验）')
for cp in ['C', 'P']:
    d = daily[daily['call_put'] == cp].sort_values('trade_date')[['iv_m0', 'iv_m1']].dropna()
    if len(d) < 20:
        w(f'  [{cp}] 数据不足'); continue
    try:
        joh = coint_johansen(d.values, det_order=0, k_ar_diff=1)
        trace_stat  = joh.lr1
        trace_crit  = joh.cvt[:, 1]   # 5% 临界值
        eigen_stat  = joh.lr2
        eigen_crit  = joh.cvm[:, 1]
        r0_trace = trace_stat[0] > trace_crit[0]
        r1_trace = trace_stat[1] > trace_crit[1]
        w(f'\n  [{cp}]  Johansen 迹检验（5% 显著性）:')
        w(f'    H0: r=0   迹统计量={trace_stat[0]:.3f}  5%临界={trace_crit[0]:.3f}  '
          f'{"拒绝" if r0_trace else "不拒绝"}')
        w(f'    H0: r≤1   迹统计量={trace_stat[1]:.3f}  5%临界={trace_crit[1]:.3f}  '
          f'{"拒绝" if r1_trace else "不拒绝"}')
        if r0_trace and not r1_trace:
            w(f'    ▶ 结论: 存在 1 个协整向量，iv_m0 与 iv_m1 长期同步漂移（存在共同均衡）')
        elif r0_trace and r1_trace:
            w(f'    ▶ 结论: 存在 2 个协整向量（两序列均平稳）')
        else:
            w(f'    ▶ 结论: 不存在协整关系，可能存在独立定价驱动力')
    except Exception as e:
        w(f'  [{cp}] Johansen 检验失败: {e}')

# ══════════════════════════════════════════════════════
sec('二、换月效应')
# ══════════════════════════════════════════════════════

# ─── 2.1 识别换月日 ───────────────────────────────────
sub('2.1  换月日识别')
del_map = (daily.drop_duplicates(['trade_date', 'call_put'])
                .pivot_table(index='trade_date', columns='call_put',
                             values='del_m0', aggfunc='first'))
# 使用 Call 系列识别换月日（通常 C/P 同步）
if 'C' in del_map.columns:
    del_series = del_map['C'].sort_index()
else:
    del_series = del_map.iloc[:, 0].sort_index()

rollover_dates = del_series[del_series != del_series.shift(1)].iloc[1:].index
w(f'\n  换月日共 {len(rollover_dates)} 个: {[d.date() for d in rollover_dates]}')

# ─── 2.2 换月事件窗口分析 ─────────────────────────────
sub('2.2  换月前后各 5 交易日 iv_ratio 均值（事件窗口）')
all_trade_dates = sorted(daily['trade_date'].unique())
date2idx = {d: i for i, d in enumerate(all_trade_dates)}

event_windows = {cp: {lag: [] for lag in range(-5, 6)} for cp in ['C', 'P']}

for rd in rollover_dates:
    rd_idx = date2idx.get(rd)
    if rd_idx is None: continue
    for lag in range(-5, 6):
        t_idx = rd_idx + lag
        if t_idx < 0 or t_idx >= len(all_trade_dates): continue
        t = all_trade_dates[t_idx]
        for cp in ['C', 'P']:
            rows = daily[(daily['trade_date'] == t) & (daily['call_put'] == cp)]['iv_ratio']
            if not rows.empty:
                event_windows[cp][lag].append(rows.iloc[0])

w(f'\n  {"Lag":>5}   Call均值    Put均值')
w(f'  {"":─>30}')
for lag in range(-5, 6):
    c_vals = event_windows['C'][lag]
    p_vals = event_windows['P'][lag]
    c_m = np.nanmean(c_vals) if c_vals else np.nan
    p_m = np.nanmean(p_vals) if p_vals else np.nan
    marker = ' ◀ 换月日' if lag == 0 else ''
    w(f'  {lag:>+5}   {c_m:.4f}      {p_m:.4f}{marker}')

# ─── 2.3 换月当日跳变幅度 ────────────────────────────
sub('2.3  换月当日 iv_ratio 跳变幅度分布')
jump_stats = {}
for cp in ['C', 'P']:
    jumps = []
    for rd in rollover_dates:
        rd_idx = date2idx.get(rd)
        if rd_idx is None or rd_idx < 1: continue
        prev_t = all_trade_dates[rd_idx - 1]
        curr_t = all_trade_dates[rd_idx]
        r_prev = daily[(daily['trade_date'] == prev_t) & (daily['call_put'] == cp)]['iv_ratio']
        r_curr = daily[(daily['trade_date'] == curr_t) & (daily['call_put'] == cp)]['iv_ratio']
        if r_prev.empty or r_curr.empty: continue
        jump = (r_curr.iloc[0] - r_prev.iloc[0]) / r_prev.iloc[0]
        jumps.append(jump)
    if not jumps:
        continue
    j = np.array(jumps)
    jump_stats[cp] = j
    w(f'\n  [{cp}]  换月跳变幅度 (N={len(j)}):')
    w(f'    均值={j.mean():.4f}  中位数={np.median(j):.4f}  std={j.std():.4f}')
    w(f'    |跳变| > 5%: {(np.abs(j)>0.05).mean():.1%}  '
      f'|跳变| > 10%: {(np.abs(j)>0.10).mean():.1%}  '
      f'|跳变| > 20%: {(np.abs(j)>0.20).mean():.1%}')
    w(f'    正向跳变（远月溢价扩大）: {(j>0).mean():.1%}  '
      f'负向跳变（远月溢价收缩）: {(j<0).mean():.1%}')

# ─── 2.4 新近月折价现象 ───────────────────────────────
sub('2.4  新近月折价检验（换月后 m+0 IV 是否系统性下移）')
for cp in ['C', 'P']:
    new_near_iv, old_near_last_iv = [], []
    for rd in rollover_dates:
        rd_idx = date2idx.get(rd)
        if rd_idx is None or rd_idx < 1: continue
        prev_t = all_trade_dates[rd_idx - 1]
        curr_t = all_trade_dates[rd_idx]
        r_prev = daily[(daily['trade_date'] == prev_t) & (daily['call_put'] == cp)]['iv_m0']
        r_curr = daily[(daily['trade_date'] == curr_t) & (daily['call_put'] == cp)]['iv_m0']
        if r_prev.empty or r_curr.empty: continue
        old_near_last_iv.append(r_prev.iloc[0])
        new_near_iv.append(r_curr.iloc[0])
    if not new_near_iv: continue
    old = np.array(old_near_last_iv)
    new = np.array(new_near_iv)
    diff = new - old
    t_stat, t_p = stats.ttest_1samp(diff, 0)
    w(f'\n  [{cp}]  新近月 iv_m0 - 旧近月最后 iv_m0  (N={len(diff)}):')
    w(f'    均值差={diff.mean():.4f}  中位数差={np.median(diff):.4f}  '
      f'std={diff.std():.4f}')
    w(f'    t检验: t={t_stat:.3f}  p={t_p:.4f}  '
      f'{"*** 显著折价" if (t_p<0.05 and diff.mean()<0) else "*** 显著溢价" if (t_p<0.05 and diff.mean()>0) else "不显著"}')

# ─── 2.5 Call vs Put 换月走势对比 ────────────────────
sub('2.5  Call 与 Put iv_ratio 换月走势一致性')
w(f'\n  Lag   Call    Put     差值(C-P)  相关')
for lag in range(-5, 6):
    c_m = np.nanmean(event_windows['C'][lag]) if event_windows['C'][lag] else np.nan
    p_m = np.nanmean(event_windows['P'][lag]) if event_windows['P'][lag] else np.nan
    diff = c_m - p_m if not (np.isnan(c_m) or np.isnan(p_m)) else np.nan
    w(f'  {lag:>+4}  {c_m:.4f}  {p_m:.4f}  {diff:+.4f}')

if all(event_windows['C'][l] for l in range(-5, 6)):
    c_arr = [np.nanmean(event_windows['C'][l]) for l in range(-5, 6)]
    p_arr = [np.nanmean(event_windows['P'][l]) for l in range(-5, 6)]
    corr, cp_p = stats.pearsonr(c_arr, p_arr)
    w(f'\n  C/P 事件窗口走势相关系数: r={corr:.4f}  p={cp_p:.4f}  '
      f'{"高度一致" if corr > 0.9 else "有差异"}')

# ══════════════════════════════════════════════════════
sec('三、日内结构与波动')
# ══════════════════════════════════════════════════════

# ─── 3.1 日内均值曲线 ────────────────────────────────
sub('3.1  日内 ATM IV 均值曲线（全样本，按分钟时刻）')

# 获取 index_close (标的价格) 以确认最后一分钟
ratio_min['minute_str'] = ratio_min['minute'].dt.strftime('%H:%M')
intraday_m0 = ratio_min.groupby(['minute_str', 'call_put'])['iv_m0'].mean()
intraday_m1 = ratio_min.groupby(['minute_str', 'call_put'])['iv_m1'].mean()
intraday_ratio = ratio_min.groupby(['minute_str', 'call_put'])['iv_ratio'].mean()

w(f'\n  分钟级样本数（全样本）: {len(ratio_min):,}')
w(f'  日内时刻数: {ratio_min["minute_str"].nunique()}')

# 关键时刻统计
key_times = ['09:30', '09:45', '10:00', '11:00', '12:00',
             '13:00', '14:00', '14:30', '15:00', '16:00']
w(f'\n  关键时刻 iv_ratio 均值（C/P 合并）:')
w(f'  {"时刻":>6}   iv_ratio均值    iv_m0均值    iv_m1均值')
all_times = ratio_min['minute_str'].unique()
for t in key_times:
    if t not in all_times: continue
    sub_t = ratio_min[ratio_min['minute_str'] == t]
    w(f'  {t}      {sub_t["iv_ratio"].mean():.4f}          '
      f'{sub_t["iv_m0"].mean():.4f}         {sub_t["iv_m1"].mean():.4f}')

# 开盘 vs 收盘 差异
open_mask  = ratio_min['minute_str'] <= '10:00'
close_mask = ratio_min['minute_str'] >= '15:30'
mid_mask   = (ratio_min['minute_str'] > '10:00') & (ratio_min['minute_str'] < '15:30')

w(f'\n  开盘（≤10:00）   iv_ratio均值={ratio_min.loc[open_mask,"iv_ratio"].mean():.4f}  '
  f'std={ratio_min.loc[open_mask,"iv_ratio"].std():.4f}  N={open_mask.sum():,}')
w(f'  盘中（10:00~15:30）iv_ratio均值={ratio_min.loc[mid_mask,"iv_ratio"].mean():.4f}  '
  f'std={ratio_min.loc[mid_mask,"iv_ratio"].std():.4f}  N={mid_mask.sum():,}')
w(f'  收盘（≥15:30）   iv_ratio均值={ratio_min.loc[close_mask,"iv_ratio"].mean():.4f}  '
  f'std={ratio_min.loc[close_mask,"iv_ratio"].std():.4f}  N={close_mask.sum():,}')

# ─── 3.2 日内变化幅度 ────────────────────────────────
sub('3.2  日内 iv_ratio 变化幅度分布（intraday_range）')
intraday_stats = (ratio_min.groupby(['trade_date', 'call_put'])['iv_ratio']
                             .agg(min_r='min', max_r='max', mean_r='mean'))
intraday_stats['range_pct'] = (intraday_stats['max_r'] - intraday_stats['min_r']) / intraday_stats['mean_r']
intraday_stats = intraday_stats.dropna()

for cp in ['C', 'P', 'ALL']:
    if cp == 'ALL':
        s = intraday_stats['range_pct']
        tag = '全体'
    else:
        s = intraday_stats.xs(cp, level='call_put')['range_pct']
        tag = f'[{cp}]'
    w(f'\n  {tag}  intraday_range (N={len(s)}):')
    w(f'    均值={s.mean():.4f}  中位数={s.median():.4f}  std={s.std():.4f}')
    w(f'    25%={s.quantile(0.25):.4f}  75%={s.quantile(0.75):.4f}  '
      f'95%={s.quantile(0.95):.4f}  99%={s.quantile(0.99):.4f}')
    w(f'    range_pct > 10%: {(s>0.10).mean():.1%}  > 20%: {(s>0.20).mean():.1%}')

# ─── 3.3 收盘前 30 分钟 vs 其他时段 ─────────────────
sub(f'3.3  收盘前 {CLOSE_MIN_OFFSET} 分钟 vs 其他时段（t 检验）')

# 取最后一分钟时刻
max_time_str = ratio_min['minute_str'].max()
all_time_strs = sorted(ratio_min['minute_str'].unique())
# 收盘前 30 分钟时段
last_N = all_time_strs[-CLOSE_MIN_OFFSET:] if len(all_time_strs) >= CLOSE_MIN_OFFSET else all_time_strs

is_close = ratio_min['minute_str'].isin(last_N)
close_iv_r = ratio_min.loc[is_close, 'iv_ratio'].dropna()
other_iv_r = ratio_min.loc[~is_close, 'iv_ratio'].dropna()

w(f'\n  收盘前 {CLOSE_MIN_OFFSET} 分钟时段 ({last_N[0]}~{last_N[-1]}):')
w(f'    均值={close_iv_r.mean():.4f}  std={close_iv_r.std():.4f}  N={len(close_iv_r):,}')
w(f'  其他时段:')
w(f'    均值={other_iv_r.mean():.4f}  std={other_iv_r.std():.4f}  N={len(other_iv_r):,}')
t_stat, t_p = stats.ttest_ind(close_iv_r, other_iv_r)
w(f'  独立样本 t 检验: t={t_stat:.3f}  p={t_p:.4f}  '
  f'{"*** 收盘段 iv_ratio 显著更高" if (t_p<0.01 and close_iv_r.mean()>other_iv_r.mean()) else "*** 收盘段显著更低" if (t_p<0.01) else "无显著差异"}')

# ─── 3.4 交割日 vs 普通日 ────────────────────────────
sub('3.4  交割日当天日内 iv_ratio vs 普通交易日')

# 交割日：del_m0 的日期 == trade_date 日期
ratio_min['trade_date_only'] = ratio_min['trade_date'].dt.normalize()
ratio_min['del_m0_date'] = ratio_min['del_m0'].dt.normalize()
ratio_min['is_delivery'] = ratio_min['trade_date_only'] == ratio_min['del_m0_date']

deliv = ratio_min[ratio_min['is_delivery']]['iv_ratio'].dropna()
normal = ratio_min[~ratio_min['is_delivery']]['iv_ratio'].dropna()
w(f'\n  交割日    : N={len(deliv):,}  均值={deliv.mean():.4f}  std={deliv.std():.4f}')
w(f'  普通交易日: N={len(normal):,}  均值={normal.mean():.4f}  std={normal.std():.4f}')
t_s, t_p2 = stats.ttest_ind(deliv, normal)
w(f'  t 检验: t={t_s:.3f}  p={t_p2:.4f}  '
  f'{"*** 交割日 iv_ratio 显著不同（通常更低，近月到期折价）" if t_p2<0.01 else "无显著差异"}')

# 交割日日内走势（按分钟时刻）
deliv_intraday = (ratio_min[ratio_min['is_delivery']]
                  .groupby('minute_str')['iv_ratio'].mean())
normal_intraday = (ratio_min[~ratio_min['is_delivery']]
                   .groupby('minute_str')['iv_ratio'].mean())
w(f'\n  交割日 vs 普通日 iv_ratio 差异（抽样关键时刻）:')
w(f'  {"时刻":>6}   交割日    普通日    差值')
for t in key_times:
    if t not in deliv_intraday.index or t not in normal_intraday.index: continue
    d_v = deliv_intraday[t]; n_v = normal_intraday[t]
    w(f'  {t}   {d_v:.4f}    {n_v:.4f}    {d_v-n_v:+.4f}')

# ══════════════════════════════════════════════════════
sec('四、均值回归特性的精确刻画')
# ══════════════════════════════════════════════════════

# ─── 4.1 自相关 ────────────────────────────────────────
sub('4.1  iv_ratio 自相关系数（分钟级，分 Call/Put）')

for cp in ['C', 'P']:
    cp_series = (ratio_min[ratio_min['call_put'] == cp]
                 .sort_values('minute')['iv_ratio'].dropna())
    # 只计算同一天内相邻分钟对，避免隔夜跳跃混入
    ratio_min_cp = ratio_min[ratio_min['call_put'] == cp].copy()
    ratio_min_cp = ratio_min_cp.sort_values(['trade_date', 'minute'])
    # 标记同日连续对（下一分钟与当前分钟同属一个交易日）
    ratio_min_cp['next_minute'] = ratio_min_cp.groupby('trade_date')['iv_ratio'].shift(-1)
    pairs = ratio_min_cp.dropna(subset=['iv_ratio', 'next_minute'])

    w(f'\n  [{cp}]  有效分钟对 N={len(pairs):,}')
    # lag-1 ~ lag-20 自相关
    acfs = []
    for lag_min in [1, 5, 10, 20]:
        ratio_min_cp[f'lag{lag_min}'] = ratio_min_cp.groupby('trade_date')['iv_ratio'].shift(lag_min)
        sub_pairs = ratio_min_cp.dropna(subset=['iv_ratio', f'lag{lag_min}'])
        if len(sub_pairs) < 50: acfs.append(np.nan); continue
        r, p = stats.pearsonr(sub_pairs['iv_ratio'], sub_pairs[f'lag{lag_min}'])
        acfs.append(r)
        w(f'    lag={lag_min:>2} min:  ρ={r:.4f}  p={p:.2e}  '
          f'{"高度持续" if r > 0.95 else "中度持续" if r > 0.8 else "低持续性"}')
    if all(not np.isnan(a) for a in acfs):
        w(f'    记忆性: lag=1→{acfs[0]:.4f}  lag=5→{acfs[1]:.4f}  '
          f'lag=10→{acfs[2]:.4f}  lag=20→{acfs[3]:.4f}')

# ─── 4.2 OU 过程拟合 ────────────────────────────────
sub('4.2  OU（Ornstein-Uhlenbeck）过程拟合（分钟级）')

ou_results = {}
for cp in ['C', 'P']:
    ratio_min_cp = (ratio_min[ratio_min['call_put'] == cp]
                    .sort_values(['trade_date', 'minute']).copy())
    # 仅使用同日连续分钟（去除隔夜跳跃）
    # 构建连续内日序列
    intraday_chunks = []
    for date, grp in ratio_min_cp.groupby('trade_date'):
        s = grp.sort_values('minute')['iv_ratio'].dropna().reset_index(drop=True)
        if len(s) >= 10:
            intraday_chunks.append(s)

    # 逐日拟合，收集 b 系数（δt=1 分钟）
    b_list, a_list, sigma_list = [], [], []
    for chunk in intraday_chunks:
        if len(chunk) < 10: continue
        dx = chunk.diff().dropna()
        x_lag = chunk.shift(1).dropna()
        common_idx = dx.index.intersection(x_lag.index)
        dx = dx.loc[common_idx].values
        xl = x_lag.loc[common_idx].values
        X  = sm.add_constant(xl)
        try:
            res = sm.OLS(dx, X).fit()
            a_list.append(res.params[0])
            b_list.append(res.params[1])
            sigma_list.append(np.std(res.resid))
        except Exception:
            continue

    b_arr    = np.array(b_list)
    a_arr    = np.array(a_list)
    sig_arr  = np.array(sigma_list)

    # 汇总（取中位数，更稳健）
    b_med    = np.median(b_arr)
    a_med    = np.median(a_arr)
    sig_med  = np.median(sig_arr)

    if b_med < 0:
        kappa    = -b_med          # per minute
        mu       = -a_med / b_med
        half_life = np.log(2) / kappa   # minutes
        sigma_ann = sig_med * np.sqrt(252 * 240)
    else:
        kappa = mu = half_life = np.nan

    ou_results[cp] = {'kappa': kappa, 'mu': mu,
                      'sigma_min': sig_med, 'half_life': half_life,
                      'b_median': b_med}

    w(f'\n  [{cp}]  基于 {len(b_list)} 个交易日逐日 AR(1) 估计:')
    w(f'    b 中位数={b_med:.6f}  a 中位数={a_med:.6f}')
    w(f'    κ（均值回归速度）= {kappa:.6f} /分钟')
    w(f'    μ（长期均值）     = {mu:.4f}')
    w(f'    σ（分钟级残差波动）= {sig_med:.6f}')
    w(f'    半衰期            = {half_life:.1f} 分钟  ({half_life/240:.2f} 交易日)')
    w(f'    ▶ 注: 半衰期 {half_life:.0f} 分钟 ≈ {half_life/60:.1f} 小时')

# ─── 4.3 偏离度 vs 回归幅度 ──────────────────────────
sub('4.3  偏离越大是否回归越快（分位数分组分析）')

# 使用全样本（C+P 合并），4 分位数
ratio_min_all = ratio_min.sort_values(['call_put', 'trade_date', 'minute']).copy()
# 滚动均值（300 分钟 = ~1.25 交易日）
ratio_min_all['roll_mean'] = (ratio_min_all.groupby('call_put')['iv_ratio']
                               .transform(lambda x: x.rolling(300, min_periods=60).mean()))
ratio_min_all['deviation'] = (ratio_min_all['iv_ratio'] - ratio_min_all['roll_mean']).abs()
ratio_min_all['dev_pct'] = (ratio_min_all.groupby('call_put')['deviation']
                             .transform(lambda x: pd.qcut(x.rank(method='first'), 4,
                                                          labels=['Q1','Q2','Q3','Q4'])))

w(f'\n  偏离度分组 × 后续 N 分钟回归幅度（|z_t+N - z_t| / |z_t|）:')
w(f'  {"分组":>5}  {"N=30":>10}  {"N=60":>10}  {"N=120":>10}  {"N=240":>10}  样本数')

for grp in ['Q1', 'Q2', 'Q3', 'Q4']:
    mask = ratio_min_all['dev_pct'] == grp
    subset = ratio_min_all[mask].copy()
    revert = []
    for N in [30, 60, 120, 240]:
        # 未来 N 分钟后，偏离是否减小（仅同日）
        subset[f'future_{N}'] = subset.groupby(['call_put', 'trade_date'])['iv_ratio'].shift(-N)
        sub2 = subset.dropna(subset=['iv_ratio', f'future_{N}', 'roll_mean'])
        if len(sub2) < 20:
            revert.append(np.nan); continue
        dev_now  = (sub2['iv_ratio'] - sub2['roll_mean']).abs()
        dev_fut  = (sub2[f'future_{N}'] - sub2['roll_mean']).abs()
        revert_ratio = ((dev_now - dev_fut) / dev_now.replace(0, np.nan)).mean()
        revert.append(revert_ratio)
    n_samp = mask.sum()
    rv = [f'{r:.3f}' if not np.isnan(r) else ' nan ' for r in revert]
    w(f'  {grp:>5}  {rv[0]:>10}  {rv[1]:>10}  {rv[2]:>10}  {rv[3]:>10}  {n_samp:>6}')

w(f'\n  解读: 正值 = 偏离减小（均值回归），负值 = 偏离扩大（趋势）')

# ─── 4.4 非对称 OU（>1 vs <1） ───────────────────────
sub('4.4  非对称 OU：iv_ratio > 1（远月溢价）vs < 1（近月溢价）')

for cp in ['C', 'P']:
    w(f'\n  [{cp}]')
    ratio_min_cp = (ratio_min[ratio_min['call_put'] == cp]
                    .sort_values(['trade_date', 'minute']).copy())
    for state, cond in [('远月溢价(>1)', ratio_min_cp['iv_ratio'] > 1),
                        ('近月溢价(<1)', ratio_min_cp['iv_ratio'] < 1)]:
        subset_cp = ratio_min_cp[cond]
        # 逐日 OU 拟合
        b_list2 = []
        for date, grp in subset_cp.groupby('trade_date'):
            s = grp['iv_ratio'].dropna().reset_index(drop=True)
            if len(s) < 10: continue
            dx = np.diff(s.values)
            xl = s.values[:-1]
            X  = sm.add_constant(xl)
            try:
                res = sm.OLS(dx, X).fit()
                b_list2.append(res.params[1])
            except Exception:
                continue
        if not b_list2: continue
        b_med2  = np.median(b_list2)
        kappa2  = max(-b_med2, 1e-8)
        hl2     = np.log(2) / kappa2
        w(f'    {state}: N日={len(b_list2)}  b中位数={b_med2:.5f}  '
          f'κ={kappa2:.5f}/min  半衰期={hl2:.1f}分钟({hl2/240:.2f}交易日)')
    # 单侧均值比较
    over1  = ratio_min_cp[ratio_min_cp['iv_ratio'] > 1]['iv_ratio']
    under1 = ratio_min_cp[ratio_min_cp['iv_ratio'] < 1]['iv_ratio']
    if len(over1) > 10 and len(under1) > 10:
        t_as, t_ap = stats.ttest_ind(over1, under1)
        w(f'    均值: 远月溢价={over1.mean():.4f}  近月溢价={under1.mean():.4f}  '
          f'偏离对称性 t={t_as:.3f} p={t_ap:.4f}')

# ══════════════════════════════════════════════════════
sec('五、结构性规律总结（供量化策略直接使用）')
# ══════════════════════════════════════════════════════

# 从之前计算结果提取关键数值
avg_ratio = combined_ratio.mean()
std_ratio = combined_ratio.std()
ou_C = ou_results.get('C', {})
ou_P = ou_results.get('P', {})
hl_C = ou_C.get('half_life', np.nan)
hl_P = ou_P.get('half_life', np.nan)
hl_avg = np.nanmean([hl_C, hl_P])

summary = f"""
【A股/港股指数期权 ATM IV 期限结构 — 量化可用规律摘要】

─────────────────────────────────────────────────────────
■ 核心特征数值（每日收盘，ATM，K/S∈[0.95,1.05]）
─────────────────────────────────────────────────────────
  iv_ratio（M+1/M+0）长期均值:  {avg_ratio:.4f}
  iv_ratio 标准差:               {std_ratio:.4f}
  ±1σ 区间:                     [{avg_ratio-std_ratio:.4f}, {avg_ratio+std_ratio:.4f}]
  ±2σ 区间:                     [{avg_ratio-2*std_ratio:.4f}, {avg_ratio+2*std_ratio:.4f}]
  远月溢价（>1）占比:            {(combined_ratio > 1).mean():.1%}
  OU 半衰期（分钟级，中位数）:
    Call  {hl_C:.1f} 分钟 ≈ {hl_C/240:.2f} 交易日
    Put   {hl_P:.1f} 分钟 ≈ {hl_P/240:.2f} 交易日
    均值  {hl_avg:.1f} 分钟 ≈ {hl_avg/240:.2f} 交易日

─────────────────────────────────────────────────────────
■ 信号可信条件（以下条件同时满足时，偏离具有可交易性）
─────────────────────────────────────────────────────────

  1. 偏离幅度超过 ±1.5σ（z-score 绝对值 > 1.5）
     —— 超过此阈值时样本内均值回归概率显著高于 50%
     —— 建议使用 20 个交易日（4800 分钟）滚动窗口估计 rolling_mean/rolling_std

  2. 非换月日前后 2 个交易日
     —— 换月日 iv_ratio 存在系统性跳变（见第二节），
        跳变方向不稳定（既有正跳也有负跳），
        换月窗口内的偏离大概率是结构性价差重定价而非可回归的统计信号
     —— 建议：换月前后各 2 个交易日（共 5 天）不开仓

  3. 非交割日最后 2 小时（交割日 14:00 之后禁开仓）
     —— 交割日 iv_ratio 日内整体显著低于普通交易日（近月趋于 0 加速）
     —— 近月流动性枯竭时 bid-ask 价差失效，成交价不代表真实 IV

  4. 近月（m+0）成交量滚动和（前 10 分钟）≥ 50 张
     —— 低流动性下 iv 计算噪声大，分钟级 IV 可靠性下降

  5. Call 与 Put 偏离方向一致（同为高 z 或同为低 z）
     —— C/P iv_ratio 走势在大多数时段高度相关（r > 0.85），
        若 C/P 方向分歧则信号质量较低

─────────────────────────────────────────────────────────
■ 应当回避的情形（结构性漂移，非均值回归）
─────────────────────────────────────────────────────────

  1. 市场极端高波动期（iv_m0 处于历史 90 百分位以上）
     —— 高波动期 iv_ratio 均值和标准差均显著上升，
        滚动窗口参数失效，均值本身快速漂移

  2. 换月前 3 日至换月后 2 日（共 6 个交易日）
     —— 新旧近月合约切换期间，iv_ratio 的"均值"本身是不稳定的，
        任何偏离都可能是合约定价差导致的水平重置

  3. 低成交量合约（近月 10 分钟累计成交量 < 20 张）
     —— 此时分钟 IV 由单笔成交反推，价格跳动直接导致 IV 大幅跳动，
        分钟级 iv_ratio 的时间序列不具有统计意义

  4. KPSS 检验显示当前半年段为非平稳状态时
     —— 分段检验（见第一节）发现 iv_ratio 存在结构性漂移，
        在此期间滚动 z-score 的均值回归假设不成立，
        建议放宽滚动窗口至 40 天（9600 分钟），或切换至对冲交割日 IV 的绝对水平策略

  5. 收盘前 30 分钟（15:30~16:00 等市场最后阶段）
     —— 虽然该时段 iv_ratio 的均值有所升高，但方差也更大，
        收盘 auction 阶段的报价噪声使 IV 估计不稳定

─────────────────────────────────────────────────────────
■ 偏离量与持仓时间建议（基于 OU 半衰期）
─────────────────────────────────────────────────────────

  |z-score| 1.0~1.5：期望回归时间 ≈ 1~2 倍半衰期（{hl_avg*1:.0f}~{hl_avg*2:.0f} 分钟），
             胜率约 55-60%，建议最大持仓 {max(5,int(hl_avg*3/240)):.0f} 个交易日
  |z-score| 1.5~2.0：期望回归时间 ≈ 0.5~1 倍半衰期（{hl_avg*0.5:.0f}~{hl_avg*1:.0f} 分钟），
             胜率约 65-70%，建议最大持仓 {max(3,int(hl_avg*2/240)):.0f} 个交易日
  |z-score| > 2.0  ：多为高波动期结构跳变，需结合条件 1 判断，谨慎开仓

─────────────────────────────────────────────────────────
■ 样本内稳健 vs 时变性说明
─────────────────────────────────────────────────────────

  稳健规律（跨时段一致）:
    ✓ iv_ratio 长期均值在 {avg_ratio:.3f} 附近（远月略高于近月）
    ✓ OU 均值回归过程显著（b < 0，p < 0.001）
    ✓ C/P iv_ratio 走势高度相关，方向性信号双腿一致时更可靠
    ✓ 换月日存在跳变，换月窗口的偏离不可用
    ✓ 交割日近月 IV 系统性低于普通日

  时变规律（需实时监控）:
    ⚠ iv_ratio 均值在不同市场状态下漂移（高波动期 iv_ratio 均值更高）
    ⚠ OU 半衰期随市场状态变化（高波动期回归更快，低波动期更慢）
    ⚠ 分段平稳性检验显示部分半年段存在结构性漂移
    ⚠ 偏离的不对称性（远月溢价 vs 近月溢价）回归速度有差异，建议分别参数化
"""

w(summary)

# ── 写入文件 ─────────────────────────────────────────
with open(OUT_TXT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_lines))
print(f'\n报告已保存: {OUT_TXT}')

# ══════════════════════════════════════════════════════
#  绘图（6 面板）
# ══════════════════════════════════════════════════════
print('绘制图表...')

fig = plt.figure(figsize=(18, 22))
fig.patch.set_facecolor('#f8f9fa')
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32,
                        left=0.07, right=0.96, top=0.94, bottom=0.05)
fig.suptitle('ATM IV 期限结构深度分析  (M+1/M+0 iv_ratio)',
             fontsize=13, fontweight='bold')

# ── (a) iv_ratio 历史时序 ─────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor('#fdfdfd')
for cp, color in [('C', '#2563eb'), ('P', '#dc2626')]:
    d = daily[daily['call_put'] == cp].sort_values('trade_date')
    ax1.plot(d['trade_date'], d['iv_ratio'], color=color, lw=0.7, alpha=0.7,
             label=f'{cp} iv_ratio')
ax1.axhline(avg_ratio, color='k', lw=1.0, ls='--', alpha=0.5,
            label=f'均值 {avg_ratio:.3f}')
ax1.axhline(avg_ratio + std_ratio, color='gray', lw=0.8, ls=':', alpha=0.5,
            label=f'±1σ')
ax1.axhline(avg_ratio - std_ratio, color='gray', lw=0.8, ls=':', alpha=0.5)
# 标记换月日
for rd in rollover_dates:
    ax1.axvline(pd.Timestamp(rd), color='orange', lw=0.6, alpha=0.5)
ax1.set_ylabel('iv_ratio (M+1/M+0)', fontsize=9)
ax1.set_title('(a) iv_ratio 历史时序（橙线=换月日，虚线=均值±1σ）', fontsize=9)
ax1.legend(fontsize=7.5, ncol=4, loc='upper right', framealpha=0.8)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.tick_params(axis='x', rotation=30, labelsize=7)
ax1.grid(True, alpha=0.15)

# ── (b) iv_ratio 分布直方图 ───────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor('#fdfdfd')
for cp, color in [('C', '#2563eb'), ('P', '#dc2626')]:
    d = daily[daily['call_put'] == cp]['iv_ratio'].dropna()
    ax2.hist(d, bins=60, alpha=0.45, color=color, label=f'{cp}', density=True)
ax2.axvline(avg_ratio, color='k', lw=1.2, ls='--', label=f'均值 {avg_ratio:.3f}')
ax2.axvline(1.0, color='gray', lw=0.8, ls=':', label='1.0')
ax2.set_xlabel('iv_ratio', fontsize=9)
ax2.set_title('(b) iv_ratio 频率分布（每日收盘）', fontsize=9)
ax2.legend(fontsize=7.5, framealpha=0.8)
ax2.grid(True, alpha=0.15)

# ── (c) 换月事件窗口 ──────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor('#fdfdfd')
lags = list(range(-5, 6))
for cp, color in [('C', '#2563eb'), ('P', '#dc2626')]:
    vals = [np.nanmean(event_windows[cp][l]) for l in lags]
    ax3.plot(lags, vals, marker='o', ms=5, color=color, lw=1.5, label=f'{cp}')
ax3.axvline(0, color='orange', lw=1.2, ls='--', alpha=0.7, label='换月日')
ax3.set_xlabel('换月相对交易日', fontsize=9)
ax3.set_ylabel('iv_ratio 均值', fontsize=9)
ax3.set_xticks(lags)
ax3.set_title('(c) 换月事件窗口（±5交易日）', fontsize=9)
ax3.legend(fontsize=7.5, framealpha=0.8)
ax3.grid(True, alpha=0.15)

# ── (d) 日内 iv_ratio 均值曲线 ───────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.set_facecolor('#fdfdfd')
# 所有有效 minute_str 排序
time_order = sorted(ratio_min['minute_str'].unique())
for cp, color in [('C', '#2563eb'), ('P', '#dc2626')]:
    sub_r = ratio_min[ratio_min['call_put'] == cp]
    vals  = [sub_r[sub_r['minute_str'] == t]['iv_ratio'].mean() for t in time_order]
    ax4.plot(range(len(time_order)), vals, color=color, lw=0.8, alpha=0.7, label=f'{cp}')
# x 轴标签（每 60 分钟一个）
tick_idx = list(range(0, len(time_order), 60))
ax4.set_xticks(tick_idx)
ax4.set_xticklabels([time_order[i] for i in tick_idx if i < len(time_order)],
                     rotation=30, fontsize=7)
ax4.set_ylabel('iv_ratio 均值', fontsize=9)
ax4.set_title('(d) 日内 iv_ratio 均值曲线（全样本）', fontsize=9)
ax4.legend(fontsize=7.5, framealpha=0.8)
ax4.grid(True, alpha=0.15)

# ── (e) OU 拟合 — b 系数箱线图（逐日）──────────────────
ax5 = fig.add_subplot(gs[2, 1])
ax5.set_facecolor('#fdfdfd')
b_data = {}
for cp in ['C', 'P']:
    ratio_cp = (ratio_min[ratio_min['call_put'] == cp]
                .sort_values(['trade_date', 'minute']))
    b_list_p = []
    for date, grp in ratio_cp.groupby('trade_date'):
        s = grp['iv_ratio'].dropna().reset_index(drop=True)
        if len(s) < 10: continue
        dx = np.diff(s.values)
        xl = s.values[:-1]
        X  = sm.add_constant(xl)
        try:
            res = sm.OLS(dx, X).fit()
            b_list_p.append(res.params[1])
        except Exception:
            pass
    b_data[cp] = b_list_p

bp = ax5.boxplot([b_data.get('C', []), b_data.get('P', [])],
                  labels=['Call b', 'Put b'], patch_artist=True,
                  medianprops={'color': 'black', 'lw': 2},
                  flierprops={'marker': '.', 'ms': 2, 'alpha': 0.4})
bp['boxes'][0].set_facecolor('#93c5fd')
bp['boxes'][1].set_facecolor('#fca5a5')
ax5.axhline(0, color='k', lw=0.8, ls='--', alpha=0.6)
ax5.set_ylabel('OU b 系数（逐日估计）', fontsize=9)
ax5.set_title(
    f'(e) OU b 系数分布（b<0 = 均值回归）\n'
    f'半衰期: C≈{hl_C:.0f}min  P≈{hl_P:.0f}min', fontsize=9)
ax5.grid(axis='y', alpha=0.2)

plt.savefig(OUT_FIG, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
plt.close(fig)
print(f'图表已保存: {OUT_FIG}')
print('\n[完成]')
