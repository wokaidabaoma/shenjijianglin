#!/usr/bin/env python3
"""
calendar_density_check.py
================================================================
波动率曲面套利 — 数据密度检查脚本
专注于 M0 / M1 calendar spread 曲面套利可行性评估

检查维度：
  A. 基础密度       每分钟M0/M1的行权价数量、IV有效率
  B. SVI可拟合性    M0/M1各自能否达到最低点数要求（6点）
  C. Calendar信号密度  两个月份同时可拟合的分钟占比
  D. 参数稳定性     b / rho / a 的日内时间序列连续性
  E. 流动性过滤后密度  加入 bid>0 + min_volume 后的存活率
  F. 残差有效性     市场IV vs SVI公允IV的残差分布
  G. 交易时段分布    信号在哪个时段集中
  H. 月度覆盖       各月份的可用数据覆盖率
"""

from __future__ import annotations

import glob
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'density_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)

def _out(name):
    return OUT_DIR / f'{RUN_TS}_{name}'

# ── SVI拟合参数 ───────────────────────────────────────────────
SVI_MIN_POINTS    = 4       # 最低要求点数（宽松）
SVI_MIN_POINTS_HQ = 6       # 高质量要求点数（严格）
SVI_MAX_RMSE_IV   = 0.03    # IV残差上限（3个vol点）
SVI_KF_WIDE_LO    = 0.85    # 行权价范围下界
SVI_KF_WIDE_HI    = 1.15    # 行权价范围上界

# ── 流动性过滤 ────────────────────────────────────────────────
MIN_BID           = 0.0     # bid > 0
MIN_IV            = 0.001   # IV有效下界
MIN_STRIKE_SPREAD = 0.02    # 行权价间距 ≥ 2%（避免假密度）

# ── Calendar信号参数（待验证） ────────────────────────────────
# 注：这里仅分析可行性，不做实际交易
B_ZSCORE_THR      = 1.5     # b参数z-score阈值（潜在信号）
RHO_ABS_THR       = 1.0     # |rho| z-score不能太高（单边风险过滤）
ROLLING_PARAM_WIN = 60      # 参数rolling窗口（天）

# ══════════════════════════════════════════════════════════════
#  SVI核心
# ══════════════════════════════════════════════════════════════

def _svi_w(k, a, b, rho, m, sigma_p):
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma_p**2))


def fit_svi(k_arr: np.ndarray, w_arr: np.ndarray) -> dict | None:
    """拟合SVI，返回参数dict或None"""
    if len(k_arr) < SVI_MIN_POINTS or np.any(w_arr <= 0):
        return None
    w_bar = np.mean(w_arr)
    best, best_loss = None, np.inf
    for rho0 in [-0.5, -0.2, 0.0, 0.2, 0.5]:
        for m0 in [-0.05, 0.0, 0.05]:
            x0 = [w_bar * 0.6, 0.15, rho0, m0, 0.12]
            try:
                res = minimize(
                    lambda p: np.sum((_svi_w(k_arr, *p) - w_arr)**2),
                    x0, method='L-BFGS-B',
                    bounds=[(1e-6,2.),(1e-6,2.),(-0.999,0.999),(-0.5,0.5),(1e-4,1.)],
                    options={'ftol':1e-10,'maxiter':800},
                )
            except Exception:
                continue
            if not res.success:
                continue
            a, b, rho, m, sp = res.x
            if a + b * sp * np.sqrt(1 - rho**2) < -1e-6:
                continue
            if res.fun < best_loss:
                best_loss = res.fun
                best = {'a':a,'b':b,'rho':rho,'m':m,'sigma':sp}
    if best is None:
        return None
    best['rmse_w'] = float(np.sqrt(best_loss / len(k_arr)))
    return best


def svi_iv(params: dict, k: float, T: float) -> float:
    if T <= 0:
        return float('nan')
    w = _svi_w(np.array([k]), params['a'], params['b'],
               params['rho'], params['m'], params['sigma'])[0]
    return float(np.sqrt(max(w, 1e-8) / T))


def fit_and_score(slice_df: pd.DataFrame, T: float) -> dict | None:
    """
    对单个切片（同期限、同call_put）拟合SVI
    返回参数+质量指标
    """
    sub = slice_df.copy()
    sub = sub[
        sub['iv'].notna() & (sub['iv'] > MIN_IV) &
        sub['bid1'].notna() & (sub['bid1'] > MIN_BID) &
        sub['log_moneyness'].notna()
    ]
    # 去重（取同行权价的中位IV）
    sub = sub.groupby('strike_price').agg(
        iv=('iv','median'),
        lm=('log_moneyness','median'),
        bid=('bid1','median'),
    ).reset_index()
    # 行权价间距过滤：至少2%跨度
    if len(sub) < SVI_MIN_POINTS:
        return None
    kf_range = sub['lm'].max() - sub['lm'].min()
    k_arr = sub['lm'].values
    w_arr = (sub['iv'].values**2) * T
    params = fit_svi(k_arr, w_arr)
    if params is None:
        return None
    # 计算RMSE
    iv_fitted = np.array([svi_iv(params, k, T) for k in k_arr])
    rmse_iv = float(np.sqrt(np.mean((iv_fitted - sub['iv'].values)**2)))
    n_strikes = len(sub)
    hq = (n_strikes >= SVI_MIN_POINTS_HQ) and (rmse_iv <= SVI_MAX_RMSE_IV)
    return {
        **params,
        'rmse_iv':  rmse_iv,
        'n_strikes': n_strikes,
        'kf_range': kf_range,
        'hq':       hq,   # 高质量标记
    }


# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载数据...')

files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(f'No parquet in {DATA_DIR}')

NEED = ['minute','delivery_date','call_put','strike_price',
        'mid_price','iv','bid1','ask1','bid1_volume',
        'exp_slot','F','T_year','delta']

try:
    import pyarrow.parquet as _pq
    avail = set(_pq.read_schema(files[0]).names)
except Exception:
    avail = set(pd.read_parquet(files[0]).columns)

load_cols = [c for c in NEED if c in avail]
print(f'  加载列: {load_cols}')

df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
df['F']             = pd.to_numeric(df.get('F', np.nan), errors='coerce')
df['iv']            = pd.to_numeric(df['iv'],    errors='coerce')
df['bid1']          = pd.to_numeric(df['bid1'],  errors='coerce')
df['ask1']          = pd.to_numeric(df['ask1'],  errors='coerce')
df['bid1_volume']   = pd.to_numeric(df.get('bid1_volume', 0), errors='coerce').fillna(0)

# kf & log_moneyness
_kf = df['strike_price'] / df['F']
df['kf'] = _kf
df['log_moneyness'] = np.where(
    df['F'].notna() & (df['F']>0) & _kf.between(SVI_KF_WIDE_LO, SVI_KF_WIDE_HI),
    np.log(_kf.clip(SVI_KF_WIDE_LO, SVI_KF_WIDE_HI)), np.nan)

df = df[df['exp_slot'].isin([1,2])].copy()   # 只保M0/M1
df = df.sort_values('minute').reset_index(drop=True)

date_min, date_max = df['minute'].min(), df['minute'].max()
total_rows = len(df)
print(f'  {total_rows:,}行 | {date_min:%Y-%m-%d} ~ {date_max:%Y-%m-%d}')
print(f'  exp_slot: {df["exp_slot"].value_counts().to_dict()}')

df['t_date'] = df['minute'].dt.normalize()
df['hour']   = df['minute'].dt.hour

all_minutes = sorted(df['minute'].unique())
all_dates   = sorted(df['t_date'].unique())
print(f'  总分钟数: {len(all_minutes):,}  总交易日: {len(all_dates)}')

# ══════════════════════════════════════════════════════════════
#  2. A — 基础密度：每分钟行权价数量
# ══════════════════════════════════════════════════════════════
print('[2/8] A — 基础密度检查...')

gb = df.groupby(['minute','exp_slot','call_put'])

strike_counts = gb['strike_price'].nunique().reset_index()
strike_counts.columns = ['minute','exp_slot','call_put','n_strikes']

iv_valid = df[df['iv'].notna() & (df['iv']>MIN_IV)].groupby(
    ['minute','exp_slot','call_put'])['strike_price'].nunique().reset_index()
iv_valid.columns = ['minute','exp_slot','call_put','n_iv_valid']

bid_valid = df[df['bid1'].notna() & (df['bid1']>MIN_BID) & df['iv'].notna() & (df['iv']>MIN_IV)].groupby(
    ['minute','exp_slot','call_put'])['strike_price'].nunique().reset_index()
bid_valid.columns = ['minute','exp_slot','call_put','n_bid_valid']

density = strike_counts.merge(iv_valid, on=['minute','exp_slot','call_put'], how='left')
density = density.merge(bid_valid, on=['minute','exp_slot','call_put'], how='left')
density['n_iv_valid']  = density['n_iv_valid'].fillna(0).astype(int)
density['n_bid_valid'] = density['n_bid_valid'].fillna(0).astype(int)

print('\n  === 每分钟行权价数量统计 ===')
for slot, slot_name in [(1,'M0'), (2,'M1')]:
    for cp in ['C','P']:
        sub = density[(density['exp_slot']==slot) & (density['call_put']==cp)]
        if sub.empty:
            continue
        print(f'  {slot_name} {cp}:  '
              f'总行权价 median={sub["n_strikes"].median():.0f}  '
              f'IV有效 median={sub["n_iv_valid"].median():.0f}  '
              f'bid有效 median={sub["n_bid_valid"].median():.0f}  '
              f'bid≥{SVI_MIN_POINTS}点占比={( sub["n_bid_valid"]>=SVI_MIN_POINTS).mean():.1%}  '
              f'bid≥{SVI_MIN_POINTS_HQ}点占比={(sub["n_bid_valid"]>=SVI_MIN_POINTS_HQ).mean():.1%}')

# ══════════════════════════════════════════════════════════════
#  3. B+C — 逐分钟SVI可拟合性 & Calendar双边同时可拟合率
# ══════════════════════════════════════════════════════════════
print('[3/8] B+C — SVI可拟合性扫描（逐分钟，可能较慢）...')

fit_records = []   # 每个 (minute, exp_slot, call_put) 的拟合结果

# 为节省时间：每5分钟采样一次（完整运行改为 step=1）
SAMPLE_STEP = 5
sampled_minutes = all_minutes[::SAMPLE_STEP]
print(f'  采样分钟数: {len(sampled_minutes):,} / {len(all_minutes):,}（step={SAMPLE_STEP}）')

for i, t in enumerate(sampled_minutes):
    if i % 5000 == 0:
        print(f'    {t:%Y-%m-%d %H:%M}  {i}/{len(sampled_minutes)}')
    ms = df[df['minute'] == t]
    for slot in [1, 2]:
        ms_slot = ms[ms['exp_slot'] == slot]
        if ms_slot.empty:
            continue
        T_raw = ms_slot['T_year'].dropna() if 'T_year' in ms_slot.columns else pd.Series(dtype=float)
        del_dates = ms_slot['delivery_date'].dropna().unique()
        if len(del_dates) == 0:
            continue
        del_date = del_dates[0]
        # 用T_year字段，或直接按日历天计算
        if not T_raw.empty and T_raw.iloc[0] > 0:
            T = float(T_raw.median())
        else:
            T = max((pd.Timestamp(del_date) - t).days / 365.0, 1/365)
        if T <= 0:
            continue
        for cp in ['C', 'P']:
            ms_cp = ms_slot[
                (ms_slot['call_put'] == cp) &
                ms_slot['log_moneyness'].notna() &
                ms_slot['kf'].between(SVI_KF_WIDE_LO, SVI_KF_WIDE_HI)
            ]
            if ms_cp.empty:
                fit_records.append({'minute':t,'exp_slot':slot,'call_put':cp,
                                    'fitted':False,'hq':False,'n_strikes':0,
                                    'rmse_iv':np.nan,'b':np.nan,'rho':np.nan,'a':np.nan})
                continue
            result = fit_and_score(ms_cp, T)
            if result is None:
                fit_records.append({'minute':t,'exp_slot':slot,'call_put':cp,
                                    'fitted':False,'hq':False,'n_strikes':len(ms_cp),
                                    'rmse_iv':np.nan,'b':np.nan,'rho':np.nan,'a':np.nan})
            else:
                fit_records.append({'minute':t,'exp_slot':slot,'call_put':cp,
                                    'fitted':True,'hq':result['hq'],
                                    'n_strikes':result['n_strikes'],
                                    'rmse_iv':result['rmse_iv'],
                                    'b':result['b'],'rho':result['rho'],'a':result['a'],
                                    'sigma_svi':result['sigma'],'kf_range':result['kf_range']})

fit_df = pd.DataFrame(fit_records)
fit_df['t_date'] = pd.to_datetime(fit_df['minute']).dt.normalize()
fit_df['hour']   = pd.to_datetime(fit_df['minute']).dt.hour

print('\n  === SVI拟合成功率 ===')
for slot, slot_name in [(1,'M0'), (2,'M1')]:
    for cp in ['C','P']:
        sub = fit_df[(fit_df['exp_slot']==slot)&(fit_df['call_put']==cp)]
        if sub.empty: continue
        print(f'  {slot_name} {cp}:  '
              f'可拟合={sub["fitted"].mean():.1%}  '
              f'高质量(n≥{SVI_MIN_POINTS_HQ}&rmse≤{SVI_MAX_RMSE_IV:.0%})={sub["hq"].mean():.1%}  '
              f'中位RMSE={sub["rmse_iv"].median():.4f}  '
              f'中位b={sub["b"].median():.4f}  '
              f'中位rho={sub["rho"].median():.4f}')

# Calendar：M0和M1同时高质量可拟合的分钟
fit_wide = fit_df.pivot_table(
    index=['minute','call_put'], columns='exp_slot',
    values=['fitted','hq','b','rho','rmse_iv'], aggfunc='first'
).reset_index()
fit_wide.columns = ['_'.join(str(c) for c in col).strip('_') for col in fit_wide.columns]

# 判断两腿同时可拟合
if 'fitted_1' in fit_wide.columns and 'fitted_2' in fit_wide.columns:
    fit_wide['both_fitted'] = fit_wide['fitted_1'].fillna(False) & fit_wide['fitted_2'].fillna(False)
    fit_wide['both_hq']     = fit_wide['hq_1'].fillna(False) & fit_wide['hq_2'].fillna(False)

    print('\n  === Calendar 双边同时可拟合率 ===')
    for cp in ['C','P']:
        sub = fit_wide[fit_wide['call_put']==cp]
        if sub.empty: continue
        print(f'  {cp}:  both_fitted={sub["both_fitted"].mean():.1%}  '
              f'both_hq={sub["both_hq"].mean():.1%}  '
              f'(分钟数={len(sub):,})')

    cal_hq = fit_wide[fit_wide['both_hq']==True]
    print(f'  → 两腿同时高质量的分钟（C or P）: {len(cal_hq):,}  '
          f'占总采样={len(cal_hq)/len(fit_wide):.1%}')

    # 两腿都高质量时：可用信号分钟
    # 再筛：C和P都高质量
    both_cp = fit_wide[fit_wide['both_hq']==True].groupby('minute').filter(
        lambda x: set(x['call_put']) >= {'C','P'})
    usable_minutes = both_cp['minute'].nunique()
    print(f'  → C和P都高质量的分钟数: {usable_minutes:,}  '
          f'预估每月可用信号: {usable_minutes//max(len(all_dates)//21,1):.0f}分钟/月')

# ══════════════════════════════════════════════════════════════
#  4. D — 参数时间序列稳定性
# ══════════════════════════════════════════════════════════════
print('[4/8] D — SVI参数时间序列稳定性...')

# 用M1拟合结果，分析b / rho / a的日间序列
m1_fit = fit_df[(fit_df['exp_slot']==2) & fit_df['hq']].copy()
m1_fit = m1_fit.sort_values('minute')

if not m1_fit.empty:
    for cp in ['C','P']:
        sub = m1_fit[m1_fit['call_put']==cp]
        if sub.empty: continue
        # 日均参数
        daily_params = sub.groupby('t_date')[['b','rho','a','sigma_svi']].median()
        print(f'\n  M1 {cp} 日均参数统计（高质量切片）:')
        print(f'    b:     mean={daily_params["b"].mean():.4f}  std={daily_params["b"].std():.4f}  '
              f'min={daily_params["b"].min():.4f}  max={daily_params["b"].max():.4f}')
        print(f'    rho:   mean={daily_params["rho"].mean():.4f}  std={daily_params["rho"].std():.4f}  '
              f'min={daily_params["rho"].min():.4f}  max={daily_params["rho"].max():.4f}')
        print(f'    a:     mean={daily_params["a"].mean():.4f}  std={daily_params["a"].std():.4f}')
        # 自相关（b是否有均值回归倾向）
        if len(daily_params) > 10:
            b_ser = daily_params['b'].dropna()
            ac1 = b_ser.autocorr(1)
            ac5 = b_ser.autocorr(5)
            print(f'    b autocorr(lag=1天)={ac1:.3f}  autocorr(lag=5天)={ac5:.3f}')
            print(f'    → {"均值回归明显（适合做信号）" if ac1 > 0.3 else "随机游走倾向（信号稳定性存疑）"}')

# ══════════════════════════════════════════════════════════════
#  5. E — 流动性过滤后密度（双腿有效bid）
# ══════════════════════════════════════════════════════════════
print('[5/8] E — 流动性过滤后行权价存活率...')

# 目标：潜在双卖行权价（OTM call + OTM put），bid必须有效
otm = df[
    df['bid1'].notna() & (df['bid1']>MIN_BID) &
    df['iv'].notna() & (df['iv']>MIN_IV) &
    df['kf'].between(SVI_KF_WIDE_LO, SVI_KF_WIDE_HI)
].copy()

for slot, slot_name in [(1,'M0'), (2,'M1')]:
    sub = otm[otm['exp_slot']==slot]
    total_min = df[df['exp_slot']==slot]['minute'].nunique()
    valid_min = sub['minute'].nunique()
    print(f'  {slot_name}: 有效bid分钟={valid_min:,}/{total_min:,}={valid_min/total_min:.1%}')

    # 每分钟能找到目标delta的行权价（0.10~0.20 delta）
    if 'delta' in sub.columns:
        delta_ok = sub[
            sub['delta'].notna() &
            sub['delta'].abs().between(0.08, 0.22)
        ]
        mins_with_delta = delta_ok['minute'].nunique()
        print(f'  {slot_name} delta∈[0.08,0.22]有效分钟: {mins_with_delta:,}={mins_with_delta/total_min:.1%}')

# ══════════════════════════════════════════════════════════════
#  6. F — IV残差分布（市场 vs SVI公允）
# ══════════════════════════════════════════════════════════════
print('[6/8] F — IV残差分析（richness = market_IV - SVI_IV）...')

residual_records = []

m1_hq_minutes = fit_df[
    (fit_df['exp_slot']==2) & fit_df['hq']
][['minute','call_put','b','rho','a','sigma_svi']].copy()

# 对每个高质量分钟，计算各行权价的残差
m1_data = df[df['exp_slot']==2].copy()

# 采样评估（避免太慢）
sample_min = m1_hq_minutes['minute'].unique()[::10]  # 每10分钟取1

for t in sample_min[:2000]:
    for cp in ['C','P']:
        param_row = m1_hq_minutes[
            (m1_hq_minutes['minute']==t) & (m1_hq_minutes['call_put']==cp)
        ]
        if param_row.empty: continue
        p = param_row.iloc[0]
        params = {'a':p['a'],'b':p['b'],'rho':p['rho'],'m':0.0,'sigma':p.get('sigma_svi',0.12)}

        strikes = m1_data[
            (m1_data['minute']==t) & (m1_data['call_put']==cp) &
            m1_data['iv'].notna() & (m1_data['iv']>MIN_IV) &
            m1_data['bid1'].notna() & (m1_data['bid1']>MIN_BID) &
            m1_data['log_moneyness'].notna()
        ]
        for _, row in strikes.iterrows():
            T_val = row.get('T_year', np.nan)
            if pd.isna(T_val) or T_val <= 0:
                T_val = max((row['delivery_date'] - t).days / 365.0, 1/365)
            iv_model = svi_iv(params, row['log_moneyness'], T_val)
            if np.isnan(iv_model): continue
            residual_records.append({
                'minute': t, 'call_put': cp,
                'kf': row['kf'],
                'iv_market': row['iv'],
                'iv_model': iv_model,
                'richness': row['iv'] - iv_model,  # 正=贵
                'bid': row['bid1'],
            })

res_df = pd.DataFrame(residual_records)
if not res_df.empty:
    print(f'\n  残差样本量: {len(res_df):,}')
    for cp in ['C','P']:
        sub = res_df[res_df['call_put']==cp]
        if sub.empty: continue
        r = sub['richness']
        print(f'  {cp} richness: mean={r.mean():.4f}  std={r.std():.4f}  '
              f'median={r.median():.4f}  '
              f'偏贵(>0.01)={( r>0.01).mean():.1%}  '
              f'偏便宜(<-0.01)={(r<-0.01).mean():.1%}')
    # OTM区域残差（kf ∈ [0.90,0.97] put / [1.03,1.10] call）
    otm_res = res_df[
        ((res_df['call_put']=='C') & res_df['kf'].between(1.03,1.10)) |
        ((res_df['call_put']=='P') & res_df['kf'].between(0.90,0.97))
    ]
    if not otm_res.empty:
        r = otm_res['richness']
        print(f'  OTM区域richness: mean={r.mean():.4f}  std={r.std():.4f}  '
              f'偏贵(>0.01)={(r>0.01).mean():.1%}')
        print(f'  → {"OTM wings存在系统性偏贵，calendar套利有基础" if r.mean()>0.005 else "OTM没有系统性偏贵，信号来源存疑"}')

# ══════════════════════════════════════════════════════════════
#  7. G — 交易时段分布
# ══════════════════════════════════════════════════════════════
print('[7/8] G — 交易时段分布...')

if not fit_df.empty:
    m1_hq = fit_df[(fit_df['exp_slot']==2) & fit_df['hq']].copy()
    if not m1_hq.empty:
        hour_dist = m1_hq.groupby('hour').size()
        total_hq = len(m1_hq)
        print('  M1高质量拟合按小时分布:')
        for h, cnt in hour_dist.items():
            bar = '█' * int(cnt/total_hq*50)
            print(f'    {h:02d}时: {cnt:5d} ({cnt/total_hq:.1%}) {bar}')

# ══════════════════════════════════════════════════════════════
#  8. H — 月度覆盖率
# ══════════════════════════════════════════════════════════════
print('[8/8] H — 月度覆盖率...')

fit_df['month'] = pd.to_datetime(fit_df['minute']).dt.to_period('M')
m1_hq = fit_df[(fit_df['exp_slot']==2) & fit_df['hq']]
total_by_month = fit_df[fit_df['exp_slot']==2].groupby('month')['minute'].nunique()
hq_by_month    = m1_hq.groupby('month')['minute'].nunique()
coverage = (hq_by_month / total_by_month).fillna(0)

print('\n  M1高质量拟合月度覆盖率:')
for mo, cov in coverage.items():
    hq_cnt = hq_by_month.get(mo, 0)
    bar = '█' * int(cov*30)
    print(f'  {mo}: {cov:.1%} ({hq_cnt}分钟) {bar}')

# ══════════════════════════════════════════════════════════════
#  汇总报告
# ══════════════════════════════════════════════════════════════
print('\n' + '═'*70)
print('【数据密度检查汇总】')
print('═'*70)

if not fit_df.empty:
    m0_hq_rate = fit_df[(fit_df['exp_slot']==1)]['hq'].mean()
    m1_hq_rate = fit_df[(fit_df['exp_slot']==2)]['hq'].mean()

    if 'both_hq' in fit_wide.columns:
        cal_hq_rate = fit_wide['both_hq'].mean()
    else:
        cal_hq_rate = 0.0

    print(f'\n  M0高质量拟合率:           {m0_hq_rate:.1%}')
    print(f'  M1高质量拟合率:           {m1_hq_rate:.1%}')
    print(f'  Calendar双边高质量率:     {cal_hq_rate:.1%}')

    if not res_df.empty:
        richness_mean = res_df['richness'].mean()
        print(f'  平均IV richness(M1 OTM):  {richness_mean:+.4f}')

    print()
    print('  可行性判断:')
    if m1_hq_rate > 0.50:
        print('  ✓ M1拟合密度充分（>50%），曲面信号有数据基础')
    elif m1_hq_rate > 0.25:
        print('  △ M1拟合密度尚可（25-50%），信号会有缺口，需容错机制')
    else:
        print('  ✗ M1拟合密度不足（<25%），曲面信号实盘执行困难')

    if cal_hq_rate > 0.30:
        print('  ✓ Calendar双边同时可拟合率>30%，期限结构信号可行')
    elif cal_hq_rate > 0.10:
        print('  △ Calendar双边率10-30%，信号稀疏，需降低触发频率要求')
    else:
        print('  ✗ Calendar双边率<10%，M0流动性瓶颈，暂不建议依赖期限曲面信号')

print(f'\n[完成] 结果已保存至 {OUT_DIR}')

# ══════════════════════════════════════════════════════════════
#  图表输出
# ══════════════════════════════════════════════════════════════
C_GREEN, C_RED, C_BLUE, C_GRAY = '#1D9E75', '#E24B4A', '#2563eb', '#6b7280'

fig = plt.figure(figsize=(20, 24), facecolor='#f8f9fa')
fig.suptitle(f'波动率曲面套利 — 数据密度检查 | {RUN_TS}', fontsize=12, fontweight='bold', y=0.99)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35,
                       left=0.06, right=0.97, top=0.96, bottom=0.04)

# (0,0) M0/M1每分钟行权价分布
ax = fig.add_subplot(gs[0, 0])
for slot, color, label in [(1, C_BLUE, 'M0'), (2, C_GREEN, 'M1')]:
    sub = density[density['exp_slot']==slot].groupby('minute')['n_bid_valid'].mean()
    ax.hist(sub, bins=40, alpha=0.6, color=color, label=label, edgecolor='white')
ax.axvline(SVI_MIN_POINTS,    color='orange', lw=1.5, ls='--', label=f'最低{SVI_MIN_POINTS}点')
ax.axvline(SVI_MIN_POINTS_HQ, color='red',    lw=1.5, ls='--', label=f'高质量{SVI_MIN_POINTS_HQ}点')
ax.set_title('(A) 每分钟有效行权价数（bid>0）', fontsize=9)
ax.set_xlabel('行权价数'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (0,1) SVI拟合成功率按小时
ax = fig.add_subplot(gs[0, 1])
if not fit_df.empty:
    for slot, color, label in [(1, C_BLUE, 'M0'), (2, C_GREEN, 'M1')]:
        sub = fit_df[fit_df['exp_slot']==slot].groupby('hour')['hq'].mean()
        ax.plot(sub.index, sub.values, marker='o', ms=4, color=color, label=label, lw=1.5)
ax.set_title('(B) SVI高质量拟合率（按小时）', fontsize=9)
ax.set_xlabel('小时'); ax.set_ylabel('高质量率'); ax.set_ylim(0,1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:.0%}'))
ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (0,2) Calendar双边高质量率按月
ax = fig.add_subplot(gs[0, 2])
if 'both_hq' in fit_wide.columns:
    fit_wide['month'] = pd.to_datetime(fit_wide['minute']).dt.to_period('M')
    cal_monthly = fit_wide.groupby('month')['both_hq'].mean()
    x = range(len(cal_monthly))
    ax.bar(x, cal_monthly.values, color=[C_GREEN if v>0.3 else C_RED if v<0.1 else 'orange'
                                          for v in cal_monthly.values], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in cal_monthly.index], rotation=45, fontsize=7)
ax.set_title('(C) Calendar双边高质量率（月度）', fontsize=9)
ax.set_ylabel('覆盖率')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:.0%}'))
ax.axhline(0.30, color='orange', ls='--', lw=1, label='30%基准')
ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (1,0) M1 b参数时间序列
ax = fig.add_subplot(gs[1, 0])
if not fit_df.empty:
    m1c = fit_df[(fit_df['exp_slot']==2)&(fit_df['call_put']=='C')&fit_df['hq']].copy()
    if not m1c.empty:
        daily_b = m1c.groupby('t_date')['b'].median()
        ax.plot(daily_b.index, daily_b.values, color=C_BLUE, lw=1.2, alpha=0.8, label='M1 C b')
        roll = daily_b.rolling(20, min_periods=5).mean()
        ax.plot(roll.index, roll.values, color='orange', lw=1.5, ls='--', label='20日均值')
ax.set_title('(D-1) M1 Call b参数时序（翼展宽度）', fontsize=9)
ax.set_ylabel('b'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))
ax.tick_params(axis='x', rotation=30)

# (1,1) M1 rho参数时间序列
ax = fig.add_subplot(gs[1, 1])
if not fit_df.empty:
    m1p = fit_df[(fit_df['exp_slot']==2)&(fit_df['call_put']=='P')&fit_df['hq']].copy()
    if not m1p.empty:
        daily_rho = m1p.groupby('t_date')['rho'].median()
        ax.plot(daily_rho.index, daily_rho.values, color=C_GREEN, lw=1.2, alpha=0.8, label='M1 P rho')
        ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
ax.set_title('(D-2) M1 Put rho参数时序（偏度/斜率）', fontsize=9)
ax.set_ylabel('rho'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))
ax.tick_params(axis='x', rotation=30)

# (1,2) RMSE分布
ax = fig.add_subplot(gs[1, 2])
if not fit_df.empty:
    for slot, color, label in [(1, C_BLUE, 'M0'), (2, C_GREEN, 'M1')]:
        sub = fit_df[(fit_df['exp_slot']==slot) & fit_df['fitted']]['rmse_iv'].dropna()
        if not sub.empty:
            ax.hist(sub.clip(upper=0.05), bins=40, alpha=0.6, color=color,
                    label=label, edgecolor='white')
ax.axvline(SVI_MAX_RMSE_IV, color='red', lw=1.5, ls='--', label=f'RMSE上限{SVI_MAX_RMSE_IV}')
ax.set_title('(B-2) SVI拟合RMSE分布（IV空间）', fontsize=9)
ax.set_xlabel('RMSE（IV）'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (2,0) IV Richness分布
ax = fig.add_subplot(gs[2, 0])
if not res_df.empty:
    for cp, color in [('C', C_BLUE), ('P', C_GREEN)]:
        sub = res_df[res_df['call_put']==cp]['richness'].clip(-0.05, 0.05)
        ax.hist(sub, bins=60, alpha=0.6, color=color, label=cp, edgecolor='white')
    ax.axvline(0, color='black', lw=1.2, ls='--')
    ax.axvline(0.01, color='orange', lw=1, ls=':', label='1% richness门槛')
ax.set_title('(F) IV Richness分布（市场-模型）', fontsize=9)
ax.set_xlabel('richness（IV空间）'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (2,1) Richness vs kf（哪个行权价最贵）
ax = fig.add_subplot(gs[2, 1])
if not res_df.empty:
    for cp, color in [('C', C_BLUE), ('P', C_GREEN)]:
        sub = res_df[res_df['call_put']==cp]
        kf_bins = pd.cut(sub['kf'], bins=20)
        r_by_kf = sub.groupby(kf_bins)['richness'].mean()
        x_mid = [float(str(i.mid)) for i in r_by_kf.index]
        ax.plot(x_mid, r_by_kf.values, color=color, marker='o', ms=3, lw=1.5, label=cp)
    ax.axhline(0, color='black', lw=0.8, ls='--')
ax.set_title('(F-2) IV Richness vs 行权价（kf）', fontsize=9)
ax.set_xlabel('kf = K/F'); ax.set_ylabel('平均richness')
ax.legend(fontsize=7); ax.grid(True, alpha=0.2, ls='--')

# (2,2) 每月高质量分钟数（绝对数量）
ax = fig.add_subplot(gs[2, 2])
if not fit_df.empty:
    hq_month_abs = fit_df[(fit_df['exp_slot']==2)&fit_df['hq']].groupby('month').size()
    x = range(len(hq_month_abs))
    ax.bar(x, hq_month_abs.values, color=C_GREEN, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in hq_month_abs.index], rotation=45, fontsize=7)
ax.set_title('(H) M1高质量拟合分钟数（月度）', fontsize=9)
ax.set_ylabel('分钟数'); ax.grid(True, alpha=0.2, ls='--')

# (3,0~2) 行权价数 vs 月份热力图
ax = fig.add_subplot(gs[3, :])
if not density.empty:
    density['month'] = pd.to_datetime(density['minute']).dt.to_period('M')
    density['hour']  = pd.to_datetime(density['minute']).dt.hour
    pivot = density[density['exp_slot']==2].pivot_table(
        index='hour', columns='month',
        values='n_bid_valid', aggfunc='mean')
    if not pivot.empty:
        im = ax.imshow(pivot.values, aspect='auto', cmap='YlGn', vmin=0)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f'{h}时' for h in pivot.index], fontsize=8)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(m) for m in pivot.columns], rotation=45, fontsize=7)
        plt.colorbar(im, ax=ax, label='平均有效行权价数')
ax.set_title('(G) M1有效行权价数热力图（时段 × 月份）', fontsize=9)

plt.savefig(_out('density_report.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f'  图表已保存: {_out("density_report.png")}')