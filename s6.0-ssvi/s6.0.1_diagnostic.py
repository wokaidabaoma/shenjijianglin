#!/usr/bin/env python3
"""
s6.1 — SSVI 信号有效性诊断脚本
================================================================
目标：在 s6.0 框架下诊断各信号的预测力，而非做完整回测。

执行假设：
  • 全部以 mid_price 成交（无价差摩擦）
  • 保留双向：buy_near（卖M1买M0）和 sell_near（卖M0买M1）
  • 每分钟记录所有触发信号的"纸面交易"
  • 多个持仓时间窗口（30/60/120/240/480 分钟）分别结算

诊断输出：
  1. 信号分布图（z_fwd / z_gamma / z_rho / z_eta 直方图）
  2. IC（信息系数）：信号值与各时间窗口 PnL 的相关性
  3. 分位数分析：信号强度分5档，各档平均 PnL 和胜率
  4. 信号有效衰减曲线：IC 随持仓时间的变化
  5. Regime 条件下的信号 IC（HIGH/MID/LOW）
  6. 双向分析：buy_near vs sell_near 各自的信号有效性
  7. 完整交易记录（含各时间窗口 PnL）
================================================================
"""

from __future__ import annotations

import glob
import warnings
from bisect import bisect_right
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
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════
#  参数（与 s6.0 保持一致，便于对比）
# ══════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

SVI_MIN_POINTS_LOW  = 4
SVI_MAX_RMSE_CACHE  = 0.050
SVI_KF_LO           = 0.85
SVI_KF_HI           = 1.15
ATM_KF_LO           = 0.98
ATM_KF_HI           = 1.02
EWMA_HALFLIFE_DAYS  = 15
EWMA_MIN_DAYS       = 5
PARAM_UPDATE_MIN    = 5
LAG_HALFLIFE_MIN    = 30
OPEN_COOLDOWN_MIN   = 30
JUMP_THRESHOLD      = 0.025
JUMP_COOLDOWN_MIN   = 60
REGIME_WINDOW       = 240
VOV_WINDOW          = 1200
REGIME_VOV_LOW_PCT  = 33.3
REGIME_VOV_HIGH_PCT = 66.6
MIN_VOLUME_M0       = 1000
NO_OPEN_DAYS        = 7
FORCE_CLOSE_DAYS    = 3
CONTRACT_MULT       = 100
COMMISSION_PER_LEG  = 15

# 诊断专属参数
Z_ENTRY_MIN    = 0.3      # 信号触发最低阈值
HOLD_WINDOWS   = [30, 60, 120, 240, 480]   # 各持仓时间窗口（分钟）
MAX_EVENTS_PER_MINUTE = 4  # 每分钟最多记录几个事件（C/P × buy/sell）

RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_diag_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')


def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  SSVI 函数（与 s6.0 相同）
# ══════════════════════════════════════════════════════════════

def _ssvi_w(k, theta, rho, eta, gamma):
    phi = eta / (theta ** gamma)
    return (theta / 2.0) * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + (1.0 - rho ** 2))
    )


def ssvi_iv(rho, eta, gamma, theta, k, T):
    if T <= 0 or theta <= 0: return float('nan')
    w = _ssvi_w(np.array([k]), theta, rho, eta, gamma)[0]
    return float(np.sqrt(max(w, 1e-8) / T))


def fit_ssvi_joint(m0_k, m0_w, m1_k, m1_w, theta_m0, theta_m1):
    if (len(m0_k) < SVI_MIN_POINTS_LOW or len(m1_k) < SVI_MIN_POINTS_LOW
            or theta_m0 <= 0 or theta_m1 <= 0
            or np.any(m0_w <= 0) or np.any(m1_w <= 0)):
        return None

    def loss(p):
        rho, eta, gamma = p
        if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5 and 1e-4 < gamma <= 1):
            return 1e10
        w0 = _ssvi_w(m0_k, theta_m0, rho, eta, gamma)
        w1 = _ssvi_w(m1_k, theta_m1, rho, eta, gamma)
        if np.any(w0 <= 0) or np.any(w1 <= 0): return 1e10
        return float(np.sum((w0 - m0_w)**2) + np.sum((w1 - m1_w)**2))

    best, best_loss = None, np.inf
    for x0 in [[0.0, 0.5, 0.5], [-0.3, 0.4, 0.4], [0.3, 0.6, 0.6]]:
        try:
            r = minimize(loss, x0, method='Nelder-Mead',
                         options={'maxiter': 400, 'xatol': 1e-6, 'fatol': 1e-9})
            if r.fun < best_loss:
                best_loss, best = r.fun, r.x
        except Exception:
            continue
    if best is None: return None
    rho, eta, gamma = best
    if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5 and 1e-4 < gamma <= 1): return None

    # RMSE
    iv0_p = np.array([ssvi_iv(rho, eta, gamma, theta_m0, k, m0_w[0]/(theta_m0+1e-12)*theta_m0) for k in m0_k])
    all_iv_pred = np.concatenate([
        np.array([ssvi_iv(rho, eta, gamma, theta_m0, k, m0_w[0]/(theta_m0+1e-12)) for k in m0_k]),
        np.array([ssvi_iv(rho, eta, gamma, theta_m1, k, m1_w[0]/(theta_m1+1e-12)) for k in m1_k]),
    ])
    return {'rho': float(rho), 'eta': float(eta), 'gamma': float(gamma)}


# ══════════════════════════════════════════════════════════════
#  1. 数据加载（与 s6.0 相同）
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载数据...')

NEED_COLS = ['minute', 'delivery_date', 'call_put', 'strike_price',
             'mid_price', 'exp_slot', 'iv', 'bid1', 'ask1',
             'bid1_volume', 'index_close', 'F', 'T_year']
files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files: raise FileNotFoundError(f'No parquet in {DATA_DIR}')

try:
    import pyarrow.parquet as _pq
    sc = set(_pq.read_schema(files[0]).names)
except Exception:
    sc = set(pd.read_parquet(files[0]).columns)

load_cols = [c for c in NEED_COLS if c in sc]
df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for col in ['bid1_volume','bid1','ask1','mid_price','iv','index_close','F','T_year']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy().sort_values('minute').reset_index(drop=True)
df['trade_date'] = df['minute'].dt.normalize()

_kf = df['strike_price'] / df['F'].replace(0, np.nan)
df['log_moneyness'] = np.where(df['F'].notna() & (df['F'] > 0) & _kf.between(0.5, 2.0),
                               np.log(_kf.clip(0.5, 2.0)), np.nan)
df['kf']          = np.where(df['F'].notna() & (df['F'] > 0), _kf, np.nan)
df['kf_in_wide']  = df['kf'].between(SVI_KF_LO, SVI_KF_HI)
del _kf
all_trade_dates = sorted(df['trade_date'].unique())
print(f'  {len(df):,} 行  |  {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')


# ══════════════════════════════════════════════════════════════
#  2. Regime + 跳空
# ══════════════════════════════════════════════════════════════
print('[2/8] Regime & 跳空...')

regime_lk: dict = {}
vov_series = None
HAS_IDX = 'index_close' in df.columns and df['index_close'].notna().any()
if HAS_IDX:
    idx_ts  = df[df['exp_slot']==1].groupby('minute')['index_close'].first().sort_index()
    idx_ts  = idx_ts[idx_ts > 0].dropna()
    log_ret = np.log(idx_ts / idx_ts.shift(1))
    rv      = log_ret.rolling(REGIME_WINDOW, min_periods=10).std() * np.sqrt(240)
    vov_raw = rv.rolling(VOV_WINDOW, min_periods=10).std().dropna()
    vov_s   = vov_raw.shift(1).dropna()
    lo_thr  = vov_s.quantile(REGIME_VOV_LOW_PCT / 100)
    hi_thr  = vov_s.quantile(REGIME_VOV_HIGH_PCT / 100)
    regime_lk = {ts: ('LOW' if v <= lo_thr else ('HIGH' if v >= hi_thr else 'MID'))
                 for ts, v in vov_s.items()}
    vov_series = vov_s
    print(f'  VoV LOW≤{lo_thr:.4f}  HIGH≥{hi_thr:.4f}')

def _get_regime(t): return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))

jump_map: dict = {}
if HAS_IDX:
    dc = df[df['exp_slot']==1].groupby('trade_date')['index_close'].last().sort_index()
    do = df[df['exp_slot']==1].groupby('trade_date')['index_close'].first().sort_index()
    for i in range(1, len(all_trade_dates)):
        td, prev = all_trade_dates[i], all_trade_dates[i-1]
        cp_, op_ = dc.get(prev, np.nan), do.get(td, np.nan)
        if pd.notna(cp_) and pd.notna(op_) and cp_ > 0:
            jump_map[td] = float((op_ - cp_) / cp_)

realized_rv: dict = {}
if vov_series is not None:
    for td in all_trade_dates:
        vs = vov_series[vov_series.index.normalize() == td]
        realized_rv[td] = float(vs.mean()) if len(vs) > 0 else 0.0


# ══════════════════════════════════════════════════════════════
#  3. 日线 SSVI 基线 + EWMA 参照（与 s6.0 相同）
# ══════════════════════════════════════════════════════════════
print('[3/8] 拟合日线 SSVI 基线...')

daily_baseline: dict = {}
for i, today in enumerate(all_trade_dates):
    if i == 0: continue
    prev_day  = all_trade_dates[i - 1]
    prev_data = df[df['trade_date'] == prev_day].copy()
    if prev_data.empty: continue
    day_end  = prev_data['minute'].max()
    prev_data = prev_data[prev_data['minute'] >= day_end - pd.Timedelta(minutes=30)]

    best_fit, best_rmse = None, np.inf
    for cp_try in ['C', 'P']:
        for slot, T_col in [(1, 'T0'), (2, 'T1')]:
            pass  # just structure holder

        def _slice(slot, cp):
            s = prev_data[(prev_data['exp_slot']==slot) & (prev_data['call_put']==cp)
                          & prev_data['iv'].notna() & (prev_data['iv']>0)
                          & prev_data['kf_in_wide'] & prev_data['log_moneyness'].notna()]
            return (s.groupby('strike_price')
                     .agg(iv_med=('iv','median'), lm=('log_moneyness','median'), T_med=('T_year','median'))
                     .reset_index().dropna())

        s0, s1 = _slice(1, cp_try), _slice(2, cp_try)
        if len(s0) < SVI_MIN_POINTS_LOW or len(s1) < SVI_MIN_POINTS_LOW: continue
        T0 = float(s0['T_med'].median()); T1 = float(s1['T_med'].median())
        if T0 <= 0 or T1 <= 0 or T1 <= T0: continue

        atm0 = s0[s0['lm'].abs() < 0.05]['iv_med']
        atm1 = s1[s1['lm'].abs() < 0.05]['iv_med']
        aiv0 = float(atm0.median()) if len(atm0) > 0 else float(s0['iv_med'].median())
        aiv1 = float(atm1.median()) if len(atm1) > 0 else float(s1['iv_med'].median())
        th0, th1 = aiv0**2*T0, aiv1**2*T1
        if th0 <= 0 or th1 <= 0: continue

        k0, w0 = s0['lm'].values, (s0['iv_med'].values**2)*T0
        k1, w1 = s1['lm'].values, (s1['iv_med'].values**2)*T1
        params = fit_ssvi_joint(k0, w0, k1, w1, th0, th1)
        if params is None: continue

        fwd_var = (th1 - th0) / (T1 - T0)
        daily_baseline[today] = {
            'rho': params['rho'], 'eta': params['eta'], 'gamma': params['gamma'],
            'theta_m0': th0, 'theta_m1': th1,
            'atm_iv_m0': aiv0, 'atm_iv_m1': aiv1,
            'T0': T0, 'T1': T1, 'fwd_var': fwd_var,
        }
        break  # 用第一个能拟合成功的

print(f'  日线基线：{len(daily_baseline)}/{len(all_trade_dates)-1} 天')

# EWMA 参照
print('[3b/8] 计算 EWMA 参照...')
all_dates_bl = sorted(daily_baseline.keys())
bl_df = pd.DataFrame([{'date': d, **daily_baseline[d]} for d in all_dates_bl]).set_index('date')

def _ewma_stats(series, hl=EWMA_HALFLIFE_DAYS):
    if len(series) < 2: return float(series.mean()), float(series.std()) if len(series)>1 else 1e-8
    m = float(series.ewm(halflife=hl, adjust=True).mean().iloc[-1])
    v = float(series.ewm(halflife=hl, adjust=True).var().iloc[-1])
    return m, float(np.sqrt(max(v, 1e-12)))

daily_ref: dict = {}
for i, today in enumerate(all_trade_dates):
    hist = bl_df[bl_df.index < today].copy()
    if len(hist) < EWMA_MIN_DAYS: continue
    cur_rv = realized_rv.get(today, None)
    if cur_rv is not None and len(realized_rv) > 10:
        rv_vals = [v for d, v in realized_rv.items() if d < today]
        rv_lo, rv_hi = np.percentile(rv_vals, 33.3), np.percentile(rv_vals, 66.7)
        if cur_rv < rv_lo:
            rh = hist[hist.index.map(lambda d: realized_rv.get(d, cur_rv) < rv_lo)]
        elif cur_rv < rv_hi:
            rh = hist[hist.index.map(lambda d: rv_lo <= realized_rv.get(d, cur_rv) < rv_hi)]
        else:
            rh = hist[hist.index.map(lambda d: realized_rv.get(d, cur_rv) >= rv_hi)]
        if len(rh) < EWMA_MIN_DAYS: rh = hist
    else:
        rh = hist
    ref = {}
    for col, km, ks in [('fwd_var','ewma_fwd_mean','ewma_fwd_std'),
                         ('gamma','ewma_gamma_mean','ewma_gamma_std'),
                         ('rho','ewma_rho_mean','ewma_rho_std'),
                         ('eta','ewma_eta_mean','ewma_eta_std')]:
        if col in rh.columns:
            m_, s_ = _ewma_stats(rh[col].dropna())
            ref[km], ref[ks] = m_, max(s_, 1e-8)
    if ref: daily_ref[today] = ref
print(f'  EWMA 参照：{len(daily_ref)} 天')


# ══════════════════════════════════════════════════════════════
#  4. 5 分钟 ATM 缓存
# ══════════════════════════════════════════════════════════════
print('[4/8] 构建 5 分钟 ATM 缓存...')

df['min5_bucket'] = df['minute'].dt.floor('5min')
params_cache: dict = {}
atm_df = df[df['kf'].between(ATM_KF_LO, ATM_KF_HI) & df['iv'].notna() & (df['iv']>0)
            & df['T_year'].notna() & (df['T_year']>0)].copy()
atm5 = (atm_df.groupby(['trade_date','min5_bucket','exp_slot'])
        .agg(iv_med=('iv','median'), T_med=('T_year','median'))
        .reset_index())

for (t_date, t_bucket), grp in atm5.groupby(['trade_date','min5_bucket']):
    r0 = grp[grp['exp_slot']==1]; r1 = grp[grp['exp_slot']==2]
    if r0.empty or r1.empty: continue
    iv0, T0 = float(r0['iv_med'].iloc[0]), float(r0['T_med'].iloc[0])
    iv1, T1 = float(r1['iv_med'].iloc[0]), float(r1['T_med'].iloc[0])
    if T0 <= 0 or T1 <= 0 or T1 <= T0: continue
    th0, th1 = iv0**2*T0, iv1**2*T1
    if th0 <= 0 or th1 <= 0: continue
    bl = daily_baseline.get(t_date, {})
    rho = bl.get('rho', float('nan')); eta = bl.get('eta', float('nan')); gamma = bl.get('gamma', float('nan'))
    if any(np.isnan(v) for v in [rho, eta, gamma]): continue
    params_cache[t_bucket] = {
        'rho': rho, 'eta': eta, 'gamma': gamma,
        'theta_m0': th0, 'theta_m1': th1,
        'atm_iv_m0': iv0, 'atm_iv_m1': iv1,
        'T0': T0, 'T1': T1,
        'fwd_var': (th1 - th0) / (T1 - T0),
    }
print(f'  params_cache：{len(params_cache)} 桶')


# ══════════════════════════════════════════════════════════════
#  5. 辅助：前日成交量、交易日计数、分钟索引
# ══════════════════════════════════════════════════════════════
print('[5/8] 建立辅助索引...')

gb = df.groupby('minute', sort=True)
all_minutes = sorted(df['minute'].unique())
minute_set  = set(all_minutes)

m0_df  = df[df['exp_slot']==1].copy()
dv     = m0_df.groupby(['trade_date','call_put','strike_price','delivery_date'])['bid1_volume'].sum()
prev_vol_lk: dict = {}
for (cp, K, dd), grp2 in m0_df.groupby(['call_put','strike_price','delivery_date']):
    ds = sorted(grp2['trade_date'].unique())
    for i in range(1, len(ds)):
        prev_vol_lk[(ds[i], cp, int(K), dd)] = float(dv.get((ds[i-1], cp, K, dd), 0.0))

all_delivery_dates = sorted(df['delivery_date'].unique())
_days_cache: dict = {}
for dd in all_delivery_dates:
    ddn = pd.Timestamp(dd.year, dd.month, dd.day)
    ddi = bisect_right(all_trade_dates, ddn)
    for td in all_trade_dates:
        _days_cache[(td, ddn)] = ddi - bisect_right(all_trade_dates, td)

jump_cooldown_end: dict = {}

print(f'  分钟数：{len(all_minutes):,}')


# ══════════════════════════════════════════════════════════════
#  6. 信号扫描 — 记录所有纸面交易事件
# ══════════════════════════════════════════════════════════════
print('[6/8] 信号扫描（mid 执行，双向）...')

def _get_mid(ms, cp, K, del_d):
    rows = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    if rows.empty: return None
    v = rows.iloc[0]['mid_price']
    return float(v) if pd.notna(v) and v > 0 else None

def _get_params_ref(t):
    t5 = t.floor('5min') - pd.Timedelta(minutes=PARAM_UPDATE_MIN)
    p  = params_cache.get(t5)
    if p is None: return None
    lag = (t - t5).total_seconds() / 60.0
    return dict(p, lag_penalty=float(np.exp(-lag / LAG_HALFLIFE_MIN)), lag_min=lag)

def _compute_z(val, mu, std):
    return (val - mu) / std if std > 0 else 0.0

def _get_atm_fwd_var(ms):
    res = {}
    for slot in [1, 2]:
        s = ms[(ms['exp_slot']==slot) & ms['kf'].between(ATM_KF_LO, ATM_KF_HI)
               & ms['iv'].notna() & (ms['iv']>0)]
        if s.empty: return None
        res[slot] = (float(s['iv'].median()), float(s['T_year'].median()))
    iv0, T0 = res[1]; iv1, T1 = res[2]
    if T0 <= 0 or T1 <= 0 or T1 <= T0: return None
    th0, th1 = iv0**2*T0, iv1**2*T1
    return {'atm_iv_m0': iv0, 'atm_iv_m1': iv1,
            'theta_m0': th0, 'theta_m1': th1,
            'T0': T0, 'T1': T1, 'fwd_var': (th1-th0)/(T1-T0)}

# 纸面交易事件列表
events: list[dict] = []
no_open_dates: set = set()

for i, t in enumerate(all_minutes):
    if i % 20_000 == 0:
        print(f'  [{i:>7,}/{len(all_minutes):,}] 事件数={len(events):,}')

    t_date = t.normalize()
    gap    = jump_map.get(t_date, 0.0)

    # 设置冷却期（只用于过滤开仓，不影响 forward return 计算）
    if t_date not in jump_cooldown_end:
        open_t = pd.Timestamp(t_date.year, t_date.month, t_date.day, 9, 25, 0)
        cd = JUMP_COOLDOWN_MIN if abs(gap) >= JUMP_THRESHOLD else OPEN_COOLDOWN_MIN
        jump_cooldown_end[t_date] = open_t + pd.Timedelta(minutes=cd)
    if t < jump_cooldown_end[t_date]:
        continue

    params_ref = _get_params_ref(t)
    ref_today  = daily_ref.get(t_date, {})
    if params_ref is None or not ref_today:
        continue

    ms = gb.get_group(t)
    fwd_info = _get_atm_fwd_var(ms)
    if fwd_info is None:
        continue

    rho, eta, gamma = params_ref['rho'], params_ref['eta'], params_ref['gamma']
    lag_pen = params_ref.get('lag_penalty', 1.0)

    z_fwd   = _compute_z(fwd_info['fwd_var'], ref_today.get('ewma_fwd_mean',0), ref_today.get('ewma_fwd_std',1))
    z_gamma = _compute_z(gamma, ref_today.get('ewma_gamma_mean',0), ref_today.get('ewma_gamma_std',1))
    z_rho   = _compute_z(rho,   ref_today.get('ewma_rho_mean',0),   ref_today.get('ewma_rho_std',1))
    z_eta   = _compute_z(eta,   ref_today.get('ewma_eta_mean',0),   ref_today.get('ewma_eta_std',1))

    # 任一 Layer1 信号超过阈值才记录
    if abs(z_fwd) < Z_ENTRY_MIN and abs(z_gamma) < Z_ENTRY_MIN:
        continue

    regime = _get_regime(t)

    # 双向：buy_near（卖M1）和 sell_near（卖M0）都记录
    for direction in ['buy_near', 'sell_near']:
        sell_slot = 2 if direction == 'buy_near' else 1  # 卖的那腿 slot
        buy_slot  = 1 if direction == 'buy_near' else 2

        for cp in ['C', 'P']:
            # 从卖腿找 ATM 附近行权价
            cands = ms[(ms['exp_slot']==sell_slot) & (ms['call_put']==cp)
                       & ms['iv'].notna() & (ms['iv']>0) & ms['kf'].notna()].copy()
            if cands.empty: continue
            cands['atm_dist'] = (cands['kf'] - 1.0).abs()
            best_row = cands.sort_values('atm_dist').iloc[0]
            K      = int(best_row['strike_price'])
            del_sell = best_row['delivery_date']

            del_m0 = del_sell if sell_slot == 1 else None
            del_m0_for_check = del_sell if direction == 'sell_near' else \
                               ms[(ms['exp_slot']==buy_slot)&(ms['call_put']==cp)&(ms['strike_price']==K)]['delivery_date']
            # 统一用 M0 del 做交易日检查
            m0_rows = ms[(ms['exp_slot']==1)&(ms['call_put']==cp)&(ms['strike_price']==K)]
            if m0_rows.empty: continue
            del_m0_actual = m0_rows['delivery_date'].iloc[0]
            del_m0_norm   = pd.Timestamp(del_m0_actual.year, del_m0_actual.month, del_m0_actual.day)
            if del_m0_norm in no_open_dates: continue
            if _days_cache.get((t_date, del_m0_norm), 0) < NO_OPEN_DAYS: continue
            if prev_vol_lk.get((t_date, cp, K, del_m0_actual), 0.0) < MIN_VOLUME_M0: continue

            m1_rows = ms[(ms['exp_slot']==2)&(ms['call_put']==cp)&(ms['strike_price']==K)]
            if m1_rows.empty: continue
            del_m1_actual = m1_rows['delivery_date'].iloc[0]

            px_m0 = _get_mid(ms, cp, K, del_m0_actual)
            px_m1 = _get_mid(ms, cp, K, del_m1_actual)
            if px_m0 is None or px_m1 is None: continue

            events.append({
                'open_time':  t,
                'trade_date': t_date,
                'regime':     regime,
                'direction':  direction,
                'cp':         cp,
                'K':          K,
                'del_m0':     del_m0_actual,
                'del_m1':     del_m1_actual,
                'open_px_m0': px_m0,
                'open_px_m1': px_m1,
                'z_fwd':      round(z_fwd, 4),
                'z_gamma':    round(z_gamma, 4),
                'z_rho':      round(z_rho, 4),
                'z_eta':      round(z_eta, 4),
                'lag_penalty': round(lag_pen, 4),
                'fwd_var':    round(fwd_info['fwd_var'], 6),
                'gamma_val':  round(gamma, 4),
                'rho_val':    round(rho, 4),
                'eta_val':    round(eta, 4),
            })

print(f'  信号事件数：{len(events):,}')

if not events:
    print('  ⚠ 无信号事件，退出')
    raise SystemExit(0)


# ══════════════════════════════════════════════════════════════
#  7. 计算各持仓窗口的 Forward PnL（mid 成交）
# ══════════════════════════════════════════════════════════════
print('[7/8] 计算 Forward PnL（多窗口）...')

# 构建 (minute, cp, K, del_d) → mid_price 的快速查找表
mid_lk: dict[tuple, float] = {}
for row in df[['minute','call_put','strike_price','delivery_date','mid_price']].itertuples(index=False):
    if pd.notna(row.mid_price) and row.mid_price > 0:
        mid_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = float(row.mid_price)

all_minutes_set = set(all_minutes)

def _closest_minute(target: pd.Timestamp, max_lag: int = 5) -> Optional[pd.Timestamp]:
    """找 target 后最近的有效分钟（最多往后找 max_lag 分钟）。"""
    for delta in range(0, max_lag + 1):
        cand = target + pd.Timedelta(minutes=delta)
        if cand in all_minutes_set:
            return cand
    return None

ev_df = pd.DataFrame(events)

for H in HOLD_WINDOWS:
    col_pnl = f'pnl_{H}m'
    col_hit = f'hit_{H}m'
    pnl_list = []
    for _, row in ev_df.iterrows():
        close_t = _closest_minute(row['open_time'] + pd.Timedelta(minutes=H))
        if close_t is None:
            pnl_list.append(float('nan'))
            continue
        px0_c = mid_lk.get((close_t, row['cp'], row['K'], row['del_m0']))
        px1_c = mid_lk.get((close_t, row['cp'], row['K'], row['del_m1']))
        if px0_c is None or px1_c is None:
            pnl_list.append(float('nan'))
            continue
        if row['direction'] == 'sell_near':
            pnl = (row['open_px_m0'] - px0_c + px1_c - row['open_px_m1']) * CONTRACT_MULT
        else:
            pnl = (px0_c - row['open_px_m0'] + row['open_px_m1'] - px1_c) * CONTRACT_MULT
        pnl -= COMMISSION_PER_LEG * 4
        pnl_list.append(round(pnl, 2))
    ev_df[col_pnl] = pnl_list
    ev_df[col_hit] = ev_df[col_pnl].apply(lambda x: 1 if pd.notna(x) and x > 0 else (0 if pd.notna(x) else np.nan))

ev_df.to_csv(_out('events_all.csv'), index=False, encoding='utf-8-sig')
print(f'  有效事件：{len(ev_df):,}  → {_out("events_all.csv").name}')


# ══════════════════════════════════════════════════════════════
#  8. 诊断分析 & 图表
# ══════════════════════════════════════════════════════════════
print('[8/8] 诊断分析...')

SIGNALS = ['z_fwd', 'z_gamma', 'z_rho', 'z_eta']
SIGNAL_LABELS = {
    'z_fwd':   'z_fwd（远期方差）',
    'z_gamma': 'z_gamma（形状期限结构）',
    'z_rho':   'z_rho（偏度）',
    'z_eta':   'z_eta（vol-of-vol）',
}
C_GREEN = '#2ecc71'; C_RED = '#e74c3c'; C_GRAY = '#95a5a6'; C_DARK = '#2c3e50'
C_BLUE  = '#3498db'; C_ORANGE = '#e67e22'

# ── 8.1: 信号分布 ──────────────────────────────────────────
print('\n  --- 信号统计 ---')
for sig in SIGNALS:
    s = ev_df[sig].dropna()
    print(f'  {sig:8s}: n={len(s):,}  mean={s.mean():.3f}  std={s.std():.3f}  '
          f'p5={s.quantile(0.05):.2f}  p95={s.quantile(0.95):.2f}')

# ── 8.2: IC 表格 ──────────────────────────────────────────
print('\n  --- IC（Pearson / Spearman） ---')
ic_table = []
for sig in SIGNALS:
    row = {'signal': sig}
    for H in HOLD_WINDOWS:
        col = f'pnl_{H}m'
        sub = ev_df[[sig, col]].dropna()
        if len(sub) < 10:
            row[f'IC_{H}m'] = np.nan; row[f'rIC_{H}m'] = np.nan
            continue
        pc, _ = pearsonr(sub[sig], sub[col])
        sc, _ = spearmanr(sub[sig], sub[col])
        row[f'IC_{H}m']  = round(pc, 4)
        row[f'rIC_{H}m'] = round(sc, 4)
    ic_table.append(row)

ic_df = pd.DataFrame(ic_table)
print(ic_df.to_string(index=False))
ic_df.to_csv(_out('ic_table.csv'), index=False, encoding='utf-8-sig')

# ── 8.3: 分位数分析 ──────────────────────────────────────
print('\n  --- 分位数 PnL（z_fwd & z_gamma, 60分钟窗口） ---')
quintile_rows = []
for sig in SIGNALS:
    for H in [60, 240]:
        col = f'pnl_{H}m'
        sub = ev_df[[sig, col, 'direction']].dropna().copy()
        if len(sub) < 50: continue
        sub['quintile'] = pd.qcut(sub[sig], 5, labels=['Q1','Q2','Q3','Q4','Q5'])
        for q, g in sub.groupby('quintile', observed=True):
            quintile_rows.append({
                'signal': sig, 'hold_min': H, 'quintile': q,
                'n': len(g),
                'mean_pnl': round(g[col].mean(), 2),
                'hit_rate': round((g[col] > 0).mean(), 3),
                'sig_mean': round(g[sig].mean(), 3),
            })

q_df = pd.DataFrame(quintile_rows)
if not q_df.empty:
    for sig in SIGNALS:
        for H in [60, 240]:
            sub = q_df[(q_df['signal']==sig) & (q_df['hold_min']==H)]
            if sub.empty: continue
            print(f'\n  {sig} | hold={H}min')
            print(f"  {'Q':>3} | {'n':>5} | {'mean_pnl':>10} | {'hit_rate':>9} | {'sig_mean':>9}")
            for _, r in sub.iterrows():
                print(f"  {r['quintile']:>3} | {int(r['n']):>5} | {r['mean_pnl']:>10.2f} | "
                      f"{r['hit_rate']:>9.1%} | {r['sig_mean']:>9.3f}")
q_df.to_csv(_out('quintile_analysis.csv'), index=False, encoding='utf-8-sig')

# ── 8.4: 双向分析 ────────────────────────────────────────
print('\n  --- 双向分析 ---')
dir_rows = []
for direction, g in ev_df.groupby('direction'):
    for H in HOLD_WINDOWS:
        col = f'pnl_{H}m'
        sub = g[col].dropna()
        if len(sub) == 0: continue
        dir_rows.append({
            'direction': direction, 'hold_min': H,
            'n': len(sub), 'mean_pnl': round(sub.mean(), 2),
            'hit_rate': round((sub > 0).mean(), 3),
            'total_pnl': round(sub.sum(), 0),
        })
dir_df = pd.DataFrame(dir_rows)
if not dir_df.empty:
    print(dir_df.to_string(index=False))

# ── 8.5: Regime 条件 IC ─────────────────────────────────
print('\n  --- Regime 条件 IC（z_fwd, 60min）---')
for reg, g in ev_df.groupby('regime'):
    sub = g[['z_fwd', 'pnl_60m']].dropna()
    if len(sub) < 10: continue
    pc, _ = pearsonr(sub['z_fwd'], sub['pnl_60m'])
    print(f'  {reg}: n={len(sub):,}  IC={pc:.4f}  mean_pnl={sub["pnl_60m"].mean():.1f}')

# ══════════════════════════════════════════════════════════════
#  图表
# ══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 24))
gs  = gridspec.GridSpec(5, 4, figure=fig, hspace=0.55, wspace=0.38)

# 行1：信号分布
for j, sig in enumerate(SIGNALS):
    ax = fig.add_subplot(gs[0, j])
    vals = ev_df[sig].dropna()
    ax.hist(vals, bins=50, color=C_DARK, alpha=0.7, edgecolor='none')
    ax.axvline(0, color=C_GRAY, lw=1, ls='--')
    ax.axvline(-Z_ENTRY_MIN, color=C_RED, lw=1, ls=':')
    ax.axvline(Z_ENTRY_MIN,  color=C_RED, lw=1, ls=':')
    ax.set_title(SIGNAL_LABELS[sig], fontsize=9)
    ax.set_xlabel('z-score'); ax.set_ylabel('频次')
    mu, sd = vals.mean(), vals.std()
    ax.text(0.03, 0.95, f'μ={mu:.2f} σ={sd:.2f}', transform=ax.transAxes,
            fontsize=7, va='top')

# 行2：IC 随持仓时间衰减
ax_ic = fig.add_subplot(gs[1, :2])
for sig in SIGNALS:
    row = ic_df[ic_df['signal']==sig].iloc[0]
    ics = [row.get(f'IC_{H}m', np.nan) for H in HOLD_WINDOWS]
    ax_ic.plot(HOLD_WINDOWS, ics, marker='o', label=sig, lw=1.5)
ax_ic.axhline(0, color=C_GRAY, lw=0.8, ls='--')
ax_ic.set_xlabel('持仓时间（分钟）'); ax_ic.set_ylabel('Pearson IC')
ax_ic.set_title('各信号 IC 随持仓时间变化')
ax_ic.legend(fontsize=8); ax_ic.grid(alpha=0.3)

ax_ric = fig.add_subplot(gs[1, 2:])
for sig in SIGNALS:
    row = ic_df[ic_df['signal']==sig].iloc[0]
    rics = [row.get(f'rIC_{H}m', np.nan) for H in HOLD_WINDOWS]
    ax_ric.plot(HOLD_WINDOWS, rics, marker='s', label=sig, lw=1.5)
ax_ric.axhline(0, color=C_GRAY, lw=0.8, ls='--')
ax_ric.set_xlabel('持仓时间（分钟）'); ax_ric.set_ylabel('Spearman IC')
ax_ric.set_title('各信号 Rank IC 随持仓时间变化')
ax_ric.legend(fontsize=8); ax_ric.grid(alpha=0.3)

# 行3：分位数 PnL（z_fwd 和 z_gamma，60min）
for j, (sig, H) in enumerate([('z_fwd', 60), ('z_gamma', 60),
                               ('z_fwd', 240), ('z_gamma', 240)]):
    ax = fig.add_subplot(gs[2, j])
    sub = q_df[(q_df['signal']==sig) & (q_df['hold_min']==H)]
    if sub.empty:
        ax.text(0.5, 0.5, '无数据', ha='center', transform=ax.transAxes)
        continue
    colors = [C_GREEN if v > 0 else C_RED for v in sub['mean_pnl']]
    ax.bar(sub['quintile'], sub['mean_pnl'], color=colors, alpha=0.8)
    ax.axhline(0, color=C_GRAY, lw=0.8)
    ax2 = ax.twinx()
    ax2.plot(range(len(sub)), sub['hit_rate'], 'o--', color=C_BLUE, ms=5, lw=1)
    ax2.set_ylabel('胜率', color=C_BLUE, fontsize=8)
    ax2.tick_params(axis='y', labelcolor=C_BLUE, labelsize=7)
    ax.set_title(f'{sig} | {H}min  分位数PnL', fontsize=9)
    ax.set_ylabel('均值PnL(元)', fontsize=8)
    ax.tick_params(labelsize=8)

# 行4：双向 mean_pnl 随持仓时间
ax_dir = fig.add_subplot(gs[3, :2])
for direction, g in dir_df.groupby('direction'):
    color = C_BLUE if direction == 'buy_near' else C_ORANGE
    ax_dir.plot(g['hold_min'], g['mean_pnl'], marker='o', label=direction, color=color, lw=1.5)
ax_dir.axhline(0, color=C_GRAY, lw=0.8, ls='--')
ax_dir.set_xlabel('持仓时间（分钟）'); ax_dir.set_ylabel('均值净利(元)')
ax_dir.set_title('双向 mean PnL vs 持仓时间')
ax_dir.legend(); ax_dir.grid(alpha=0.3)

ax_dh = fig.add_subplot(gs[3, 2:])
for direction, g in dir_df.groupby('direction'):
    color = C_BLUE if direction == 'buy_near' else C_ORANGE
    ax_dh.plot(g['hold_min'], g['hit_rate'], marker='s', label=direction, color=color, lw=1.5)
ax_dh.axhline(0.5, color=C_GRAY, lw=0.8, ls='--')
ax_dh.set_xlabel('持仓时间（分钟）'); ax_dh.set_ylabel('胜率')
ax_dh.set_title('双向胜率 vs 持仓时间')
ax_dh.legend(); ax_dh.grid(alpha=0.3)

# 行5：z_fwd vs pnl 散点（60min）+ Regime 条件 IC
ax_sc = fig.add_subplot(gs[4, :2])
sub_sc = ev_df[['z_fwd', 'pnl_60m', 'direction']].dropna()
sub_sc = sub_sc[sub_sc['z_fwd'].abs() < 5]  # 裁掉极端值
colors_sc = [C_BLUE if d == 'buy_near' else C_ORANGE for d in sub_sc['direction']]
ax_sc.scatter(sub_sc['z_fwd'], sub_sc['pnl_60m'], c=colors_sc, alpha=0.15, s=8)
ax_sc.axhline(0, color=C_GRAY, lw=0.8); ax_sc.axvline(0, color=C_GRAY, lw=0.8)
ax_sc.set_xlabel('z_fwd'); ax_sc.set_ylabel('PnL 60min（元）')
ax_sc.set_title('z_fwd vs PnL@60min（蓝=buy_near 橙=sell_near）')
# 趋势线
try:
    z = np.polyfit(sub_sc['z_fwd'], sub_sc['pnl_60m'], 1)
    xp = np.linspace(sub_sc['z_fwd'].min(), sub_sc['z_fwd'].max(), 100)
    ax_sc.plot(xp, np.poly1d(z)(xp), 'k--', lw=1.2, label=f'slope={z[0]:.1f}')
    ax_sc.legend(fontsize=8)
except Exception:
    pass

ax_reg = fig.add_subplot(gs[4, 2:])
reg_colors = {'LOW': C_BLUE, 'MID': C_DARK, 'HIGH': C_RED}
for reg, g in ev_df.groupby('regime'):
    sub = g[['z_fwd', 'pnl_60m']].dropna()
    if len(sub) < 10: continue
    pc, _ = pearsonr(sub['z_fwd'], sub['pnl_60m'])
    ax_reg.bar(reg, pc, color=reg_colors.get(reg, C_GRAY), alpha=0.8,
               label=f'{reg} (IC={pc:.3f}, n={len(sub)})')
ax_reg.axhline(0, color=C_GRAY, lw=0.8)
ax_reg.set_title('z_fwd IC by Regime（60min）')
ax_reg.set_ylabel('IC')
ax_reg.legend(fontsize=8)

fig.suptitle(f's6.1 信号有效性诊断  |  {RUN_TS}\n'
             f'事件总数={len(ev_df):,}  双向  mid成交  多窗口 PnL',
             fontsize=12, y=1.01)
fig.savefig(_out('diagnostic.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'  → {_out("diagnostic.png").name}')

# ── 汇总打印 ─────────────────────────────────────────────
sep = '=' * 72
print(f'\n{sep}')
print(f' s6.1 诊断完成  |  run={RUN_TS}')
print(sep)
print(f'  信号事件总数：{len(ev_df):,}  （双向 × C/P × 每分钟）')
print(f'  有效持仓窗口：{HOLD_WINDOWS} 分钟')
print(f'\n  IC 汇总（Pearson）：')
print(ic_df[['signal'] + [f'IC_{H}m' for H in HOLD_WINDOWS]].to_string(index=False))
print(f'\n  各窗口全局 mean PnL：')
for H in HOLD_WINDOWS:
    col = f'pnl_{H}m'
    sub = ev_df[col].dropna()
    print(f'  {H:>4}min: n={len(sub):,}  mean={sub.mean():.1f}  '
          f'hit={((sub>0).mean()):.1%}  total={sub.sum():,.0f}')

print(f'\n[完成] 所有诊断输出在 {OUT_DIR}')
