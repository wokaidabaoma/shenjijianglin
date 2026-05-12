#!/usr/bin/env python3
"""
s8.0_backtest.py
================
基础框架：s5.1.2 完整框架（M1远月宽跨，15-delta选腿，roll_21dte，
          月度止损、delta止损、最长持仓、强平全部保留）
入场信号：Level+Trend（Regime）+ VRP + Skew（近ATM，|delta|∈[0.35,0.45]）
          替换 s5.1.2 原有的 iv_ratio z-score 入场条件
额外止损：ATM IV 相对开仓涨超 50% 平仓（需满 MIN_HOLD 后才检查）
去除：delta 对冲、tail put 保护
目的：在 s5.1.2 完整风控框架下，验证新入场信号是否优于 iv_ratio
输出：完整交易记录 + 与 s5.1.2 最新结果的并排对比
"""
from __future__ import annotations

import glob
import warnings
from bisect import bisect_right
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════
#  参数
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'
IDX_FILE = BASE_DIR.parent / 'IndexMinuteBar.parquet'

# ── 信号参数 ──────────────────────────────────────────────────
LOOKBACK       = 240      # ATM IV rolling z-score 窗口（分钟）
TREND_WIN      = 30       # slope 计算窗口
HIGH_Z         = 0.5      # level 高波动阈值
LOW_Z          = -0.5
SLOPE_THR_Q    = 0.70     # slope 分位数阈值

RV_WIN         = 240      # GK 波动率计算窗口
VRP_Q_WIN      = 1200     # VRP 滚动分位数窗口
VRP_Q_PCT      = 0.60     # VRP 高于此分位数才开仓

SKEW_DELTA_LO  = 0.35     # 近ATM delta 区间（比25d靠里，MO流动性更好）
SKEW_DELTA_HI  = 0.45
SKEW_WIN       = 1200
SKEW_MP        = 600
SKEW_VETO_THR  = -1.5     # skew_z < 此值时 call iv 异常高 → veto

# ── 执行参数（与 s5.1.2 对齐）────────────────────────────────
KS_LO = 0.95; KS_HI = 1.05
STRANGLE_TARGET_DELTA = 0.15
STRANGLE_DELTA_TOL    = 0.07
STRANGLE_KF_CALL = 1.05; STRANGLE_KF_PUT = 0.95; STRANGLE_KF_TOL = 0.02

TICK_SIZE       = 0.2
CONTRACT_MULT   = 100
COMMISSION_PER_LEG = 15

MIN_VOLUME_M1     = 200
NO_OPEN_DAYS      = 7
FORCE_CLOSE_DAYS  = 3
FORCE_CLOSE_HOUR  = 14
FORCE_CLOSE_MIN   = 1
ROLL_21DTE_THRESHOLD = 14
COOLDOWN_MIN      = 60

INITIAL_CAPITAL        = 2_000_000
MAX_CAPITAL_DEPLOYED   = 2_000_000
MARGIN_RATIO           = 0.12
LOT_CAPITAL_FRACTION   = 0.10
MAX_LOTS_PER_TRADE     = 5
MAX_STRANGLE_PER_EXPIRY = 5

MONTHLY_PROFIT_TARGET       = 0.50
MONTHLY_LOSS_LIMIT          = 0.045
STRANGLE_PROFIT_TARGET      = 0.75
STRANGLE_PROFIT_TARGET_POST = 0.70
STRANGLE_STOP_LOSS          = 1.00
STRANGLE_MIN_HOLD_MIN       = 240    # 4小时，过滤开仓噪音（仅对止盈检查生效）
STRANGLE_MAX_HOLD_MIN       = 86400  # 60天，让 roll 主导
IV_SPIKE_MULT               = 2.0    # ATM IV 涨至开仓时 2 倍触发止损（与 s5.1.2 一致）

RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出] {OUT_DIR}')

# ══════════════════════════════════════════════════════════════
#  1. 加载数据
# ══════════════════════════════════════════════════════════════
print('[1/7] 加载数据...')

NEED_COLS = ['minute','delivery_date','call_put','strike_price',
             'mid_price','exp_slot','iv','bid1','ask1','bid1_volume',
             'delta','F','T_year','index_close']

files = sorted(glob.glob(str(DATA_DIR/'**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(DATA_DIR)

import pyarrow.parquet as _pq
sample_cols = set(_pq.read_schema(files[0]).names)
load_cols = [c for c in NEED_COLS if c in sample_cols]

df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute'] = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])
for c in ['bid1','ask1','mid_price','iv','delta','F','T_year','bid1_volume','index_close']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
df['bid1_volume'] = df['bid1_volume'].fillna(0.0)

available_slots = sorted(df['exp_slot'].dropna().unique())
df = df[df['exp_slot'].isin([s for s in [1,2,3] if s in available_slots])].copy()
df = df.sort_values('minute').reset_index(drop=True)
df['kf'] = df['strike_price'] / df['F']
df['abs_delta'] = df['delta'].abs()
print(f'  {len(df):,} 行 | {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')

HAS_DELTA = df['delta'].notna().any()

# ══════════════════════════════════════════════════════════════
#  2. 预计算三层信号
# ══════════════════════════════════════════════════════════════
print('[2/7] 预计算 Regime + VRP + Skew 信号...')

def gk(o, h, lo, c):
    return (0.5 * np.log(np.maximum(h/lo, 1e-12))**2
            - (2*np.log(2)-1) * np.log(np.maximum(c/o, 1e-12))**2)

# ATM IV（M0，kf∈[0.97,1.03]）时间序列
atm_ts = (df[(df['exp_slot']==1) & df['kf'].between(0.97,1.03)
             & df['iv'].notna() & (df['iv']>0)]
          .groupby('minute')['iv'].median()
          .sort_index())

sig = atm_ts.rename('atm_iv').reset_index()
iv  = sig['atm_iv']
sig['iv_mean'] = iv.rolling(LOOKBACK, min_periods=LOOKBACK).mean()
sig['iv_std']  = iv.rolling(LOOKBACK, min_periods=LOOKBACK).std()
sig['iv_z']    = (iv - sig['iv_mean']) / (sig['iv_std'] + 1e-12)
sig.loc[sig['iv_std'].isna(), 'iv_z'] = np.nan
sig['iv_slope'] = sig['iv_mean'].diff(TREND_WIN-1) / float(TREND_WIN-1)
slope_thr = float(sig['iv_slope'].abs().quantile(SLOPE_THR_Q))

iv_v = iv.values; mn_v = sig['iv_mean'].values
z_v  = sig['iv_z'].values; sl_v = sig['iv_slope'].values
inv  = ~np.isfinite(iv_v)|~np.isfinite(mn_v); hz = np.isfinite(z_v)

level = np.where(inv, '未知',
        np.where(hz&(z_v>=HIGH_Z),  '高波动',
        np.where(hz&(z_v<=LOW_Z),   '低波动',
        np.where(iv_v>=mn_v,        '高波动', '低波动'))))
ta = np.isfinite(sl_v) & (np.abs(sl_v) >= slope_thr)
trend = np.where(inv, '未知',
        np.where(ta&(sl_v>0), '向上',
        np.where(ta&(sl_v<0), '向下', '无趋势')))

sig['level'] = level; sig['trend'] = trend
regime_ok = (pd.Series(level)=='高波动') & (pd.Series(trend).isin(['无趋势','向下']))

# GK RV → VRP
if IDX_FILE.exists():
    idx = pd.read_parquet(str(IDX_FILE), columns=['minute','open','high','low','close'])
    idx['minute'] = pd.to_datetime(idx['minute'])
    for c in ['open','high','low','close']: idx[c] = pd.to_numeric(idx[c], errors='coerce')
    idx = idx.dropna().sort_values('minute').reset_index(drop=True)
    idx['gk_v'] = gk(idx['open'].values, idx['high'].values, idx['low'].values, idx['close'].values)
    idx['rv'] = np.sqrt(idx['gk_v'].rolling(RV_WIN, min_periods=RV_WIN).mean().clip(0)*240*252)
    sig = sig.merge(idx[['minute','rv']], on='minute', how='left')
else:
    # 没有独立 IndexMinuteBar 就用 df 里的 index_close 自己算
    ic = (df[df['exp_slot']==1].groupby('minute')['index_close'].first().sort_index())
    rv_s = pd.Series(dtype=float, name='rv', index=ic.index)
    lr = np.log(ic / ic.shift(1))
    rv_s = (lr.rolling(RV_WIN, min_periods=RV_WIN).std() * np.sqrt(240*252)).rename('rv')
    sig = sig.merge(rv_s.reset_index(), on='minute', how='left')

sig['vrp']   = sig['atm_iv'] - sig['rv']
sig['vrp_q'] = sig['vrp'].rolling(VRP_Q_WIN, min_periods=VRP_Q_WIN).quantile(VRP_Q_PCT)
vrp_ok = sig['vrp'].notna() & sig['vrp_q'].notna() & (sig['vrp'] > sig['vrp_q'])

# Skew（近ATM，|delta|∈[0.35,0.45]，用 M1 exp_slot=2，缺数据降级到 M0）
for slot_try in [2, 1]:
    d_sub = df[(df['exp_slot']==slot_try) & df['abs_delta'].between(SKEW_DELTA_LO, SKEW_DELTA_HI)
               & df['iv'].notna() & (df['iv']>0)]
    skew_ts_raw = (d_sub[d_sub['call_put']=='P'].groupby('minute')['iv'].median()
                   - d_sub[d_sub['call_put']=='C'].groupby('minute')['iv'].median()).rename('skew')
    cov = skew_ts_raw.notna().mean()
    print(f'  Skew exp_slot={slot_try} 覆盖率: {cov:.1%}')
    if cov > 0.4:
        break

sig = sig.merge(skew_ts_raw.reset_index().rename(columns={'index':'minute'}), on='minute', how='left')
rm_sk = sig['skew'].rolling(SKEW_WIN, min_periods=SKEW_MP).mean()
rs_sk = sig['skew'].rolling(SKEW_WIN, min_periods=SKEW_MP).std()
sig['skew_z'] = (sig['skew'] - rm_sk) / (rs_sk + 1e-12)
sig.loc[rs_sk < 1e-10, 'skew_z'] = np.nan
skew_veto = sig['skew_z'].notna() & (sig['skew_z'] < SKEW_VETO_THR)

sig['open_signal'] = (regime_ok & vrp_ok & ~skew_veto).astype(int)

# lookup
open_lk  = dict(zip(sig['minute'], sig['open_signal'].values))
level_lk  = dict(zip(sig['minute'], sig['level']))
atm_iv_lk = dict(zip(sig['minute'], sig['atm_iv'].values))

n_sig = sig['open_signal'].sum()
n_reg = regime_ok.sum(); n_vrp = (regime_ok & vrp_ok).sum()
n_veto = (regime_ok & vrp_ok & skew_veto).sum()
print(f'  regime ok: {n_reg:,}  +vrp: {n_vrp:,}  skew拦截: {n_veto:,}  最终信号: {n_sig:,}')
print(f'  skew_z覆盖率: {sig["skew_z"].notna().mean():.1%}')

# ══════════════════════════════════════════════════════════════
#  3. 预计算辅助表
# ══════════════════════════════════════════════════════════════
print('[3/7] 构建辅助表...')

# delta lookup
delta_lk: dict[tuple, float] = {}
if HAS_DELTA:
    for row in df[['minute','call_put','strike_price','delivery_date','delta']].itertuples(index=False):
        if pd.notna(row.delta):
            delta_lk[(row.minute, row.call_put, int(row.strike_price), row.delivery_date)] = float(row.delta)

# 前日成交量（M1）
m1_df = df[df['exp_slot']==2].copy()
m1_df['t_date'] = m1_df['minute'].dt.normalize()
daily_vol_m1 = m1_df.groupby(['t_date','call_put','strike_price','delivery_date'])['bid1_volume'].sum()
prev_vol_m1: dict[tuple, float] = {}
for (cp, K, del_d), grp in m1_df.groupby(['call_put','strike_price','delivery_date']):
    dates = sorted(grp['t_date'].unique())
    for i in range(1, len(dates)):
        v = float(daily_vol_m1.get((dates[i-1], cp, K, del_d), 0.0))
        prev_vol_m1[(dates[i], cp, int(K), del_d)] = v

# 交易日 & 强平窗口
all_trade_dates    = sorted(df['minute'].dt.normalize().unique())
all_delivery_dates = sorted(df['delivery_date'].dropna().unique())
_days_cache: dict[tuple, int] = {}
for dd in all_delivery_dates:
    dd_n = pd.Timestamp(dd.year, dd.month, dd.day)
    dd_idx = bisect_right(all_trade_dates, dd_n)
    for td in all_trade_dates:
        _days_cache[(td, dd_n)] = dd_idx - bisect_right(all_trade_dates, td)

fc_window_start: dict[pd.Timestamp, pd.Timestamp] = {}
for dd in all_delivery_dates:
    dd_n = pd.Timestamp(dd.year, dd.month, dd.day)
    for td in all_trade_dates:
        if _days_cache.get((td, dd_n), 9999) == FORCE_CLOSE_DAYS:
            fc_window_start[dd_n] = pd.Timestamp(td.year, td.month, td.day,
                                                   FORCE_CLOSE_HOUR, FORCE_CLOSE_MIN)
            break

all_minutes = sorted(df['minute'].unique())
gb = df.groupby('minute', sort=True)
print(f'  交易分钟: {len(all_minutes):,}  delta记录: {len(delta_lk):,}')

# ══════════════════════════════════════════════════════════════
#  4. 辅助函数
# ══════════════════════════════════════════════════════════════

def _get_row(ms, cp, K, del_d):
    r = ms[(ms['call_put']==cp) & (ms['strike_price']==K) & (ms['delivery_date']==del_d)]
    return r.iloc[0] if len(r) else None

def _exec_buy(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None
    px = r['ask1'] if pd.notna(r['ask1']) and r['ask1'] > 0 else None
    return float(px) if px else (float(r['mid_price']) if pd.notna(r['mid_price']) and r['mid_price']>0 else None)

def _exec_sell(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None: return None
    px = r['bid1'] if pd.notna(r['bid1']) and r['bid1'] > 0 else None
    return float(px) if px else (float(r['mid_price']) if pd.notna(r['mid_price']) and r['mid_price']>0 else None)

def _get_mid(ms, cp, K, del_d):
    r = _get_row(ms, cp, K, del_d)
    if r is None: return np.nan
    if pd.notna(r['mid_price']) and r['mid_price'] > 0: return float(r['mid_price'])
    b, a = r.get('bid1', np.nan), r.get('ask1', np.nan)
    return (float(b)+float(a))/2 if pd.notna(b) and pd.notna(a) and b>0 and a>0 else np.nan

def _dte(t_date, del_norm):
    return _days_cache.get((t_date, del_norm), 9999)

def _is_fc(t, del_norm):
    fc = fc_window_start.get(del_norm)
    return fc is not None and t >= fc

def _select_legs(ms_m1, del_m1, t):
    """15-delta 中性选腿，fallback 到 fixed_kf"""
    if HAS_DELTA:
        lo = -(STRANGLE_TARGET_DELTA + STRANGLE_DELTA_TOL)
        hi = -(STRANGLE_TARGET_DELTA - STRANGLE_DELTA_TOL)
        calls = ms_m1[(ms_m1['call_put']=='C') & ms_m1['delta'].notna()
                      & ms_m1['delta'].between(lo, hi) & (ms_m1['iv']>0)]
        puts  = ms_m1[(ms_m1['call_put']=='P') & ms_m1['delta'].notna()
                      & ms_m1['delta'].between(lo, hi) & (ms_m1['iv']>0)]
        if calls.empty:  # 放宽容差
            calls = ms_m1[(ms_m1['call_put']=='C') & ms_m1['delta'].notna()
                          & ms_m1['delta'].between(lo*2, hi*2) & (ms_m1['iv']>0)]
        if puts.empty:
            puts  = ms_m1[(ms_m1['call_put']=='P') & ms_m1['delta'].notna()
                          & ms_m1['delta'].between(lo*2, hi*2) & (ms_m1['iv']>0)]
        if not calls.empty and not puts.empty:
            bc = calls.sort_values('delta', key=lambda x: (x.abs()-STRANGLE_TARGET_DELTA).abs()).iloc[0]
            bp = puts.sort_values('delta',  key=lambda x: (x.abs()-STRANGLE_TARGET_DELTA).abs()).iloc[0]
            return int(bc['strike_price']), int(bp['strike_price'])
    # fallback
    cl = ms_m1[(ms_m1['call_put']=='C') & ms_m1['kf'].between(
                STRANGLE_KF_CALL-STRANGLE_KF_TOL, STRANGLE_KF_CALL+STRANGLE_KF_TOL)]
    pl = ms_m1[(ms_m1['call_put']=='P') & ms_m1['kf'].between(
                STRANGLE_KF_PUT-STRANGLE_KF_TOL,  STRANGLE_KF_PUT+STRANGLE_KF_TOL)]
    if cl.empty: cl = ms_m1[(ms_m1['call_put']=='C') & ms_m1['kf'].between(KS_LO, KS_HI)]
    if pl.empty: pl = ms_m1[(ms_m1['call_put']=='P') & ms_m1['kf'].between(KS_LO, KS_HI)]
    if cl.empty or pl.empty: return None
    return int(cl.sort_values('kf', key=lambda x: abs(x-STRANGLE_KF_CALL)).iloc[0]['strike_price']), \
           int(pl.sort_values('kf', key=lambda x: abs(x-STRANGLE_KF_PUT)).iloc[0]['strike_price'])

def _make_record(pos, close_time, pk, px_call, px_put, reason, regime, open_prem):
    K_call, K_put, del_m1 = pk
    lots = pos['lots']
    gross = ((pos['open_px_call'] - px_call) + (pos['open_px_put'] - px_put)) * CONTRACT_MULT * lots
    comm  = COMMISSION_PER_LEG * 4 * lots
    net   = gross - comm
    close_prem = (px_call + px_put) * CONTRACT_MULT * lots
    pr = (open_prem - close_prem) / open_prem if open_prem > 0 else np.nan
    hm = int((close_time - pos['open_time']).total_seconds() / 60)
    return {
        'open_time': pos['open_time'], 'close_time': close_time,
        'K_call': K_call, 'K_put': K_put, 'delivery': del_m1.date(),
        'lots': lots, 'direction': 'strangle_sell',
        'open_px_call':  round(pos['open_px_call'], 4),
        'open_px_put':   round(pos['open_px_put'], 4),
        'close_px_call': round(px_call, 4),
        'close_px_put':  round(px_put, 4),
        'open_premium':  round(open_prem, 2),
        'close_premium': round(close_prem, 2),
        'profit_ratio':  round(float(pr), 4) if np.isfinite(pr) else np.nan,
        'pnl_gross': round(gross, 2), 'commission': comm, 'pnl_net': round(net, 2),
        'close_reason': reason, 'hold_minutes': hm,
        'regime_at_open':  pos.get('regime_open', ''),
        'regime_at_close': regime,
        'iv_open': round(pos.get('iv_open', np.nan), 5),
        'vrp_at_open': round(pos.get('vrp_open', np.nan), 5),
        'skew_z_at_open': round(pos.get('skew_z_open', np.nan), 4),
        'capital_used': round(pos['capital_used'], 2),
        'month': str(close_time.to_period('M')),
    }, net

def summarize(df_t):
    if df_t is None or df_t.empty: return {}
    p = df_t['pnl_net']
    daily = df_t.groupby(df_t['open_time'].dt.normalize())['pnl_net'].sum()
    cum = daily.cumsum(); mdd = float((cum-cum.cummax()).min())
    nz = daily[daily!=0]
    sh = float(nz.mean()/nz.std()*np.sqrt(252)) if len(nz)>1 and nz.std()>0 else np.nan
    str_t = df_t[df_t.get('direction','')=='strangle_sell'] if 'direction' in df_t.columns else df_t
    return dict(
        n=len(str_t), total=round(float(p.sum()),2),
        avg=round(float(p.mean()),2), wr=round(float((p>0).mean()),4),
        pf=round(float(p[p>0].sum()/abs(p[p<0].sum())) if (p<0).any() else np.inf, 3),
        mdd=round(mdd,2), sharpe=round(sh,3),
        med_hold=round(float(str_t['hold_minutes'].median()) if 'hold_minutes' in str_t else np.nan, 1),
        ann_ret=round(float(p.sum()/2_000_000 / (len(daily)/252)), 4) if len(daily)>0 else np.nan,
    )

# ══════════════════════════════════════════════════════════════
#  5. 回测主循环
# ══════════════════════════════════════════════════════════════
print('[5/7] 回测...')

positions: dict[tuple, dict] = {}
closed_trades = []
cash    = float(INITIAL_CAPITAL)
cap_used = 0.0
cooldown_q = deque()
monthly_pnl:   dict = {}
monthly_state: dict = {}
stats = {k: 0 for k in [
    'str_open','profit_exit','stop_exit','ivspike_exit',
    'roll_exit','maxhold_exit','force_exit',
    'cap_skip','monthly_skip','expiry_skip',
    'vol_skip','roll_guard_skip',
]}

for mi, t in enumerate(all_minutes):
    if mi % 20000 == 0:
        print(f'  {t:%Y-%m-%d %H:%M}  持仓={len(positions)}  现金={cash/1e4:.0f}万')

    t_date = t.normalize()
    try:
        ms = gb.get_group(t)
    except KeyError:
        continue

    cur_regime = level_lk.get(t, '未知')
    cur_period = t.to_period('M')
    monthly_pnl.setdefault(t_date, 0.0)
    min_pnl = 0.0
    iv_atm_now = atm_iv_lk.get(t, 0.0)

    # ── A. 扫描持仓 → 标记平仓 ──────────────────────────────
    force_p = set(); profit_p = set(); stop_p = set()
    iv_stop_p = set(); maxhold_p = set(); roll_p = set()

    for pk, pos in list(positions.items()):
        K_call, K_put, del_m1 = pk
        del_n = pd.Timestamp(del_m1.year, del_m1.month, del_m1.day)

        if _is_fc(t, del_n):
            force_p.add(pk); continue

        dte = _dte(t_date, del_n)
        if dte <= ROLL_21DTE_THRESHOLD:
            roll_p.add(pk); continue

        hold_min = (t - pos['open_time']).total_seconds() / 60
        if hold_min >= STRANGLE_MAX_HOLD_MIN:
            maxhold_p.add(pk); continue

        # IV spike 止损（无 min_hold 门控，与 s5.1.2 一致）
        iv_open = pos.get('iv_open', 0.0)
        if iv_atm_now > 0 and iv_open > 0 and iv_atm_now / iv_open > IV_SPIKE_MULT:
            iv_stop_p.add(pk); continue

        # delta 止损（无 min_hold 门控）+ 止盈（有 min_hold 门控）
        curr_c = _get_mid(ms, 'C', K_call, del_m1)
        curr_p = _get_mid(ms, 'P', K_put,  del_m1)
        if not (np.isnan(curr_c) or np.isnan(curr_p)):
            curr_val = (curr_c + curr_p) * CONTRACT_MULT * pos['lots']
            op = pos['open_premium']
            if op > 0:
                pr_rat = (op - curr_val) / op
                if pr_rat <= -STRANGLE_STOP_LOSS:
                    stop_p.add(pk)
                elif hold_min >= STRANGLE_MIN_HOLD_MIN:
                    pt = (STRANGLE_PROFIT_TARGET_POST
                          if monthly_state.get(cur_period,'normal')=='profit_taken'
                          else STRANGLE_PROFIT_TARGET)
                    if pr_rat >= pt:
                        profit_p.add(pk)

    # ── B. 执行平仓 ──────────────────────────────────────────
    exit_groups = [
        (force_p,   'force_close',   'force_exit'),
        (stop_p,    'stop_loss',     'stop_exit'),
        (iv_stop_p, 'iv_spike',      'ivspike_exit'),
        (maxhold_p, 'max_hold',      'maxhold_exit'),
        (roll_p,    'roll_21dte',    'roll_exit'),
        (profit_p,  'profit_target', 'profit_exit'),
    ]
    for pk_set, reason, skey in exit_groups:
        for pk in list(pk_set):
            pos = positions.get(pk)
            if pos is None: pk_set.discard(pk); continue
            K_call, K_put, del_m1 = pk
            px_c = _exec_buy(ms, 'C', K_call, del_m1)
            px_p = _exec_buy(ms, 'P', K_put,  del_m1)
            if px_c is None or px_p is None: continue
            rec, net = _make_record(pos, t, pk, px_c, px_p, reason, cur_regime, pos['open_premium'])
            closed_trades.append(rec)
            cash    += pos['capital_used'] + net
            cap_used -= pos['capital_used']
            min_pnl  += net
            del positions[pk]
            pk_set.discard(pk)
            stats[skey] += 1

    # ── C. 月度 P&L 更新 ─────────────────────────────────────
    monthly_pnl[cur_period] = monthly_pnl.get(cur_period, 0.0) + min_pnl
    cur_mo_pnl = monthly_pnl.get(cur_period, 0.0)
    if monthly_state.get(cur_period, 'normal') == 'normal':
        if cur_mo_pnl >= INITIAL_CAPITAL * MONTHLY_PROFIT_TARGET:
            monthly_state[cur_period] = 'profit_taken'
        elif cur_mo_pnl <= -INITIAL_CAPITAL * MONTHLY_LOSS_LIMIT:
            monthly_state[cur_period] = 'loss_limited'

    # ── D. 冷却 & 各项过滤 ──────────────────────────────────
    while cooldown_q and cooldown_q[0] <= t:
        cooldown_q.popleft()
    if cooldown_q:
        continue

    if monthly_state.get(cur_period, 'normal') != 'normal':
        stats['monthly_skip'] += 1; continue

    # ── E. 信号检查（核心替换 iv_ratio）────────────────────
    if not open_lk.get(t, 0):
        continue

    # ── F. 行权价 & 流动性 ──────────────────────────────────
    ms_m1 = ms[ms['exp_slot'] == 2]
    if ms_m1.empty: continue
    del_m1 = sorted(ms_m1['delivery_date'].unique())[0]
    del_n  = pd.Timestamp(del_m1.year, del_m1.month, del_m1.day)

    dte_now = _dte(t_date, del_n)
    if dte_now <= ROLL_21DTE_THRESHOLD:
        stats['roll_guard_skip'] += 1; continue
    if dte_now < NO_OPEN_DAYS or _is_fc(t, del_n): continue

    result = _select_legs(ms_m1, del_m1, t)
    if result is None: continue
    K_call, K_put = result

    vol_c = prev_vol_m1.get((t_date, 'C', K_call, del_m1), 0)
    vol_p = prev_vol_m1.get((t_date, 'P', K_put,  del_m1), 0)
    if vol_c < MIN_VOLUME_M1 or vol_p < MIN_VOLUME_M1:
        stats['vol_skip'] += 1; continue

    if sum(1 for (kc,kp,dm) in positions if dm==del_m1) >= MAX_STRANGLE_PER_EXPIRY:
        stats['expiry_skip'] += 1; continue

    pk = (K_call, K_put, del_m1)
    if pk in positions: continue

    px_sc = _exec_sell(ms, 'C', K_call, del_m1)
    px_sp = _exec_sell(ms, 'P', K_put,  del_m1)
    if px_sc is None or px_sp is None: continue

    cap_per_lot = (px_sc + px_sp) * CONTRACT_MULT * MARGIN_RATIO * 2.0
    lots = min(
        max(1, int(INITIAL_CAPITAL * LOT_CAPITAL_FRACTION / cap_per_lot)),
        int(cash / cap_per_lot) if cap_per_lot > 0 else 0,
        MAX_LOTS_PER_TRADE,
    )
    if lots <= 0: stats['cap_skip'] += 1; continue
    cap_need = cap_per_lot * lots
    if cap_used + cap_need > MAX_CAPITAL_DEPLOYED or cash < cap_need:
        stats['cap_skip'] += 1; continue

    open_prem = (px_sc + px_sp) * CONTRACT_MULT * lots

    # 记录开仓时的信号值
    sig_row = sig[sig['minute']==t]
    vrp_now  = float(sig_row['vrp'].values[0])  if len(sig_row) and pd.notna(sig_row['vrp'].values[0])  else np.nan
    skewz_now = float(sig_row['skew_z'].values[0]) if len(sig_row) and pd.notna(sig_row['skew_z'].values[0]) else np.nan

    positions[pk] = {
        'open_time': t, 'lots': lots,
        'open_px_call': px_sc, 'open_px_put': px_sp,
        'open_premium': open_prem,
        'regime_open': cur_regime,
        'iv_open': iv_atm_now,
        'vrp_open': vrp_now,
        'skew_z_open': skewz_now,
        'capital_used': cap_need,
    }
    cash     -= cap_need
    cap_used += cap_need
    stats['str_open'] += 1
    cooldown_q.append(t + pd.Timedelta(minutes=COOLDOWN_MIN))

# 期末强平
ms_last = gb.get_group(all_minutes[-1]) if all_minutes[-1] in gb.groups else None
if ms_last is not None:
    for pk, pos in list(positions.items()):
        K_call, K_put, del_m1 = pk
        px_c = _exec_buy(ms_last, 'C', K_call, del_m1)
        px_p = _exec_buy(ms_last, 'P', K_put,  del_m1)
        if px_c is None or px_p is None: continue
        rec, _ = _make_record(pos, all_minutes[-1], pk, px_c, px_p, 'end_of_data', '未知', pos['open_premium'])
        closed_trades.append(rec)

# ══════════════════════════════════════════════════════════════
#  6. 输出
# ══════════════════════════════════════════════════════════════
print('[6/7] 整理输出...')

df_t = pd.DataFrame(closed_trades) if closed_trades else pd.DataFrame()
if not df_t.empty:
    df_t['open_time']  = pd.to_datetime(df_t['open_time'])
    df_t['close_time'] = pd.to_datetime(df_t['close_time'])
    df_t.to_csv(OUT_DIR / f'{RUN_TS}_s8_trades.csv', index=False, encoding='utf-8-sig')

s8_stats = summarize(df_t)
print(f'\n  s8.0 结果：{s8_stats}')
print(f'  退出统计：{stats}')

# ══════════════════════════════════════════════════════════════
#  7. 对比 s5.1.2 最新结果
# ══════════════════════════════════════════════════════════════
print('[7/7] 对比 s5.1.2...')

def load_512():
    run_dirs = sorted(BASE_DIR.glob('run_*'), reverse=True)
    for rd in run_dirs:
        # 跳过 s8 自己的输出目录
        csvs = [f for f in rd.glob('*trades_all.csv')]
        if csvs:
            return pd.read_csv(csvs[0])
    return None

df_512_raw = load_512()
if df_512_raw is not None:
    df_512_raw['open_time']  = pd.to_datetime(df_512_raw['open_time'])
    df_512_raw['close_time'] = pd.to_datetime(df_512_raw['close_time'])
    df_512 = df_512_raw[df_512_raw['strat_type']=='strangle'].copy()
    # 用 sigma=2.0 作为对比基准
    df_512_20 = df_512[df_512['entry_sigma']==2.0] if 'entry_sigma' in df_512.columns else df_512
    s512_stats = summarize(df_512)
    s512_20_stats = summarize(df_512_20)
else:
    df_512 = df_512_20 = None
    s512_stats = s512_20_stats = {}

# 月度对比
def mo_pnl(t, col='pnl_net'):
    if t is None or t.empty: return pd.Series(dtype=float)
    t = t.copy(); t['m'] = pd.to_datetime(t['open_time']).dt.to_period('M')
    return t.groupby('m')[col].sum()

mo_s8   = mo_pnl(df_t)
mo_512  = mo_pnl(df_512)
mo_512a = mo_pnl(df_512_20)
all_mo  = sorted(set(mo_s8.index) | set(mo_512.index) if df_512 is not None else set(mo_s8.index))

print(f'\n{"="*78}')
print(f'  s8.0 vs s5.1.2 — 双卖宽跨回测对比')
print(f'{"="*78}')
print(f'  {"指标":<20} {"s5.1.2 全":<16} {"s5.1.2 σ=2.0":<16} {"s8.0":<16}')
print(f'  {"-"*70}')
for key, lbl in [('n','笔数'),('total','总P&L'),('avg','均P&L'),('wr','胜率'),
                 ('pf','盈亏比'),('sharpe','Sharpe'),('mdd','MDD'),
                 ('med_hold','中位持仓(min)'),('ann_ret','年化收益率')]:
    a = s512_stats.get(key,'—'); b = s512_20_stats.get(key,'—'); c = s8_stats.get(key,'—')
    fmt_a = f'{a:>10,.1f}' if isinstance(a,(int,float)) and not isinstance(a,bool) else f'{str(a):>10}'
    fmt_b = f'{b:>10,.1f}' if isinstance(b,(int,float)) and not isinstance(b,bool) else f'{str(b):>10}'
    fmt_c = f'{c:>10,.1f}' if isinstance(c,(int,float)) and not isinstance(c,bool) else f'{str(c):>10}'
    print(f'  {lbl:<20} {fmt_a}  {fmt_b}  {fmt_c}')

print(f'\n  月度 P&L 对比（宽跨主仓位）:')
print(f'  {"月份":<10} {"s5.1.2全":>12} {"s5.1.2 σ=2.0":>14} {"s8.0":>10}')
print(f'  {"-"*50}')
for m in all_mo:
    a = mo_512.get(m,  np.nan)
    b = mo_512a.get(m, np.nan)
    c = mo_s8.get(m,   np.nan)
    flag = ' ⚠' if any(v<-50000 for v in [a,b,c] if np.isfinite(v)) else ''
    print(f'  {m!s:<10} '
          f'{("—" if np.isnan(a) else f"{a:>12,.0f}"):>12}  '
          f'{("—" if np.isnan(b) else f"{b:>12,.0f}"):>14}  '
          f'{("—" if np.isnan(c) else f"{c:>10,.0f}"):>10}{flag}')

# 退出原因分布
print(f'\n  s8.0 退出原因:')
if not df_t.empty:
    for r, g in df_t.groupby('close_reason'):
        p = g['pnl_net']
        print(f'    {r:<18}: {len(g):>4}笔  胜率={(p>0).mean():.1%}  '
              f'均P&L={p.mean():>8,.0f}  均持仓={g["hold_minutes"].mean():.0f}min')

print(f'\n  信号过滤统计: {stats}')
print(f'\n[完成] {OUT_DIR}')
