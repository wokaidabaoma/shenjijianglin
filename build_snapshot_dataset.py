#!/usr/bin/env python3
"""
build_snapshot_dataset.py
从 MOSnapshot tick 数据构建同步期权链快照数据集（用于波动率曲面套利回测）

核心解决的问题：
  原 mo_greeks_minute 数据中，同一分钟内各合约的 bid/ask 来自不同时刻，
  index_close 来自分钟 bar 收盘，导致跨合约 IV 不同步。
  本脚本以 30 秒为单位生成固定时间网格快照，每个快照内所有合约使用
  同一时刻的 index_close，bid/ask 来自各合约截止该时刻的最新报价。

输出：
  output/option_snapshots/{YYYYMMDD}.parquet  每行 = (快照时刻, 合约)
  output/surface_params/{YYYYMMDD}.parquet    每行 = (快照时刻, exp_slot)

用法：
  python3 build_snapshot_dataset.py
  python3 build_snapshot_dataset.py --start 20240703 --end 20241231
  python3 build_snapshot_dataset.py --workers 4 --validate
"""

from __future__ import annotations

import argparse
import glob
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta, time as dtime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm as _norm

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════
#  路径 & 常量
# ══════════════════════════════════════════════════════════════

BASE_DIR      = Path(__file__).parent
SNAP_DIR      = BASE_DIR / 'MO_Tick_Data'
INDEX_BAR_PATH = BASE_DIR / 'IndexMinuteBar.parquet'
OUTPUT_SNAP_DIR  = BASE_DIR / 'output' / 'option_snapshots'
OUTPUT_SURF_DIR  = BASE_DIR / 'output' / 'surface_params'

R                  = 0.025      # 无风险利率（年化连续复利）
MULTIPLIER         = 100        # 合约乘数
SNAP_INTERVAL_SEC  = 30         # 快照间隔（秒）
MAX_QUOTE_AGE_SEC  = 60         # 报价最大时效（秒）
MIN_F_STRIKES      = 3          # 计算 F 最少有效行权价数

# IV 过滤条件
IV_MONEYNESS_LO  = 0.85
IV_MONEYNESS_HI  = 1.15
IV_SPREAD_MAX    = 0.20         # (ask-bid)/mid < 0.20
IV_MIN           = 0.01
IV_MAX           = 3.0

# SSVI 拟合
SSVI_MIN_STRIKES = 4
SSVI_KF_LO       = 0.85
SSVI_KF_HI       = 1.15

_norm_cdf = _norm.cdf
_norm_pdf = _norm.pdf


# ══════════════════════════════════════════════════════════════
#  1. 日期 / 合约信息工具
# ══════════════════════════════════════════════════════════════

def third_friday(year: int, month: int) -> date:
    """返回给定年月的第三个周五（MO 期权标准到期日）。"""
    d = date(year, month, 1)
    offset = (4 - d.weekday()) % 7   # 到第一个周五的天数
    return d + timedelta(days=offset + 14)


_delivery_cache: dict[str, date] = {}

def get_delivery_date(contract_month: str) -> date:
    """contract_month 如 '2407' → 实际交割日（第三个周五）。"""
    if contract_month in _delivery_cache:
        return _delivery_cache[contract_month]
    yr  = 2000 + int(contract_month[:2])
    mo  = int(contract_month[2:])
    d   = third_friday(yr, mo)
    _delivery_cache[contract_month] = d
    return d


def parse_security_code(code: str) -> tuple[str, str, int, date]:
    """
    'MO2407-C-4800' → (contract_month='2407', call_put='C', strike=4800, delivery_date)
    """
    parts = code.split('-')
    contract_month = parts[0][2:]        # '2407'
    call_put       = parts[1]            # 'C' or 'P'
    strike         = int(parts[2])       # 4800
    delivery       = get_delivery_date(contract_month)
    return contract_month, call_put, strike, delivery


def t_days_to_delivery(snap_date: date, delivery: date) -> int:
    """交易日数（周一到周五，不含交割日当天，不考虑中国节假日）。"""
    return max(0, int(np.busday_count(snap_date, delivery)))


def generate_snap_times(date_str: str) -> np.ndarray:
    """
    生成当日 [09:30:00, ..., 15:00:00] 每隔 SNAP_INTERVAL_SEC 秒的时间网格。
    返回 datetime64[ns] numpy 数组。
    """
    yr, mo, dy = int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
    start = pd.Timestamp(yr, mo, dy, 9, 30, 0)
    end   = pd.Timestamp(yr, mo, dy, 15, 0, 0)
    times = pd.date_range(start, end, freq=f'{SNAP_INTERVAL_SEC}s')
    return times.values.astype('datetime64[ns]')


# ══════════════════════════════════════════════════════════════
#  2. IndexMinuteBar 工具
# ══════════════════════════════════════════════════════════════

def load_index_bars() -> pd.DataFrame:
    """加载 IndexMinuteBar，构建 minute→close 查找字典。"""
    df = pd.read_parquet(INDEX_BAR_PATH, columns=['minute', 'close'])
    df['minute'] = pd.to_datetime(df['minute'])
    df['close']  = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close'])
    df['minute_floor'] = df['minute'].dt.floor('1min')
    return df.set_index('minute_floor')['close'].to_dict()


def get_index_close(index_lk: dict, snap_time: pd.Timestamp) -> Optional[float]:
    """取 floor(snap_time, '1min') 对应的指数收盘价。"""
    key = snap_time.floor('1min')
    return index_lk.get(key)


# ══════════════════════════════════════════════════════════════
#  3. Black-76 定价 & IV 反推（向量化 Newton-Raphson）
# ══════════════════════════════════════════════════════════════

def black76_price_vec(F: float, K: np.ndarray, T: float, r: float,
                      sigma: np.ndarray, cp: str) -> np.ndarray:
    """向量化 Black-76 定价。"""
    disc   = np.exp(-r * T)
    sqT    = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    if cp == 'C':
        return disc * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
    else:
        return disc * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1))


def _brentq_iv_scalar(price: float, F: float, K: float,
                       T: float, r: float, cp: str) -> float:
    """Brent 法求单一期权 IV（Black-76），失败返回 NaN。"""
    from scipy.optimize import brentq
    disc = np.exp(-r * T)
    sqT  = np.sqrt(T)
    if cp == 'C':
        intrinsic = max(0.0, disc * (F - K))
    else:
        intrinsic = max(0.0, disc * (K - F))
    if price <= intrinsic + 1e-4:
        return np.nan

    def obj(sigma):
        d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT
        if cp == 'C':
            return disc * (F * _norm_cdf(d1) - K * _norm_cdf(d2)) - price
        return disc * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1)) - price

    try:
        return float(brentq(obj, 0.001, 5.0, xtol=1e-6, maxiter=200))
    except Exception:
        return np.nan


def iv_newton_vec(prices: np.ndarray, F: float, K: np.ndarray,
                  T: float, r: float, cp: str,
                  brent_tol: float = 0.05) -> np.ndarray:
    """
    向量化 Newton-Raphson 反推 IV（Black-76），Brent 兜底。
    brent_tol: Newton 收敛后的价格误差容忍，超过则对该期权用 Brent 重算。
    """
    if T <= 1e-6 or F <= 0:
        return np.full(len(prices), np.nan)

    disc = np.exp(-r * T)
    sqT  = np.sqrt(T)

    # 内在价值检查
    if cp == 'C':
        intrinsic = np.maximum(0.0, disc * (F - K))
    else:
        intrinsic = np.maximum(0.0, disc * (K - F))
    valid = (prices > intrinsic + 1e-4) & np.isfinite(prices) & (prices > 0)

    # 初始猜测：Brenner-Subrahmanyam + 按 moneyness 调整
    kf_ratio = K / F
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = np.sqrt(2 * np.pi / T) * prices / (F * disc)
    # OTM 期权 BS 近似严重低估初始 sigma，改用较高起点
    safe_guess = np.where(
        (cp == 'C') & (kf_ratio > 1.03), np.maximum(bs, 0.30),   # OTM call
        np.where(
        (cp == 'P') & (kf_ratio < 0.97), np.maximum(bs, 0.30),   # OTM put
        bs
    ))
    sigma = np.where(valid & np.isfinite(safe_guess) & (safe_guess > 0.005) & (safe_guess < 4.9),
                     safe_guess, 0.30)
    sigma = np.clip(sigma, 0.005, 4.9)

    for _ in range(60):
        d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT
        phi_d1 = _norm_pdf(d1)

        if cp == 'C':
            px_model = disc * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
        else:
            px_model = disc * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1))

        vega = disc * F * sqT * phi_d1
        diff = px_model - prices
        dsig = np.where(vega > 1e-10, diff / vega, 0.0)

        converged = np.abs(dsig) < 1e-7
        if np.all(converged | ~valid):
            break
        sigma = np.clip(sigma - np.where(converged, 0.0, dsig), 0.001, 4.99)

    sigma = np.where(valid & (sigma > IV_MIN) & (sigma < IV_MAX), sigma, np.nan)

    # ── Brent 兜底：检查 Newton 收敛质量 ──────────────────
    # 对 Newton 结果的价格残差超过 brent_tol 的期权重新用 Brent 求解
    for i in range(len(prices)):
        if not valid[i]:
            continue
        s = sigma[i]
        if np.isnan(s):
            # Newton 未收敛，直接 Brent
            sigma[i] = _brentq_iv_scalar(prices[i], F, float(K[i]), T, r, cp)
        else:
            # 检查残差
            sqt = sqT
            d1i = (np.log(F / K[i]) + 0.5 * s ** 2 * T) / (s * sqt)
            d2i = d1i - s * sqt
            if cp == 'C':
                pxm = disc * (F * _norm_cdf(d1i) - K[i] * _norm_cdf(d2i))
            else:
                pxm = disc * (K[i] * _norm_cdf(-d2i) - F * _norm_cdf(-d1i))
            if abs(pxm - prices[i]) > brent_tol * max(prices[i], 0.1):
                sigma[i] = _brentq_iv_scalar(prices[i], F, float(K[i]), T, r, cp)

    return np.where((sigma > IV_MIN) & (sigma < IV_MAX), sigma, np.nan)


# ══════════════════════════════════════════════════════════════
#  4. Greeks（Black-76，向量化）
# ══════════════════════════════════════════════════════════════

def greeks_black76_vec(F: float, K: np.ndarray, T: float, r: float,
                       sigma: np.ndarray, cp: str) -> tuple:
    """
    返回 (delta, gamma, vega, theta_1d, vanna, volga) 各与 K/sigma 等长数组。
    sigma=NaN 的位置输出 NaN。
    """
    valid  = np.isfinite(sigma) & (sigma > 0) & np.isfinite(K) & (K > 0)
    disc   = np.exp(-r * T)
    sqT    = np.sqrt(T)

    sigma_s = np.where(valid, sigma, 1.0)   # 避免除零
    K_s     = np.where(valid, K,     F)

    d1 = (np.log(F / K_s) + 0.5 * sigma_s ** 2 * T) / (sigma_s * sqT)
    d2 = d1 - sigma_s * sqT
    phi_d1 = _norm_pdf(d1)

    if cp == 'C':
        delta = disc * _norm_cdf(d1)
    else:
        delta = -disc * _norm_cdf(-d1)

    gamma   = disc * phi_d1 / (F * sigma_s * sqT)
    vega    = disc * F * sqT * phi_d1 / 100.0          # per 1% vol

    if cp == 'C':
        theta_1d = (
            -(disc * F * sigma_s * phi_d1) / (2 * sqT)
            - r * disc * F * _norm_cdf(d1)
            + r * disc * K_s * _norm_cdf(d2)
        ) / 365
    else:
        theta_1d = (
            -(disc * F * sigma_s * phi_d1) / (2 * sqT)
            + r * disc * F * _norm_cdf(-d1)
            - r * disc * K_s * _norm_cdf(-d2)
        ) / 365

    vanna  = -disc * phi_d1 * d2 / sigma_s
    volga  =  disc * F * sqT * phi_d1 * d1 * d2 / sigma_s

    nan_mask = ~valid
    for arr in [delta, gamma, vega, theta_1d, vanna, volga]:
        arr[nan_mask] = np.nan

    return delta, gamma, vega, theta_1d, vanna, volga


# ══════════════════════════════════════════════════════════════
#  5. Put-Call Parity → 隐含远期价格 F
# ══════════════════════════════════════════════════════════════

def compute_forward(c_mids: np.ndarray, p_mids: np.ndarray,
                    strikes: np.ndarray, T: float, r: float) -> Optional[float]:
    """
    Put-call parity: C - P = (F - K) × exp(-r×T) → F = K + (C-P)×exp(r×T)
    至少需要 MIN_F_STRIKES 个有效行权价（C 和 P 均有正报价）。
    """
    valid = (c_mids > 0) & (p_mids > 0) & np.isfinite(c_mids) & np.isfinite(p_mids)
    if valid.sum() < MIN_F_STRIKES:
        return None
    disc_inv = np.exp(r * T)
    F_list   = strikes[valid] + (c_mids[valid] - p_mids[valid]) * disc_inv
    # 过滤离群值（±3σ）
    if len(F_list) >= 5:
        med, std = np.median(F_list), F_list.std()
        F_list   = F_list[np.abs(F_list - med) < 3 * std + 1e-3]
    return float(np.median(F_list)) if len(F_list) >= 1 else None


# ══════════════════════════════════════════════════════════════
#  6. SSVI 联合拟合（幂律参数化，与 s6.0 一致）
#  w(k,T) = θ/2 × (1 + ρφk + √[(φk+ρ)²+(1-ρ²)])，φ = η/θ^γ
# ══════════════════════════════════════════════════════════════

def _ssvi_w(k: np.ndarray, theta: float,
            rho: float, eta: float, gamma: float) -> np.ndarray:
    phi = eta / (theta ** gamma)
    return (theta / 2.0) * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + (1.0 - rho ** 2))
    )


def fit_ssvi_joint(k0: np.ndarray, iv0: np.ndarray, T0: float,
                   k1: np.ndarray, iv1: np.ndarray, T1: float,
                   theta0: float, theta1: float,
                   warm_start: Optional[list] = None) -> Optional[dict]:
    """
    联合拟合两个到期日的 SSVI，共享 (ρ, η, γ)，θ 由 ATM IV 固定。
    k = log(K/F)，w = iv² × T（总方差空间）。
    warm_start: [rho, eta, gamma]，上一快照的解（加速收敛）。
    """
    if len(k0) < SSVI_MIN_STRIKES or len(k1) < SSVI_MIN_STRIKES:
        return None
    w0 = iv0 ** 2 * T0
    w1 = iv1 ** 2 * T1
    if np.any(w0 <= 0) or np.any(w1 <= 0):
        return None
    if theta0 <= 0 or theta1 <= 0:
        return None

    def loss(p):
        rho, eta, gamma = p
        if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5.0 and 1e-4 < gamma <= 1.0):
            return 1e10
        try:
            w0h = _ssvi_w(k0, theta0, rho, eta, gamma)
            w1h = _ssvi_w(k1, theta1, rho, eta, gamma)
        except Exception:
            return 1e10
        if np.any(w0h <= 0) or np.any(w1h <= 0):
            return 1e10
        return float(np.sum((w0h - w0) ** 2) + np.sum((w1h - w1) ** 2))

    # CSI300 index options typically have strong negative skew → bias starting points toward rho<0
    starts = [[-0.5, 0.5, 0.4], [-0.7, 0.4, 0.5], [0.0, 0.5, 0.4], [-0.3, 0.6, 0.3]]
    if warm_start is not None:
        starts = [warm_start] + starts[:3]

    best, best_loss = None, np.inf
    for x0 in starts:
        try:
            res = minimize(loss, x0, method='Nelder-Mead',
                           options={'maxiter': 500, 'xatol': 1e-6, 'fatol': 1e-9})
            if res.fun < best_loss:
                best_loss = res.fun
                best      = res.x
        except Exception:
            continue

    if best is None:
        return None
    rho, eta, gamma = best
    if not (-0.999 < rho < 0.999 and 1e-4 < eta < 5.0 and 1e-4 < gamma <= 1.0):
        return None

    # 计算 RMSE（IV 空间）
    w0h    = _ssvi_w(k0, theta0, rho, eta, gamma)
    w1h    = _ssvi_w(k1, theta1, rho, eta, gamma)
    iv0h   = np.sqrt(np.maximum(w0h / T0, 0))
    iv1h   = np.sqrt(np.maximum(w1h / T1, 0))
    rmse   = float(np.sqrt(np.mean(np.concatenate([(iv0h - iv0) ** 2,
                                                    (iv1h - iv1) ** 2]))))
    return {
        'rho': float(rho), 'eta': float(eta), 'gamma': float(gamma),
        'rmse_iv': rmse,
        'theta0': theta0, 'theta1': theta1,
        'n0': len(k0), 'n1': len(k1),
    }


# ══════════════════════════════════════════════════════════════
#  7. 单日处理
# ══════════════════════════════════════════════════════════════

def _parse_date_str(fname: str) -> str:
    """从 'MOSnapshot_2024.07.03.parquet' 提取 '20240703'。"""
    m = re.search(r'MOSnapshot_(\d{4})\.(\d{2})\.(\d{2})\.parquet', fname)
    if m:
        return m.group(1) + m.group(2) + m.group(3)
    m2 = re.search(r'MOSnapshot_(\d{8})\.parquet', fname)
    if m2:
        return m2.group(1)
    raise ValueError(f'Cannot parse date from {fname}')


def process_one_day(snap_file: str, index_lk: dict,
                    output_snap_dir: Path, output_surf_dir: Path) -> dict:
    """
    处理单日数据，输出 option_snapshots 和 surface_params 两个 parquet 文件。
    返回当日统计字典（供汇总报告使用）。
    """
    date_str  = _parse_date_str(Path(snap_file).name)
    snap_date = date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))

    # ── 1. 加载 tick 数据 ──────────────────────────────
    raw = pd.read_parquet(snap_file)
    raw['bid']  = pd.to_numeric(raw['bidPrice1'],   errors='coerce').fillna(0.0)
    raw['ask']  = pd.to_numeric(raw['offerPrice1'], errors='coerce').fillna(0.0)
    raw['origTime'] = pd.to_datetime(raw['origTime'])

    # ── 2. 解析合约信息 ─────────────────────────────────
    all_codes = sorted(raw['securityCode'].unique())
    contract_meta: dict[str, dict] = {}
    for code in all_codes:
        cm, cp, K, deliv = parse_security_code(code)
        contract_meta[code] = {
            'contract_month': cm, 'call_put': cp,
            'strike_price': K,  'delivery_date': deliv,
        }

    # exp_slot 排序：delivery_date 升序，最近=1
    delivery_dates = sorted({v['delivery_date'] for v in contract_meta.values()})
    deliv_to_slot  = {d: i + 1 for i, d in enumerate(delivery_dates)}
    for code in all_codes:
        contract_meta[code]['exp_slot'] = deliv_to_slot[contract_meta[code]['delivery_date']]

    # ── 3. 生成时间网格 ──────────────────────────────────
    snap_times    = generate_snap_times(date_str)
    snap_times_ns = snap_times.astype(np.int64)
    n_snaps       = len(snap_times)
    n_contracts   = len(all_codes)

    # ── 4. 向量化 searchsorted：每个合约 × 所有快照时刻 ─
    bid_mat    = np.full((n_snaps, n_contracts), np.nan)
    ask_mat    = np.full((n_snaps, n_contracts), np.nan)
    bvol_mat   = np.zeros((n_snaps, n_contracts))
    avol_mat   = np.zeros((n_snaps, n_contracts))
    age_mat    = np.full((n_snaps, n_contracts), np.inf)

    raw_sorted = raw.sort_values(['securityCode', 'origTime'])
    for j, code in enumerate(all_codes):
        grp  = raw_sorted[raw_sorted['securityCode'] == code]
        tns  = grp['origTime'].values.astype(np.int64)
        bids = grp['bid'].values.astype(np.float64)
        asks = grp['ask'].values.astype(np.float64)
        bvols = grp['bidVolume1'].values.astype(np.float64)
        avols = grp['offerVolume1'].values.astype(np.float64)

        idx   = np.searchsorted(tns, snap_times_ns, side='right') - 1
        where = np.where(idx >= 0)[0]
        if len(where) == 0:
            continue
        vidx  = idx[where]
        bid_mat[where, j]  = bids[vidx]
        ask_mat[where, j]  = asks[vidx]
        bvol_mat[where, j] = bvols[vidx]
        avol_mat[where, j] = avols[vidx]
        age_mat[where, j]  = (snap_times_ns[where] - tns[vidx]) / 1e9

    mid_mat = (bid_mat + ask_mat) / 2.0

    # ── 5. 按快照时刻构建期权链，计算 F / IV / Greeks ──
    out_rows   = []
    surf_rows  = []
    ssvi_warm  = {}  # exp_slot → [rho, eta, gamma]（SSVI 暖启动）

    # 预计算每个快照的 index_close
    snap_ts_pd = [pd.Timestamp(int(t)) for t in snap_times]

    for si in range(n_snaps):
        t_pd = snap_ts_pd[si]

        index_close = get_index_close(index_lk, t_pd)
        if index_close is None or index_close <= 0:
            continue

        stale_mask = age_mat[si, :] > MAX_QUOTE_AGE_SEC

        # ── 5a: 按 exp_slot 计算 F ──────────────────
        F_by_slot: dict[int, Optional[float]] = {}
        T_by_slot: dict[int, float] = {}

        for slot in range(1, len(delivery_dates) + 1):
            deliv = delivery_dates[slot - 1]
            T_d   = t_days_to_delivery(snap_date, deliv)
            T_y   = T_d / 252.0
            T_by_slot[slot] = T_y
            if T_y <= 0:
                F_by_slot[slot] = None
                continue

            # 收集该 slot 下所有行权价的 C/P mid
            strike_c_mid: dict[int, float] = {}
            strike_p_mid: dict[int, float] = {}
            for j, code in enumerate(all_codes):
                m  = contract_meta[code]
                if m['exp_slot'] != slot:
                    continue
                if stale_mask[j]:
                    continue
                b, a = bid_mat[si, j], ask_mat[si, j]
                if not (np.isfinite(b) and np.isfinite(a) and b > 0 and a > 0 and a >= b):
                    continue
                mid_v = mid_mat[si, j]
                K     = m['strike_price']
                if m['call_put'] == 'C':
                    strike_c_mid[K] = mid_v
                else:
                    strike_p_mid[K] = mid_v

            common_K = sorted(set(strike_c_mid) & set(strike_p_mid))
            if len(common_K) < MIN_F_STRIKES:
                F_by_slot[slot] = None
                continue

            K_arr  = np.array(common_K, dtype=float)
            c_mids = np.array([strike_c_mid[K] for K in common_K])
            p_mids = np.array([strike_p_mid[K] for K in common_K])
            F_by_slot[slot] = compute_forward(c_mids, p_mids, K_arr, T_y, R)

        # ── 5b: 逐合约计算 IV / Greeks ───────────────
        # 按 (exp_slot, call_put) 批量计算 IV（向量化 Newton-Raphson）
        iv_arr  = np.full(n_contracts, np.nan)
        dlt_arr = np.full(n_contracts, np.nan)
        gam_arr = np.full(n_contracts, np.nan)
        veg_arr = np.full(n_contracts, np.nan)
        tht_arr = np.full(n_contracts, np.nan)
        van_arr = np.full(n_contracts, np.nan)
        vlg_arr = np.full(n_contracts, np.nan)
        qual    = np.full(n_contracts, 'fit_fail', dtype=object)

        for slot in range(1, len(delivery_dates) + 1):
            F     = F_by_slot.get(slot)
            T_y   = T_by_slot.get(slot, 0.0)
            if T_y <= 0:
                continue

            for cp in ['C', 'P']:
                # 找该 slot+cp 的所有合约下标
                indices = [j for j, code in enumerate(all_codes)
                           if contract_meta[code]['exp_slot'] == slot
                           and contract_meta[code]['call_put'] == cp]
                if not indices:
                    continue

                js  = np.array(indices)
                K_a = np.array([contract_meta[all_codes[j]]['strike_price']
                                 for j in js], dtype=float)
                b_a = bid_mat[si, js]
                a_a = ask_mat[si, js]
                m_a = mid_mat[si, js]
                age_a = age_mat[si, js]
                mon_a = K_a / index_close

                # 标记各条件
                stale  = age_a > MAX_QUOTE_AGE_SEC
                no_F   = F is None
                in_mon = (mon_a >= IV_MONEYNESS_LO) & (mon_a <= IV_MONEYNESS_HI)
                valid_q = (b_a > 0) & (a_a > 0) & np.isfinite(b_a) & np.isfinite(a_a)
                spread_ok = np.where(m_a > 0,
                                     (a_a - b_a) / m_a < IV_SPREAD_MAX,
                                     False)

                qual[js] = np.where(stale, 'stale',
                            np.where(no_F, 'no_F',
                            np.where(~(valid_q & in_mon & spread_ok), 'fit_fail', 'ok')))

                if no_F or F <= 0:
                    continue

                # 只对通过过滤的合约计算 IV
                iv_mask = valid_q & in_mon & spread_ok & ~stale
                if not iv_mask.any():
                    continue

                prices_v = m_a[iv_mask]
                K_v      = K_a[iv_mask]
                iv_v     = iv_newton_vec(prices_v, F, K_v, T_y, R, cp)

                sigma_full     = np.full(len(js), np.nan)
                sigma_full[iv_mask] = iv_v

                # IV 范围过滤
                valid_iv = np.isfinite(sigma_full) & (sigma_full >= IV_MIN) & (sigma_full <= IV_MAX)
                sigma_full[~valid_iv] = np.nan

                # qual 更新：iv NaN 的标注 fit_fail
                for jj, jidx in enumerate(js):
                    if qual[jidx] == 'ok' and np.isnan(sigma_full[jj]):
                        qual[jidx] = 'fit_fail'

                iv_arr[js] = sigma_full

                # Greeks（只对有效 IV 的合约）
                valid_g = np.isfinite(sigma_full)
                if valid_g.any():
                    (dlt_arr[js[valid_g]],
                     gam_arr[js[valid_g]],
                     veg_arr[js[valid_g]],
                     tht_arr[js[valid_g]],
                     van_arr[js[valid_g]],
                     vlg_arr[js[valid_g]]) = greeks_black76_vec(
                        F, K_v[valid_g[iv_mask]], T_y, R, sigma_full[valid_g], cp
                    )

        # ── 5c: 汇总当前快照的所有合约行 ──────────────
        for j, code in enumerate(all_codes):
            m     = contract_meta[code]
            slot  = m['exp_slot']
            T_y   = T_by_slot.get(slot, 0.0)
            F_val = F_by_slot.get(slot)
            K     = m['strike_price']

            out_rows.append({
                'snap_time':      t_pd,
                'securityCode':   code,
                'trade_date':     date_str[:4] + '-' + date_str[4:6] + '-' + date_str[6:8],
                'delivery_date':  pd.Timestamp(m['delivery_date']),
                'contract_month': m['contract_month'],
                'call_put':       m['call_put'],
                'strike_price':   K,
                'bid1':           bid_mat[si, j] if np.isfinite(bid_mat[si, j]) else np.nan,
                'ask1':           ask_mat[si, j] if np.isfinite(ask_mat[si, j]) else np.nan,
                'mid_price':      mid_mat[si, j] if np.isfinite(mid_mat[si, j]) else np.nan,
                'bid1_volume':    bvol_mat[si, j],
                'ask1_volume':    avol_mat[si, j],
                'index_close':    index_close,
                'F':              F_val if F_val is not None else np.nan,
                'moneyness':      K / index_close,
                'T_days':         t_days_to_delivery(snap_date, m['delivery_date']),
                'T_year':         T_y,
                'exp_slot':       slot,
                'r':              R,
                'iv':             iv_arr[j],
                'delta':          dlt_arr[j],
                'gamma':          gam_arr[j],
                'vega':           veg_arr[j],
                'theta_1d':       tht_arr[j],
                'vanna':          van_arr[j],
                'volga':          vlg_arr[j],
                'quote_age_sec':  age_mat[si, j] if np.isfinite(age_mat[si, j]) else np.nan,
                'snap_quality':   qual[j],
            })

        # ── 5d: SSVI 联合拟合（M0=slot1 和 M1=slot2）──
        if len(delivery_dates) >= 2:
            def _get_snap_data(slot: int):
                """收集 slot 的有效行权价数据（k, iv）用于 SSVI。"""
                F = F_by_slot.get(slot)
                T = T_by_slot.get(slot, 0.0)
                if F is None or T <= 0 or F <= 0:
                    return None, None, None, None, None
                k_list, iv_list = [], []
                for j, code in enumerate(all_codes):
                    m = contract_meta[code]
                    if m['exp_slot'] != slot:
                        continue
                    iv_v = iv_arr[j]
                    if not np.isfinite(iv_v):
                        continue
                    kf = m['strike_price'] / F
                    if not (SSVI_KF_LO <= kf <= SSVI_KF_HI):
                        continue
                    k_list.append(np.log(kf))
                    iv_list.append(iv_v)
                if len(k_list) < SSVI_MIN_STRIKES:
                    return None, None, None, None, None
                k_arr  = np.array(k_list)
                iv_a   = np.array(iv_list)
                # ATM IV → θ(T)
                atm_mask = np.abs(k_arr) < 0.03
                atm_iv   = float(iv_a[atm_mask].mean()) if atm_mask.any() else float(iv_a[np.abs(k_arr).argmin()])
                theta    = atm_iv ** 2 * T
                return k_arr, iv_a, T, theta, atm_iv

            k0, iv0, T0, theta0, atm0 = _get_snap_data(1)
            k1, iv1, T1, theta1, atm1 = _get_snap_data(2)

            fit = None
            if k0 is not None and k1 is not None:
                fit = fit_ssvi_joint(k0, iv0, T0, k1, iv1, T1, theta0, theta1,
                                     warm_start=ssvi_warm.get(1))
                if fit is not None:
                    ssvi_warm[1] = [fit['rho'], fit['eta'], fit['gamma']]

            for slot, k_s, iv_s, T_s, theta_s, atm_s in [
                (1, k0, iv0, T0, theta0, atm0),
                (2, k1, iv1, T1, theta1, atm1),
            ]:
                if k_s is None:
                    surf_rows.append({
                        'snap_time': t_pd, 'exp_slot': slot,
                        'n_strikes': 0, 'rmse_iv': np.nan,
                        'theta': np.nan, 'rho': np.nan, 'eta': np.nan, 'gamma': np.nan,
                        'atm_iv': np.nan, 'fit_ok': False,
                    })
                    continue
                surf_rows.append({
                    'snap_time': t_pd,
                    'exp_slot':  slot,
                    'n_strikes': len(k_s),
                    'rmse_iv':   fit['rmse_iv'] if fit else np.nan,
                    'theta':     theta_s,
                    'rho':       fit['rho']   if fit else np.nan,
                    'eta':       fit['eta']   if fit else np.nan,
                    'gamma':     fit['gamma'] if fit else np.nan,
                    'atm_iv':    atm_s,
                    'fit_ok':    fit is not None,
                })

    # ── 6. 构建 DataFrame & 输出 ────────────────────────
    df_out = pd.DataFrame(out_rows)
    if not df_out.empty:
        df_out = df_out.sort_values(['snap_time', 'exp_slot', 'call_put', 'strike_price'])
        for col in ['snap_time', 'delivery_date']:
            df_out[col] = pd.to_datetime(df_out[col])
        df_out.to_parquet(output_snap_dir / f'{date_str}.parquet', index=False)

    df_surf = pd.DataFrame(surf_rows)
    if not df_surf.empty:
        df_surf['snap_time'] = pd.to_datetime(df_surf['snap_time'])
        df_surf.to_parquet(output_surf_dir / f'{date_str}.parquet', index=False)

    # ── 7. 当日统计 ─────────────────────────────────────
    stats = {'date': date_str, 'n_snaps': n_snaps, 'n_contracts': n_contracts}
    if not df_out.empty:
        ok     = df_out['snap_quality'] == 'ok'
        iv_ok  = df_out['iv'].notna()
        stats.update({
            'snap_rows':       len(df_out),
            'iv_coverage':     round(iv_ok.mean(), 4),
            'ok_rate':         round(ok.mean(), 4),
            'stale_pct':       round((df_out['snap_quality'] == 'stale').mean(), 4),
            'no_F_pct':        round((df_out['snap_quality'] == 'no_F').mean(), 4),
            'mean_iv':         round(df_out.loc[iv_ok, 'iv'].mean(), 4),
            'mean_age_sec':    round(df_out['quote_age_sec'].median(), 1),
        })
    if not df_surf.empty:
        fit_ok = df_surf['fit_ok']
        stats.update({
            'ssvi_fit_rate': round(fit_ok.mean(), 4),
            'ssvi_rmse_mean': round(df_surf.loc[fit_ok, 'rmse_iv'].mean(), 5)
                              if fit_ok.any() else np.nan,
        })
    return stats


# ══════════════════════════════════════════════════════════════
#  8. 验证报告（与 mo_greeks_minute 对比）
# ══════════════════════════════════════════════════════════════

def validate_output(date_str: str, index_lk: dict) -> dict:
    """
    对比本脚本输出与 mo_greeks_minute 参考数据在 09:30 时刻的 IV 和 F。
    两者差异来源：① 报价时效（tick vs 分钟 bar）② F 估计方法。
    """
    out_file = OUTPUT_SNAP_DIR / f'{date_str}.parquet'
    if not out_file.exists():
        return {'status': 'output_missing'}

    snap_df = pd.read_parquet(out_file)
    snap_0930 = snap_df[snap_df['snap_time'].dt.time == dtime(9, 30, 0)].copy()
    if snap_0930.empty:
        return {'status': 'no_0930_snap'}

    # 尝试加载参考数据
    ref_dir  = BASE_DIR / 'mo_greeks_minute'
    ref_date = date_str[:4] + '-' + date_str[4:6] + '-' + date_str[6:8]
    ref_files = glob.glob(str(ref_dir / '**/*.parquet'), recursive=True)
    if not ref_files:
        return {'status': 'no_ref_data'}

    ref_all = pd.concat([pd.read_parquet(f, columns=['minute', 'delivery_date',
                          'call_put', 'strike_price', 'iv', 'F', 'exp_slot'])
                          for f in ref_files[:4]], ignore_index=True)
    ref_all['minute']       = pd.to_datetime(ref_all['minute'])
    ref_all['delivery_date'] = pd.to_datetime(ref_all['delivery_date'])
    ref_all['iv'] = pd.to_numeric(ref_all['iv'], errors='coerce')
    ref_all['F']  = pd.to_numeric(ref_all['F'],  errors='coerce')

    ref_0930 = ref_all[
        (ref_all['minute'].dt.date == pd.Timestamp(ref_date).date())
        & (ref_all['minute'].dt.time == dtime(9, 30, 0))
    ].copy()
    if ref_0930.empty:
        return {'status': 'no_ref_0930'}

    merged = snap_0930.merge(
        ref_0930[['delivery_date', 'call_put', 'strike_price', 'iv', 'F']].rename(
            columns={'iv': 'iv_ref', 'F': 'F_ref'}),
        on=['delivery_date', 'call_put', 'strike_price'], how='inner'
    )
    if merged.empty:
        return {'status': 'merge_empty'}

    ok = merged['iv'].notna() & merged['iv_ref'].notna()
    iv_diff = (merged.loc[ok, 'iv'] - merged.loc[ok, 'iv_ref']).abs()
    F_diff  = (merged['F'] - merged['F_ref']).abs().dropna()

    return {
        'status':       'ok',
        'n_merged':     len(merged),
        'iv_n':         ok.sum(),
        'iv_mae':       round(float(iv_diff.mean()), 5) if len(iv_diff) > 0 else np.nan,
        'iv_max_diff':  round(float(iv_diff.max()),  5) if len(iv_diff) > 0 else np.nan,
        'iv_pass':      bool(iv_diff.mean() < 0.005) if len(iv_diff) > 0 else False,
        'F_mae':        round(float(F_diff.mean()), 3) if len(F_diff) > 0 else np.nan,
        'F_pass':       bool(F_diff.mean() < 5.0)    if len(F_diff) > 0 else False,
    }


# ══════════════════════════════════════════════════════════════
#  9. 主入口
# ══════════════════════════════════════════════════════════════

def _worker(args):
    snap_file, index_lk, out_snap, out_surf = args
    try:
        return process_one_day(snap_file, index_lk, out_snap, out_surf)
    except Exception as e:
        date_str = _parse_date_str(Path(snap_file).name)
        return {'date': date_str, 'error': str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start',    default=None,
                        help='开始日期 YYYYMMDD（默认：最早）')
    parser.add_argument('--end',      default=None,
                        help='结束日期 YYYYMMDD（默认：最晚）')
    parser.add_argument('--workers',  type=int, default=1,
                        help='并行进程数（默认 1，建议不超过 CPU 核心数）')
    parser.add_argument('--validate', action='store_true',
                        help='处理完成后验证第一天的输出与 mo_greeks_minute 的差异')
    args = parser.parse_args()

    OUTPUT_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_SURF_DIR.mkdir(parents=True, exist_ok=True)

    # 找所有 snapshot 文件
    snap_files = sorted(glob.glob(str(SNAP_DIR / 'MOSnapshot_*.parquet')))
    if not snap_files:
        raise FileNotFoundError(f'No snapshot files found in {SNAP_DIR}')

    # 按日期过滤
    def _date_of(f):
        return _parse_date_str(Path(f).name)

    if args.start:
        snap_files = [f for f in snap_files if _date_of(f) >= args.start]
    if args.end:
        snap_files = [f for f in snap_files if _date_of(f) <= args.end]

    print(f'[build_snapshot_dataset] 处理 {len(snap_files)} 个交易日')
    print(f'  快照间隔：{SNAP_INTERVAL_SEC}s  报价时效：{MAX_QUOTE_AGE_SEC}s  并行数：{args.workers}')
    print(f'  输出目录：{OUTPUT_SNAP_DIR}')

    # 加载 IndexMinuteBar（一次性，所有日期共享）
    print('  加载 IndexMinuteBar...')
    index_lk = load_index_bars()
    print(f'  IndexMinuteBar：{len(index_lk):,} 分钟记录')

    all_stats = []

    if args.workers <= 1:
        for snap_file in snap_files:
            ds = _parse_date_str(Path(snap_file).name)
            print(f'  处理 {ds}...', end='', flush=True)
            stats = _worker((snap_file, index_lk, OUTPUT_SNAP_DIR, OUTPUT_SURF_DIR))
            all_stats.append(stats)
            if 'error' in stats:
                print(f' ✗ {stats["error"]}')
            else:
                iv_cov  = stats.get('iv_coverage', 0)
                fit_r   = stats.get('ssvi_fit_rate', 0)
                print(f' ✓  IV覆盖={iv_cov:.1%}  SSVI拟合={fit_r:.1%}')
    else:
        task_args = [(f, index_lk, OUTPUT_SNAP_DIR, OUTPUT_SURF_DIR) for f in snap_files]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_worker, a): a[0] for a in task_args}
            for fut in as_completed(futs):
                stats = fut.result()
                all_stats.append(stats)
                ds = stats.get('date', '?')
                if 'error' in stats:
                    print(f'  {ds} ✗ {stats["error"]}')
                else:
                    iv_cov = stats.get('iv_coverage', 0)
                    print(f'  {ds} ✓  IV覆盖={iv_cov:.1%}')

    # ── 汇总统计 ──────────────────────────────────────
    ok_stats = [s for s in all_stats if 'error' not in s and 'snap_rows' in s]
    print(f'\n{"=" * 65}')
    print(f' 构建完成  |  成功={len(ok_stats)}/{len(all_stats)} 天')
    print(f'{"=" * 65}')
    if ok_stats:
        import statistics
        iv_covs    = [s['iv_coverage']    for s in ok_stats if 'iv_coverage' in s]
        ssvi_rates = [s['ssvi_fit_rate']  for s in ok_stats if 'ssvi_fit_rate' in s]
        ssvi_rmses = [s['ssvi_rmse_mean'] for s in ok_stats
                      if 'ssvi_rmse_mean' in s and np.isfinite(s['ssvi_rmse_mean'])]
        print(f'  IV 覆盖率（均值）：{statistics.mean(iv_covs):.2%}'
              f'  中位：{statistics.median(iv_covs):.2%}')
        if ssvi_rates:
            print(f'  SSVI 拟合率（均值）：{statistics.mean(ssvi_rates):.2%}')
        if ssvi_rmses:
            print(f'  SSVI RMSE（均值）：{statistics.mean(ssvi_rmses):.5f}')

    # ── 验证 ──────────────────────────────────────────
    if args.validate and ok_stats:
        first_date = sorted(s['date'] for s in ok_stats)[0]
        print(f'\n  验证 {first_date} 与 mo_greeks_minute 09:30 对比...')
        vr = validate_output(first_date, index_lk)
        print(f'  状态：{vr.get("status")}')
        if vr.get('status') == 'ok':
            iv_pass = '✓' if vr.get('iv_pass') else '✗'
            F_pass  = '✓' if vr.get('F_pass')  else '✗'
            print(f'  IV MAE={vr.get("iv_mae"):.5f}  max={vr.get("iv_max_diff"):.5f}  {iv_pass} (<0.005)')
            print(f'  F  MAE={vr.get("F_mae"):.3f}                         {F_pass} (<5元)')
            print(f'  对比行数={vr.get("n_merged")}  有效IV对={vr.get("iv_n")}')

    # ── 保存统计日志 ─────────────────────────────────
    stats_df = pd.DataFrame(all_stats).sort_values('date')
    stats_df.to_csv(BASE_DIR / 'output' / 'build_stats.csv', index=False)
    print(f'\n  统计日志已保存：output/build_stats.csv')


if __name__ == '__main__':
    main()
