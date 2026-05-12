"""
build_minute_greeks.py
======================
将 MOMinuteBar.parquet 与 IndexMinuteBar.parquet 整合，
按照 compute_greeks_b76.py 的逻辑计算分钟级 IV 和 Greeks，
输出按日期分区的 Parquet 数据库。

设计亮点：
  - 隐含远期：C-P 平价，每 (minute, delivery_date) 取各执行价中位数
  - IV 求解：向量化 Newton-Raphson（25M 行可在几分钟内完成，替代逐行 Brent）
  - Greeks：与 compute_greeks_b76.py 完全一致的向量化公式
  - 价格：mid_price = (bid1+ask1)/2（比 close 更准确）
  - 输出：mo_greeks_minute/ 按 trade_date 分区，支持 pandas/pyarrow 按日查询

运行：
  python build_minute_greeks.py

调用示例：
  import pyarrow.parquet as pq, pandas as pd
  ds = pq.ParquetDataset('mo_greeks_minute', filters=[('trade_date','=','2025-01-02')])
  df = ds.read().to_pandas()
"""

import os, warnings
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════
#  路径配置
# ══════════════════════════════════════════════════════
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MO_FILE      = os.path.join(BASE_DIR, 'MOMinuteBar.parquet')
IDX_FILE     = os.path.join(BASE_DIR, 'IndexMinuteBar.parquet')
OUT_DIR      = os.path.join(BASE_DIR, 'mo_greeks_minute')

DEFAULT_R    = 0.025   # 年化无风险利率（Shibor 替代）
MIN_MONO     = 0.80    # 过滤深度虚值（moneyness 下限）
MAX_MONO     = 1.20    # 过滤深度虚值（moneyness 上限）
IV_MAX_ITER  = 50      # Newton-Raphson 最大迭代次数
IV_TOL       = 1e-7    # Newton-Raphson 收敛容差

# ══════════════════════════════════════════════════════
#  合约月 → 交割日（从 option_data.csv 提取的完整映射）
# ══════════════════════════════════════════════════════
DELIVERY_MAP = {
    '2208': '2022-08-19', '2209': '2022-09-16', '2210': '2022-10-21',
    '2211': '2022-11-18', '2212': '2022-12-16',
    '2301': '2023-01-20', '2302': '2023-02-17', '2303': '2023-03-17',
    '2304': '2023-04-21', '2305': '2023-05-19', '2306': '2023-06-16',
    '2307': '2023-07-21', '2308': '2023-08-18', '2309': '2023-09-15',
    '2310': '2023-10-20', '2311': '2023-11-17', '2312': '2023-12-15',
    '2401': '2024-01-19', '2402': '2024-02-19', '2403': '2024-03-15',
    '2404': '2024-04-19', '2405': '2024-05-17', '2406': '2024-06-21',
    '2407': '2024-07-19', '2408': '2024-08-16', '2409': '2024-09-20',
    '2410': '2024-10-18', '2411': '2024-11-15', '2412': '2024-12-20',
    '2501': '2025-01-17', '2502': '2025-02-21', '2503': '2025-03-21',
    '2504': '2025-04-18', '2505': '2025-05-16', '2506': '2025-06-20',
    '2507': '2025-07-18', '2508': '2025-08-15', '2509': '2025-09-19',
    '2510': '2025-10-17', '2511': '2025-11-21', '2512': '2025-12-19',
    '2601': '2026-01-16', '2602': '2026-02-24', '2603': '2026-03-20',
    '2606': '2026-06-22', '2609': '2026-09-18', '2612': '2026-12-18',
}
DELIVERY_DATES = {k: pd.Timestamp(v) for k, v in DELIVERY_MAP.items()}

# ══════════════════════════════════════════════════════
#  向量化 Newton-Raphson IV 求解（Black-76）
# ══════════════════════════════════════════════════════

def _b76_price_vec(F, K, T, r, sigma, is_call):
    """Black-76 理论价格，向量化"""
    D   = np.exp(-r * T)
    sq  = np.sqrt(np.maximum(T, 1e-12))
    d1  = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sq)
    d2  = d1 - sigma * sq
    Nd1 = norm.cdf(d1)
    Nd2 = norm.cdf(d2)
    c   = D * (F * Nd1 - K * Nd2)
    p   = D * (K * (1 - Nd2) - F * (1 - Nd1))
    return np.where(is_call, c, p), D, d1, d2


def solve_iv_newton(price, F, K, T, r, is_call,
                    max_iter=IV_MAX_ITER, tol=IV_TOL):
    """
    向量化 Newton-Raphson 隐含波动率求解（Black-76）。
    price, F, K, T, r, is_call : 等长 ndarray
    返回 iv : ndarray（无解处为 NaN）
    """
    n    = len(price)
    iv   = np.full(n, np.nan, dtype=np.float64)

    # 有效区域过滤
    D_pre      = np.exp(-r * T)
    intrinsic  = D_pre * np.where(is_call, np.maximum(F - K, 0.0),
                                           np.maximum(K - F, 0.0))
    valid = (
        (price > intrinsic + 1e-6)
        & (T > 1e-6) & (F > 0) & (K > 0) & (price > 0)
    )
    if not valid.any():
        return iv

    Fv = F[valid].astype(np.float64)
    Kv = K[valid].astype(np.float64)
    Tv = T[valid].astype(np.float64)
    rv = r[valid].astype(np.float64) if hasattr(r, '__len__') else np.full(valid.sum(), float(r))
    Pv = price[valid].astype(np.float64)
    cv = is_call[valid]

    # Brenner-Subrahmanyam 初始猜测
    Dv   = np.exp(-rv * Tv)
    sqv  = np.sqrt(Tv)
    atm  = Pv / (Dv * Fv)
    sv   = np.sqrt(2.0 * np.pi / Tv) * atm
    sv   = np.clip(sv, 0.01, 5.0)

    active = np.ones(len(Fv), dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        Fa, Ka, Ta, ra, Pa, ca, sa = (
            Fv[active], Kv[active], Tv[active],
            rv[active], Pv[active], cv[active], sv[active]
        )
        price_est, Da, d1a, _ = _b76_price_vec(Fa, Ka, Ta, ra, sa, ca)
        # vega = D*F*phi(d1)*sqrt(T)
        nd1a  = norm.pdf(d1a)
        vega  = Da * Fa * nd1a * np.sqrt(Ta)
        vega  = np.maximum(vega, 1e-10)   # 防止除零
        step  = (price_est - Pa) / vega
        sv[active] -= step
        sv          = np.clip(sv, 0.001, 10.0)
        # 收敛判断
        converged      = np.abs(step) < tol
        active[active] = ~converged

    # 剔除无效结果
    bad = (sv < 0.005) | (sv > 5.0)
    sv[bad] = np.nan
    iv[valid] = sv
    return iv


# ══════════════════════════════════════════════════════
#  Black-76 Greeks（向量化，与 compute_greeks_b76.py 完全一致）
# ══════════════════════════════════════════════════════

def compute_greeks_vec(F, K, T, r, sigma, cp, V_b76):
    """
    返回 DataFrame 含 delta/gamma/vega/theta_1d/vanna/volga
    """
    n   = len(F)
    out = {c: np.full(n, np.nan, dtype=np.float64)
           for c in ['delta', 'gamma', 'vega', 'theta_1d', 'vanna', 'volga']}

    valid = (
        (~np.isnan(sigma)) & (sigma > 1e-6) & (T > 1e-6)
        & (F > 0) & (K > 0) & (~np.isnan(V_b76))
    )
    if not valid.any():
        return pd.DataFrame(out)

    Fv, Kv, Tv, rv, sv, cv, Vv = (
        F[valid].astype(float), K[valid].astype(float),
        T[valid].astype(float), r[valid].astype(float),
        sigma[valid].astype(float), cp[valid],
        V_b76[valid].astype(float)
    )
    sq  = np.sqrt(Tv)
    D   = np.exp(-rv * Tv)
    d1  = (np.log(Fv / Kv) + 0.5 * sv**2 * Tv) / (sv * sq)
    d2  = d1 - sv * sq
    nd1 = norm.pdf(d1)
    Nd1 = norm.cdf(d1)
    ic  = (cv == 'C')
    ve  = D * Fv * nd1 * sq

    out['delta'   ][valid] = np.where(ic, Nd1, Nd1 - 1.0)
    out['gamma'   ][valid] = D * nd1 / (Fv * sv * sq)
    out['vega'    ][valid] = ve
    out['theta_1d'][valid] = (rv * Vv - D * Fv * nd1 * sv / (2.0 * sq)) / 252.0
    out['vanna'   ][valid] = -D * nd1 * d2 / sv
    out['volga'   ][valid] = ve * d1 * d2 / sv

    return pd.DataFrame(out)


# ══════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════

def step1_load_index():
    print('[1/7] 加载 IndexMinuteBar...')
    idx = pd.read_parquet(IDX_FILE, columns=['minute', 'trade_date', 'close'])
    idx['minute']     = pd.to_datetime(idx['minute'])
    idx['trade_date'] = pd.to_datetime(idx['trade_date'])
    idx['index_close'] = pd.to_numeric(idx['close'], errors='coerce')
    idx = idx.dropna(subset=['index_close'])
    idx = idx[['minute', 'trade_date', 'index_close']].drop_duplicates('minute')
    print(f'  IndexMinuteBar: {len(idx):,} 行，'
          f'{idx["trade_date"].min().date()} ~ {idx["trade_date"].max().date()}')
    return idx


def step2_parse_mo(chunk):
    """
    解析 MOMinuteBar chunk：
      securityCode 格式 MO2407-C-4350
      → call_put, strike_price, contract_month, delivery_date
    """
    # 提取字段
    chunk['minute']     = pd.to_datetime(chunk['minute'])
    chunk['trade_date'] = pd.to_datetime(chunk['trade_date'])

    # 价格转 float
    for c in ['open','high','low','close','bid1','ask1']:
        chunk[c] = pd.to_numeric(chunk[c], errors='coerce')

    # 解析 securityCode
    parts = chunk['securityCode'].str.extract(r'MO(\d{4})-([CP])-(\d+)')
    chunk['contract_month'] = parts[0]
    chunk['call_put']       = parts[1]
    chunk['strike_price']   = pd.to_numeric(parts[2], errors='coerce')

    # 交割日映射
    chunk['delivery_date'] = chunk['contract_month'].map(DELIVERY_DATES)

    # 过滤无映射合约
    chunk = chunk.dropna(subset=['delivery_date', 'strike_price'])

    # mid_price（优先 bid/ask 均值，fallback close）
    mid = (chunk['bid1'] + chunk['ask1']) / 2.0
    chunk['mid_price'] = np.where(
        (chunk['bid1'] > 0) & (chunk['ask1'] > 0),
        mid,
        chunk['close']
    )
    chunk = chunk[chunk['mid_price'] > 0]
    return chunk


def step3_merge_and_filter(mo, idx):
    print('[3/7] 合并 Index 分钟数据并过滤...')
    mo = mo.merge(idx[['minute', 'index_close']], on='minute', how='left')
    mo = mo.dropna(subset=['index_close'])
    mo['moneyness'] = mo['strike_price'] / mo['index_close']
    mo = mo[(mo['moneyness'] >= MIN_MONO) & (mo['moneyness'] <= MAX_MONO)]
    print(f'  过滤后: {len(mo):,} 行')
    return mo


def step4_features(mo):
    print('[4/7] 计算 T_days / T_year / exp_slot...')
    mo['T_days'] = (mo['delivery_date'] - mo['trade_date']).dt.days
    mo = mo[mo['T_days'] > 0]
    mo['T_year'] = mo['T_days'] / 252.0
    mo['r']      = DEFAULT_R

    # exp_slot：每 (minute, trade_date) 内按 delivery_date 排名
    mo['exp_slot'] = (
        mo.groupby(['minute'])['delivery_date']
          .transform(lambda x: x.rank(method='dense').astype(int))
    )
    return mo


def step5_implied_forward(mo):
    """
    隐含远期：F = K + e^{rT}·(C_mid − P_mid)
    对每个 (minute, delivery_date) 配对各执行价，取中位数
    """
    print('[5/7] 计算隐含远期价格...')
    calls = mo[mo['call_put'] == 'C'][
        ['minute', 'delivery_date', 'strike_price', 'T_year', 'r', 'mid_price']
    ].rename(columns={'mid_price': 'C_mid'})
    puts = mo[mo['call_put'] == 'P'][
        ['minute', 'delivery_date', 'strike_price', 'T_year', 'r', 'mid_price']
    ].rename(columns={'mid_price': 'P_mid'})

    pairs = calls.merge(puts, on=['minute', 'delivery_date', 'strike_price', 'T_year', 'r'])
    pairs['F_k'] = (pairs['strike_price']
                    + np.exp(pairs['r'] * pairs['T_year'])
                    * (pairs['C_mid'] - pairs['P_mid']))
    pairs = pairs[pairs['F_k'] > 0]

    fwd = (pairs.groupby(['minute', 'delivery_date'])['F_k']
               .median()
               .reset_index()
               .rename(columns={'F_k': 'F'}))
    mo = mo.merge(fwd, on=['minute', 'delivery_date'], how='left')
    # fallback：无配对时用 index_close
    mo['F'] = mo['F'].fillna(mo['index_close'])
    print(f'  隐含远期配对: {len(pairs):,} 对，'
          f'F 均值: {mo["F"].mean():.1f}')
    return mo


def step6_iv_greeks(mo):
    print('[6/7] 计算 IV（向量化 Newton-Raphson）和 Greeks...')
    n = len(mo)
    is_call = (mo['call_put'].values == 'C')

    iv = solve_iv_newton(
        price   = mo['mid_price'].values,
        F       = mo['F'].values,
        K       = mo['strike_price'].values,
        T       = mo['T_year'].values,
        r       = DEFAULT_R,
        is_call = is_call,
    )
    mo['iv'] = iv
    n_iv = int((~np.isnan(iv)).sum())
    print(f'  有效 IV: {n_iv:,} / {n:,} ({100*n_iv/n:.1f}%)')

    # B76 理论价格（theta 用）
    valid_iv = ~np.isnan(iv)
    sv  = iv[valid_iv]
    Fv  = mo['F'].values[valid_iv]
    Kv  = mo['strike_price'].values[valid_iv]
    Tv  = mo['T_year'].values[valid_iv]
    rv  = np.full(valid_iv.sum(), DEFAULT_R)
    cv  = is_call[valid_iv]
    D   = np.exp(-rv * Tv)
    sqv = np.sqrt(Tv)
    d1  = (np.log(Fv / Kv) + 0.5 * sv**2 * Tv) / (sv * sqv)
    d2  = d1 - sv * sqv
    Nd1 = norm.cdf(d1)
    Nd2 = norm.cdf(d2)
    Vc  = D * (Fv * Nd1 - Kv * Nd2)
    Vp  = D * (Kv * (1 - Nd2) - Fv * (1 - Nd1))
    V_arr = np.full(n, np.nan)
    V_arr[valid_iv] = np.where(cv, Vc, Vp)
    mo['V_b76'] = V_arr

    # Greeks
    greeks = compute_greeks_vec(
        F     = mo['F'].values,
        K     = mo['strike_price'].values,
        T     = mo['T_year'].values,
        r     = np.full(n, DEFAULT_R),
        sigma = iv,
        cp    = mo['call_put'].values,
        V_b76 = V_arr,
    )
    for col in greeks.columns:
        mo[col] = greeks[col].values

    return mo


def step7_save(mo):
    print('[7/7] 按 trade_date 分区保存 Parquet...')
    os.makedirs(OUT_DIR, exist_ok=True)

    # 最终列顺序（与 option_greeks_b76.csv 对齐）
    out_cols = [
        'minute', 'securityCode', 'trade_date', 'delivery_date',
        'contract_month', 'call_put', 'strike_price',
        'open', 'high', 'low', 'close', 'bid1', 'ask1',
        'bid1_volume', 'ask1_volume', 'mid_price', 'index_close',
        'moneyness', 'T_days', 'T_year', 'exp_slot', 'r',
        'F', 'iv', 'V_b76',
        'delta', 'gamma', 'vega', 'theta_1d', 'vanna', 'volga',
    ]
    out_cols = [c for c in out_cols if c in mo.columns]

    # 按 trade_date 分区写出
    dates = sorted(mo['trade_date'].dt.date.unique())
    total_written = 0
    for d in dates:
        day_df = mo[mo['trade_date'].dt.date == d][out_cols].copy()
        day_df['trade_date'] = day_df['trade_date'].dt.strftime('%Y-%m-%d')
        part_dir = os.path.join(OUT_DIR, f'trade_date={d}')
        os.makedirs(part_dir, exist_ok=True)
        table = pa.Table.from_pandas(day_df, preserve_index=False)
        pq.write_table(table, os.path.join(part_dir, 'data.parquet'),
                       compression='snappy')
        total_written += len(day_df)

    size_mb = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, files in os.walk(OUT_DIR)
        for f in files if f.endswith('.parquet')
    ) / 1e6
    print(f'  → {OUT_DIR}/')
    print(f'  日期分区数: {len(dates)}，总行数: {total_written:,}，'
          f'磁盘: {size_mb:.1f} MB')


# ══════════════════════════════════════════════════════
#  Main（分块处理，控制内存）
# ══════════════════════════════════════════════════════

def main():
    print('=' * 62)
    print(' MO 期权分钟 Greeks 数据库构建（Black-76）')
    print('=' * 62)

    # 1. 加载 Index
    idx = step1_load_index()

    # 2. 按 trade_date 分块处理 MO 数据（减少内存峰值）
    print('[2/7] 加载 MOMinuteBar（按日分块处理）...')
    mo_raw = pd.read_parquet(MO_FILE)
    trade_dates = sorted(mo_raw['trade_date'].unique())
    print(f'  MO 总行数: {len(mo_raw):,}，交易日数: {len(trade_dates)}')

    all_chunks = []
    for i, td in enumerate(trade_dates, 1):
        chunk = mo_raw[mo_raw['trade_date'] == td].copy()
        chunk = step2_parse_mo(chunk)
        if chunk.empty:
            continue
        if (i % 50 == 0) or (i == len(trade_dates)):
            print(f'  解析进度: {i}/{len(trade_dates)} 日，'
                  f'当前累计: {sum(len(c) for c in all_chunks)+len(chunk):,} 行')
        all_chunks.append(chunk)

    mo = pd.concat(all_chunks, ignore_index=True)
    del all_chunks, mo_raw
    print(f'  解析完成，有效行: {len(mo):,}')

    # 3-6. 特征计算
    mo = step3_merge_and_filter(mo, idx)
    mo = step4_features(mo)
    mo = step5_implied_forward(mo)
    mo = step6_iv_greeks(mo)

    # 7. 保存
    step7_save(mo)

    print('\n[完成]')
    print('\n── 调用示例 ──────────────────────────────────────────')
    print("import pyarrow.parquet as pq, pandas as pd")
    print("# 读取单日数据")
    print("ds = pq.ParquetDataset('mo_greeks_minute',")
    print("         filters=[('trade_date','=','2025-01-02')])")
    print("df = ds.read().to_pandas()")
    print()
    print("# 读取多日数据")
    print("df = pd.read_parquet('mo_greeks_minute',")
    print("         filters=[('trade_date','>=','2025-01-01'),")
    print("                  ('trade_date','<=','2025-01-31')])")


if __name__ == '__main__':
    main()
