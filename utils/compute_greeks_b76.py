"""
MO 期权 Greeks 计算脚本（Black-76 + 隐含远期价格 + Shibor 利率）
=================================================================
1. 从 Tushare 获取 Shibor 无风险利率（需填入 TUSHARE_TOKEN）
2. 用看跌看涨平价计算隐含远期价格  F = K + e^(rT)·(C_K − P_K)，
   对每个 (trade_date, delivery_date) 取各执行价中位数
3. 用 Black-76 + Brent 法求隐含波动率 IV
4. 用 Black-76 计算 Greeks：delta / gamma / vega / theta / vanna / volga
5. 按二级期限分类（exp_slot × T_bin）× 9 个 moneyness bin 汇总均值/标准差

Greeks 定义（Black-76，D = e^{-rT}）：
  spot_delta  : Call = N(d1)，Put = N(d1)−1
                  [F=S·e^{rT} ⇒ dC/dS = D·e^{rT}·N(d1) = N(d1)]
  gamma       : D·φ(d1) / (F·σ·√T)        （对远期价格的 gamma）
  vega        : D·F·φ(d1)·√T              （每1单位σ的价值变动）
  theta_1d    : (r·V_B76 − D·F·φ(d1)·σ/(2√T)) / 252  （每交易日，通常为负）
  vanna       : −D·φ(d1)·d2 / σ           （∂delta/∂σ 前向视角）
  volga       : vega·d1·d2 / σ            （∂vega/∂σ）

时间惯例：T_year = T_days / 252（交易日年化）

输出：
  option_greeks_b76.csv      原始字段 + 所有新增字段
  greeks_stats_b76.xlsx      9 个 moneyness 分 sheet，各含
                             call_put × T_bin × exp_slot 均值 / 标准差

运行：python compute_greeks_b76.py
"""

import os, warnings
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════
#  配置区（用户需填写 TUSHARE_TOKEN）
# ══════════════════════════════════════════════════════
TUSHARE_TOKEN     = '799e99ffa3614c5f6b88d22bae4da01a4c5ae5dae01da205aa2a83a6'         # ← 填入你的 Tushare token
DATA_PATH         = 'option_data.csv'
OUT_CSV           = 'option_greeks_b76.csv'
OUT_XLSX          = 'greeks_stats_b76.xlsx'
DEFAULT_RISK_FREE = 0.025      # Shibor 不可用时的备用利率（年化小数）
MIN_PRICE         = 0.5        # 过滤流动性差的合约（结算价 < 0.5）

# ── 9 个 moneyness 分桶（与其他脚本完全一致） ─────────
BINS_EDGES = [0.0, 0.91, 0.93, 0.95, 0.97, 1.03, 1.05, 1.07, 1.12, 2.0]
BINS_KEYS  = ['deep_lo', 'med_lo', 'light_lo2', 'light_lo1', 'atm',
               'light_hi1', 'light_hi2', 'med_hi', 'deep_hi']
BIN_NICE   = {
    'deep_lo':   'K/S<0.91',      'med_lo':    'K/S 0.91-0.93',
    'light_lo2': 'K/S 0.93-0.95', 'light_lo1': 'K/S 0.95-0.97',
    'atm':       'ATM 0.97-1.03',
    'light_hi1': 'K/S 1.03-1.05', 'light_hi2': 'K/S 1.05-1.07',
    'med_hi':    'K/S 1.07-1.12', 'deep_hi':   'K/S>1.12',
}

# ── 二级时间分桶（与其他脚本完全一致） ────────────────
T_BINS   = [0, 5, 10, 15, 20, 30, 45, 60, 90, 130, 200, 300]
T_LABELS = ['0-5', '5-10', '10-15', '15-20', '20-30',
            '30-45', '45-60', '60-90', '90-130', '130-200', '200+']

# ══════════════════════════════════════════════════════
#  Shibor 利率接口
# ══════════════════════════════════════════════════════

def _shibor_term(t_days: int) -> str:
    """根据剩余天数选择最近的 Shibor 期限"""
    if t_days <= 1:   return 'on'
    if t_days <= 7:   return '1w'
    if t_days <= 14:  return '2w'
    if t_days <= 30:  return '1m'
    if t_days <= 90:  return '3m'
    if t_days <= 180: return '6m'
    if t_days <= 270: return '9m'
    return '1y'


def fetch_shibor(start_date: str, end_date: str) -> pd.DataFrame:
    """
    从 Tushare 拉取 Shibor 日利率数据。
    返回：DataFrame，index = 日期字符串 'YYYYMMDD'，
          列 = on / 1w / 2w / 1m / 3m / 6m / 9m / 1y（已转换为小数）
    若 token 为空或请求失败，返回空 DataFrame，后续使用 DEFAULT_RISK_FREE。
    """
    if not TUSHARE_TOKEN:
        print('  [Shibor] TUSHARE_TOKEN 为空，将使用默认利率 '
              f'{DEFAULT_RISK_FREE:.3f}')
        return pd.DataFrame()
    try:
        import tushare as ts
        ts.set_token('799e99ffa3614c5f6b88d22bae4da01a4c5ae5dae01da205aa2a83a6')
        pro = ts.pro_api()
        df  = pro.shibor(start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            print('  [Shibor] Tushare 返回空数据，使用默认利率')
            return pd.DataFrame()
        df = df.set_index('date').sort_index()
        # Tushare 返回的 Shibor 为百分比，转换为小数
        rate_cols = [c for c in ['on','1w','2w','1m','3m','6m','9m','1y']
                     if c in df.columns]
        df[rate_cols] = df[rate_cols] / 100.0
        print(f'  [Shibor] 获取 {len(df)} 条记录 '
              f'({df.index.min()} ~ {df.index.max()})')
        return df
    except Exception as e:
        print(f'  [Shibor] 获取失败: {e}，使用默认利率')
        return pd.DataFrame()


def _build_rate_map(df: pd.DataFrame,
                    shibor_df: pd.DataFrame) -> pd.Series:
    """
    为每个唯一 (trade_date_str, T_days) 预计算一次利率，避免重复查询。
    返回与 df 等长的 Series。
    """
    if shibor_df.empty:
        return pd.Series(DEFAULT_RISK_FREE, index=df.index)

    keys = df[['trade_date_str', 'T_days']].drop_duplicates()
    rate_map: dict = {}
    for _, row in keys.iterrows():
        td   = row['trade_date_str']
        td_i = int(row['T_days'])
        col  = _shibor_term(td_i)
        # 向前填充：找当日或之前最近的有效记录
        avail = shibor_df.index[shibor_df.index <= td]
        if len(avail) == 0 or col not in shibor_df.columns:
            rate_map[(td, td_i)] = DEFAULT_RISK_FREE
        else:
            val = shibor_df.loc[avail[-1], col]
            rate_map[(td, td_i)] = float(val) if pd.notna(val) else DEFAULT_RISK_FREE

    return df.apply(
        lambda x: rate_map.get(
            (x['trade_date_str'], int(x['T_days'])), DEFAULT_RISK_FREE
        ), axis=1
    )

# ══════════════════════════════════════════════════════
#  Black-76 定价 & IV 求解
# ══════════════════════════════════════════════════════

def _b76_price(F: float, K: float, T: float,
               r: float, sigma: float, cp: str) -> float:
    """Black-76 期权理论价格（标量版，供 Brent 法使用）"""
    D  = np.exp(-r * T)
    sq = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    if cp == 'C':
        return D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def _b76_iv(price: float, F: float, K: float,
            T: float, r: float, cp: str) -> float:
    """Black-76 隐含波动率（Brent 法）"""
    if T <= 0 or F <= 0 or K <= 0 or price <= 0:
        return np.nan
    D        = np.exp(-r * T)
    intrinsic = D * max(0.0, (F - K) if cp == 'C' else (K - F))
    if price <= intrinsic + 1e-6:
        return np.nan
    try:
        iv = brentq(
            lambda s: _b76_price(F, K, T, r, s, cp) - price,
            1e-6, 10.0, xtol=1e-6, maxiter=200
        )
        return iv if 0.01 < iv < 5.0 else np.nan
    except Exception:
        return np.nan

# ══════════════════════════════════════════════════════
#  Black-76 Greeks（全向量化）
# ══════════════════════════════════════════════════════

def _compute_greeks_vec(
    F:     np.ndarray,
    K:     np.ndarray,
    T:     np.ndarray,
    r_arr: np.ndarray,
    sigma: np.ndarray,
    cp:    np.ndarray,
    V_b76: np.ndarray,
) -> pd.DataFrame:
    """
    Black-76 Greeks 向量化计算。
    V_b76  : 对应的 Black-76 理论价格（用于 theta 的 PDE 关系）
    返回 DataFrame：delta, gamma, vega, theta_1d, vanna, volga
    """
    n   = len(F)
    out = {c: np.full(n, np.nan) for c in
           ['delta', 'gamma', 'vega', 'theta_1d', 'vanna', 'volga']}

    valid = (
        (~np.isnan(sigma)) & (sigma > 1e-6) & (T > 1e-6)
        & (F > 0) & (K > 0) & (~np.isnan(V_b76))
    )
    if not valid.any():
        return pd.DataFrame(out)

    Fv  = F[valid].astype(float)
    Kv  = K[valid].astype(float)
    Tv  = T[valid].astype(float)
    rv  = r_arr[valid].astype(float)
    sv  = sigma[valid].astype(float)
    cv  = cp[valid]
    Vv  = V_b76[valid].astype(float)

    sq      = np.sqrt(Tv)
    D       = np.exp(-rv * Tv)
    d1      = (np.log(Fv / Kv) + 0.5 * sv ** 2 * Tv) / (sv * sq)
    d2      = d1 - sv * sq
    nd1     = norm.pdf(d1)
    Nd1     = norm.cdf(d1)
    is_call = (cv == 'C')

    # ── Spot Delta ─────────────────────────────────────
    # F = S·e^{rT}  ⟹  dC/dS = D·e^{rT}·N(d1) = N(d1)
    out['delta'][valid]    = np.where(is_call, Nd1, Nd1 - 1.0)

    # ── Gamma（对远期价格 F 的二阶导）─────────────────
    out['gamma'][valid]    = D * nd1 / (Fv * sv * sq)

    # ── Vega（每1单位σ）───────────────────────────────
    ve = D * Fv * nd1 * sq
    out['vega'][valid]     = ve

    # ── Theta（每交易日，Black-76 PDE：θ = r·V − D·F·φ(d1)·σ/(2√T)）
    theta_ann              = rv * Vv - D * Fv * nd1 * sv / (2.0 * sq)
    out['theta_1d'][valid] = theta_ann / 252.0

    # ── Vanna = ∂delta/∂σ（前向视角）= −D·φ(d1)·d2/σ ──
    out['vanna'][valid]    = -D * nd1 * d2 / sv

    # ── Volga = ∂vega/∂σ = vega·d1·d2/σ ───────────────
    out['volga'][valid]    = ve * d1 * d2 / sv

    return pd.DataFrame(out)

# ══════════════════════════════════════════════════════
#  主流程各阶段
# ══════════════════════════════════════════════════════

def step1_load() -> tuple[pd.DataFrame, int]:
    print('[1/6] 加载 option_data.csv...')
    df    = pd.read_csv(DATA_PATH)
    n_raw = len(df)
    print(f'  原始行数: {n_raw:,}')

    df['trade_date']    = pd.to_datetime(df['trade_date'])
    df['delivery_date'] = pd.to_datetime(df['delivery_date'])
    df['T_days']        = (df['delivery_date'] - df['trade_date']).dt.days
    df['T_year']        = df['T_days'] / 252.0          # 交易日年化惯例
    df['S']             = df['index_close']
    df['K']             = df['strike_price']
    df['price']         = df['s_dq_settle']
    df['cp']            = df['call_put']
    df['moneyness']     = df['K'] / df['S']

    # exp_slot：每交易日按到期日远近排名（1=最近，6=最远）
    df = df.sort_values(['trade_date', 'delivery_date']).reset_index(drop=True)
    df['exp_slot'] = (
        df.groupby('trade_date')['delivery_date']
          .transform(lambda x: x.rank(method='dense').astype(int))
    )

    # 分桶
    df['T_bin']    = pd.cut(df['T_days'], bins=T_BINS,
                            labels=T_LABELS, right=True)
    df['mono_bin'] = pd.cut(df['moneyness'], bins=BINS_EDGES,
                            labels=BINS_KEYS, right=False)

    # trade_date 字符串（Shibor 查询用，格式 YYYYMMDD）
    df['trade_date_str'] = df['trade_date'].dt.strftime('%Y%m%d')

    print(f'  exp_slot 分布: {dict(df["exp_slot"].value_counts().sort_index())}')
    return df, n_raw


def step2_shibor(df: pd.DataFrame) -> pd.DataFrame:
    print('[2/6] 获取 Shibor 利率并构建利率映射...')
    start     = df['trade_date_str'].min()
    end       = df['trade_date_str'].max()
    shibor_df = fetch_shibor(start, end)
    df['r']   = _build_rate_map(df, shibor_df)
    print(f'  利率范围: {df["r"].min():.4f} ~ {df["r"].max():.4f}  '
          f'(均值 {df["r"].mean():.4f})')
    return df


def step3_implied_forward(df: pd.DataFrame) -> pd.DataFrame:
    """
    隐含远期价格：F = K + e^{rT}·(C_K − P_K)
    对每个 (trade_date, delivery_date) 内各执行价配对，取中位数。
    """
    print('[3/6] 计算隐含远期价格（看跌看涨平价）...')

    calls = (df[df['cp'] == 'C']
             [['trade_date', 'delivery_date', 'K', 'T_year', 'r', 'price']]
             .rename(columns={'price': 'C_price'}))
    puts  = (df[df['cp'] == 'P']
             [['trade_date', 'delivery_date', 'K', 'T_year', 'r', 'price']]
             .rename(columns={'price': 'P_price'}))

    pairs = calls.merge(puts, on=['trade_date', 'delivery_date', 'K', 'T_year', 'r'])
    pairs['F_k'] = (pairs['K']
                    + np.exp(pairs['r'] * pairs['T_year'])
                    * (pairs['C_price'] - pairs['P_price']))
    pairs = pairs[pairs['F_k'] > 0]

    fwd = (pairs.groupby(['trade_date', 'delivery_date'])['F_k']
                .median()
                .reset_index()
                .rename(columns={'F_k': 'F'}))
    print(f'  配对执行价组: {len(pairs):,}，唯一合约组: {len(fwd):,}')
    print(f'  F 范围: {fwd["F"].min():.1f} ~ {fwd["F"].max():.1f}  '
          f'(均值 {fwd["F"].mean():.1f})')

    df = df.merge(fwd, on=['trade_date', 'delivery_date'], how='left')
    n_miss = df['F'].isna().sum()
    if n_miss > 0:
        print(f'  ⚠ {n_miss:,} 行无配对数据，以 S 替代 F')
        df['F'] = df['F'].fillna(df['S'])
    return df


def step4_iv(df: pd.DataFrame) -> pd.DataFrame:
    print('[4/6] 计算 Black-76 IV（Brent 法，约需 1-2 分钟）...')

    mask   = (
        (df['price'] > MIN_PRICE)
        & df['F'].notna() & (df['F'] > 0)
        & (df['T_days'] > 0)
    )
    n_raw  = len(df)
    iv_arr = np.full(n_raw, np.nan)

    for row in df[mask][['price','F','K','T_year','r','cp']].itertuples(index=True):
        iv_arr[row.Index] = _b76_iv(
            row.price, row.F, row.K, row.T_year, row.r, row.cp
        )

    df['iv']  = iv_arr
    n_iv = int((~np.isnan(iv_arr)).sum())
    print(f'  有效 IV: {n_iv:,} / {n_raw:,} ({100*n_iv/n_raw:.1f}%)')

    # 计算 B76 理论价格（theta 用）
    print('  计算 B76 理论价格...')
    valid_iv = ~np.isnan(iv_arr)
    sub      = df[valid_iv]
    sv       = iv_arr[valid_iv]
    D_v      = np.exp(-sub['r'].values * sub['T_year'].values)
    sq_v     = np.sqrt(sub['T_year'].values)
    d1_v     = (np.log(sub['F'].values / sub['K'].values)
                + 0.5 * sv ** 2 * sub['T_year'].values) / (sv * sq_v)
    d2_v     = d1_v - sv * sq_v
    is_c     = (sub['cp'].values == 'C')
    V_c      = D_v * (sub['F'].values * norm.cdf(d1_v) - sub['K'].values * norm.cdf(d2_v))
    V_p      = D_v * (sub['K'].values * norm.cdf(-d2_v) - sub['F'].values * norm.cdf(-d1_v))
    V_arr    = np.full(n_raw, np.nan)
    V_arr[valid_iv] = np.where(is_c, V_c, V_p)
    df['V_b76'] = V_arr

    return df


def step5_greeks(df: pd.DataFrame) -> pd.DataFrame:
    print('[5/6] 计算 Greeks（向量化）...')
    greeks = _compute_greeks_vec(
        F     = df['F'].values,
        K     = df['K'].values,
        T     = df['T_year'].values,
        r_arr = df['r'].values,
        sigma = df['iv'].values,
        cp    = df['cp'].values,
        V_b76 = df['V_b76'].values,
    )
    for col in greeks.columns:
        df[col] = greeks[col].values

    print('\n── Black-76 Greeks 统计摘要（有效行）──')
    for cp, lbl in [('C', 'Call'), ('P', 'Put')]:
        sub = df[(df['cp'] == cp) & df['iv'].notna()]
        print(f'\n▶ {lbl}  n={len(sub):,}')
        print(sub[['iv','delta','gamma','vega','theta_1d','vanna','volga']]
              .describe(percentiles=[.1, .25, .5, .75, .9])
              .round(5).to_string())
    return df


def step6_stats_and_save(df: pd.DataFrame, n_raw: int) -> None:
    print('\n[6/6] 生成统计并保存...')

    # ── 汇总统计 ─────────────────────────────────────
    greek_cols = ['iv', 'delta', 'gamma', 'vega', 'theta_1d', 'vanna', 'volga']
    keep = df[
        df['iv'].notna() & df['mono_bin'].notna() & df['T_bin'].notna()
    ].copy()
    keep['mono_bin'] = keep['mono_bin'].astype(str)
    keep['T_bin']    = keep['T_bin'].astype(str)

    stats_dict: dict = {}
    for bkey in BINS_KEYS:
        sub = keep[keep['mono_bin'] == bkey]
        if sub.empty:
            continue
        grp      = sub.groupby(['call_put', 'T_bin', 'exp_slot'])
        mean_df  = grp[greek_cols].mean().round(5).add_suffix('_mean')
        std_df   = grp[greek_cols].std().round(5).add_suffix('_std')
        count_s  = grp['iv'].count().rename('n')
        result   = mean_df.join(std_df).join(count_s).reset_index()
        result['T_bin'] = pd.Categorical(result['T_bin'],
                                          categories=T_LABELS, ordered=True)
        result = result.sort_values(['call_put', 'T_bin', 'exp_slot'])
        stats_dict[bkey] = result

    # ── 保存 CSV ──────────────────────────────────────
    print(f'  保存 {OUT_CSV}...')
    orig_cols = list(pd.read_csv(DATA_PATH, nrows=0).columns)
    new_cols  = [
        'T_days', 'T_year', 'moneyness', 'exp_slot', 'T_bin', 'mono_bin',
        'r', 'F', 'iv',
        'delta', 'gamma', 'vega', 'theta_1d', 'vanna', 'volga',
    ]
    out_cols = orig_cols + [c for c in new_cols if c not in orig_cols]
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(OUT_CSV, index=False)
    size_mb = os.path.getsize(OUT_CSV) / 1e6
    print(f'  → {OUT_CSV}  ({n_raw:,} 行，{len(out_cols)} 列，{size_mb:.1f} MB)')

    # ── 保存 Excel ────────────────────────────────────
    print(f'  保存 {OUT_XLSX}...')
    with pd.ExcelWriter(OUT_XLSX, engine='openpyxl') as writer:
        for bkey in BINS_KEYS:
            if bkey not in stats_dict:
                continue
            sheet = BIN_NICE[bkey].replace('/', '_').replace(' ', '_')[:31]
            stats_dict[bkey].to_excel(writer, sheet_name=sheet, index=False)
    print(f'  → {OUT_XLSX}  ({len(stats_dict)} 个 sheet)')

    # ── 字段说明 ──────────────────────────────────────
    print('\n新增字段说明:')
    print('  T_days    : 剩余到期天数（自然日）')
    print('  T_year    : T_days / 252（交易日年化惯例）')
    print('  moneyness : K / S')
    print('  exp_slot  : 到期槽位（1=最近，6=最远，按 delivery_date 排名）')
    print('  T_bin     : 剩余天数二级分桶')
    print('  mono_bin  : moneyness 分桶键名（9 个区间）')
    print('  r         : Shibor 年化无风险利率（小数）')
    print('  F         : 隐含远期价格（看跌看涨平价中位数）')
    print('  iv        : Black-76 隐含波动率（年化）')
    print('  delta     : ∂V/∂S（spot delta，Call∈[0,1]，Put∈[-1,0]）')
    print('  gamma     : D·φ(d1)/(F·σ·√T)（对远期价格的 gamma）')
    print('  vega      : D·F·φ(d1)·√T（每1单位σ的价格变动）')
    print('  theta_1d  : (r·V_B76 − D·F·φ(d1)·σ/(2√T)) / 252，每交易日')
    print('  vanna     : −D·φ(d1)·d2/σ  = ∂delta/∂σ（前向视角）')
    print('  volga     : vega·d1·d2/σ   = ∂vega/∂σ')

# ══════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════

def main():
    print('=' * 62)
    print(' MO 期权 Black-76 Greeks（隐含远期 + Shibor）')
    print('=' * 62)
    if not TUSHARE_TOKEN:
        print(f'⚠  TUSHARE_TOKEN 为空 → 使用默认利率 {DEFAULT_RISK_FREE:.4f}')

    df, n_raw = step1_load()
    df        = step2_shibor(df)
    df        = step3_implied_forward(df)
    df        = step4_iv(df)
    df        = step5_greeks(df)
    step6_stats_and_save(df, n_raw)

    print('\n[完成]')


if __name__ == '__main__':
    main()
