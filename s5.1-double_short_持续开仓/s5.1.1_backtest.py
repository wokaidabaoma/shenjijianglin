#!/usr/bin/env python3
"""
Backtest 5.1.1 — 双卖主策略 + Delta对冲 + 尾部Put保护（精简稳健版）
======================================================================

【核心策略】
  卖出微OTM Strangle（Call kf≈1.03 + Put kf≈0.97），持仓吃Theta衰减，
  通过Delta对冲管理方向风险，通过M1 OTM Put保护极端下跌的尾部风险。

【相比5.1的修正】
  ① 关闭冷却期（COOLDOWN_MIN=0）：不人为限制开仓节奏
  ② 关闭止盈退出：卖方策略靠时间推进，不应过早了结有利仓位
  ③ 关闭止损退出：改用IV飙升（1.4倍触发，更早感知风险）替代价格止损
  ④ 关闭月度P&L控制：阈值10%形同虚设，删除
  ⑤ VOV_WINDOW: 240→1200，恢复Regime稳定性（原设计意图）
  ⑥ TREND_FILTER_LIMIT: 5%→8%，减少对震荡行情的误杀，避免空窗数月
  ⑦ MAX_STRANGLE_PER_EXPIRY: 5→2，真正起到分散到期日作用
  ⑧ IV_SPIKE_MULT: 1.8→1.4，确保在大亏前更早感知风险并退出
  ⑨ Tail Put增加止盈退出（TAIL_PROFIT_MULT=1.5）：浮盈150%时兑现保护收益
  ⑩ 所有平仓记录价格兜底：无法获取价格时用开仓价代替，确保不丢失记录

【出场优先级（每分钟新鲜计算，无跨分钟积累）】
  双卖: force_close → max_hold → iv_spike → tg_deteriorate
  Tail Put: force_close → tail_profit
  Hedge: delta_neutral（净Delta恢复中性）

【记录字段一致性】
  所有 strangle / tail_put / hedge 记录使用相同列结构，
  pnl_gross / commission / pnl_net 三字段均完整填充。
"""

from __future__ import annotations

import glob
import warnings
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


# ══════════════════════════════════════════════════════════════
#  【参数配置】每个参数均注明含义与调参逻辑
# ══════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'mo_greeks_minute'

# ── 入场信号核心 ──────────────────────────────────────────────
# iv_ratio = 次月ATM IV / 近月ATM IV，z-score衡量偏离程度
# z越高 → 近月相对被低估或权利金更厚 → 开仓信号越强
ROLLING_WIN      = 1200   # 滚动均值窗口（分钟），约5个交易日
MIN_PERIODS      = 1200   # 窗口最小有效样本数，不足则无信号
ENTRY_SIGMA_LIST = [2.1, 2.2, 2.3]  # 各组回测的入场z-score阈值

# ── 行权价目标（微OTM Strangle）────────────────────────────────
# 偏离ATM约3%，提供价格缓冲区，ATM附近Delta变化慢，持仓更稳
CALL_KF_TARGET = 1.03   # 目标 strike_price / F ≈ 1.03
PUT_KF_TARGET  = 0.97   # 目标 strike_price / F ≈ 0.97
KF_TOL         = 0.02   # 筛选容差：Call在(1.01,1.05)，Put在(0.95,0.99)
KS_LO          = 0.97   # ATM区间下界（用于信号、对冲候选、iv_atm计算）
KS_HI          = 1.03   # ATM区间上界

# ── 执行假设 ──────────────────────────────────────────────────
# 买入用ask1，卖出用bid1，真实反映市价单的买卖价差摩擦
CONTRACT_MULT      = 100  # 合约乘数（铁矿石期权100吨/手）
COMMISSION_PER_LEG = 15   # 每腿手续费（元），开平各计一次

# ── 流动性与到期约束 ──────────────────────────────────────────
MIN_VOLUME_M0    = 1000   # 前日成交量门槛（手），低于此不开仓
NO_OPEN_DAYS     = 7      # 距到期<7个交易日禁止开新仓
FORCE_CLOSE_DAYS = 3      # 到期前3个交易日强制平仓
FORCE_CLOSE_HOUR = 14     # 强平触发时间：14:01
FORCE_CLOSE_MIN  = 1

# ── 资金管理 ──────────────────────────────────────────────────
INITIAL_CAPITAL         = 2_000_000  # 初始资金（元）
MARGIN_RATIO            = 0.12       # 双卖保证金估算比例：(C+P)权利金×12%×2
LOT_CAPITAL_FRACTION    = 0.10       # 单笔最多占用总资金的10%
MAX_LOTS_PER_TRADE      = 5          # 单笔手数硬上限
MAX_STRANGLE_PER_EXPIRY = 2          # 同一到期日最多2笔双卖（分散到期集中风险）
MAX_CAPITAL_DEPLOYED      = 2_000_000  # 正常体制下最大总占用资金
MAX_CAPITAL_DEPLOYED_HIGH = 1_000_000  # HIGH体制资金上限降至50%（高波期降低整体敞口）

# ── 禁用的出场机制（本版本不使用，注释保留以备参考） ──────────
# COOLDOWN_MIN            = 0   → 关闭冷却期，不限制开仓节奏
# STRANGLE_PROFIT_TARGET        → 关闭止盈，靠时间推进
# STRANGLE_STOP_LOSS            → 关闭硬止损，用iv_spike替代
# MONTHLY_PROFIT_TARGET         → 关闭月度控制，阈值无意义

# ── 双卖持仓时间边界 ──────────────────────────────────────────
STRANGLE_MIN_HOLD_MIN = 1440    # 最短持仓约1个交易日（避免极短期信号抖动触发TG）
STRANGLE_MAX_HOLD_MIN = 21600   # 最长持仓约15个交易日（兜底强制出场）

# ── IV飙升退出（风险预警层）──────────────────────────────────
# 当前ATM IV / 开仓时ATM IV > 此倍数时主动退出
# 设1.4（相比5.1的1.8更早），让策略在IV重定价初期就出清，而非等价格击穿
IV_SPIKE_MULT = 1.4

# ── TG比率退出（期权定价质量监控）──────────────────────────
# TG = theta日收入(元) / gamma风险成本(元)
# TG≈1.0 → BS均衡，TG>1 → 卖方合算，TG<0.6 → gamma侵蚀超出theta
TG_ENABLED   = True
EXIT_TG_SELL = 0.6

# ── 尾部Put保护 ───────────────────────────────────────────────
# 在M1合约中买入3%虚值Put，作为极端下跌保护
# 改进：M1到期日晚于M0，保护窗口不随双卖到期而断档
TAIL_ENABLED           = True
TAIL_PUT_MONEYNESS     = 0.97   # 目标行权价 = spot × 0.97
TAIL_MONEYNESS_TOL     = 0.02   # 筛选容差：kf在(0.95, 0.99)
TAIL_STRANGLES_PER_PUT = 3      # 每3手双卖配1手保护Put
TAIL_MIN_STRANGLES     = 2      # 最少有2笔双卖才启动保护
TAIL_PROFIT_MULT       = 1.5    # 浮盈超过成本×1.5时止盈（保住保护利润）

# ── Delta对冲 ────────────────────────────────────────────────
# 每N分钟计算组合净Delta，偏离阈值时用单腿期权再平衡
DELTA_HEDGE_ENABLED   = True
DELTA_HEDGE_THRESHOLD = 1.0    # 净Delta超过此值触发对冲
DELTA_HEDGE_TARGET    = 0.2    # 对冲目标：净Delta降至此值以内
DELTA_HEDGE_INTERVAL  = 5      # 每5分钟检查一次（主循环每分钟跑，取模5）
DELTA_HEDGE_MAX_LOTS  = 2      # 单次对冲最大手数
DELTA_HEDGE_EXIT_THR  = 0.25   # 净Delta恢复到此值以内时平仓对冲腿
DELTA_HEDGE_MAX_POS   = 4      # 最多同时保留N个对冲腿，防止堆积

# ── VoV Regime（市场体制分类）────────────────────────────────
# 用"波动率的波动率"（VoV）区分市场体制，调整入场阈值和仓位上限
REGIME_ENABLED      = True
REGIME_WINDOW       = 240    # 计算实现波动率的滚动窗口（分钟，约1交易日）
VOV_WINDOW          = 1200   # 【修正5.1错误】VoV滚动窗口恢复1200分钟（约5交易日）
                              # 5.1中误改为240，导致Regime极不稳定、HIGH体制频繁切换
REGIME_VOV_LOW_PCT  = 33.3
REGIME_VOV_HIGH_PCT = 66.6

REGIME_LOW  = {'sigma_mult': 0.8, 'win_mult': 1.0}   # 低波：降低入场阈值，更积极
REGIME_MID  = {'sigma_mult': 1.0, 'win_mult': 1.0}   # 正常：不调整
REGIME_HIGH = {'sigma_mult': 1.0, 'win_mult': 0.5}   # 高波：缩短信号窗口，提高敏感度

# ── 趋势过滤 ─────────────────────────────────────────────────
# 标的近5日绝对涨跌超过8%时，认为处于单边趋势，禁止新开双卖
# 【修正5.1错误】阈值从5%提高到8%，避免正常震荡行情被误判为趋势导致连续空窗
TREND_FILTER_DAYS  = 5     # 回望交易日数
TREND_FILTER_LIMIT = 0.08  # 触发阈值（绝对值），8%

# ── IV分位过滤 ────────────────────────────────────────────────
# 近月ATM IV低于历史35%分位时，权利金太薄，卖方性价比低，不开仓
IV_PCT_MIN = 35.0


# ══════════════════════════════════════════════════════════════
RUN_TS  = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = BASE_DIR / f'run_{RUN_TS}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'[输出目录] {OUT_DIR}')

SIGMA_COLORS = {2.1: '#2563eb', 2.2: '#16a34a', 2.3: '#dc2626'}

def _out(name: str) -> Path:
    return OUT_DIR / f'{RUN_TS}_{name}'


# ══════════════════════════════════════════════════════════════
#  【第1步】加载数据
# ══════════════════════════════════════════════════════════════
print('[1/8] 加载数据...')

NEED_COLS = [
    'minute', 'delivery_date', 'call_put', 'strike_price',
    'mid_price', 'exp_slot', 'iv',
    'bid1', 'ask1', 'bid1_volume',
    'delta', 'gamma', 'theta_1d',
    'index_close', 'F',
]

files = sorted(glob.glob(str(DATA_DIR / '**/*.parquet'), recursive=True))
if not files:
    raise FileNotFoundError(f'找不到数据文件，检查路径：{DATA_DIR}')

try:
    import pyarrow.parquet as _pq
    sample_cols = set(_pq.read_schema(files[0]).names)
except Exception:
    sample_cols = set(pd.read_parquet(files[0]).columns)

load_cols = [c for c in NEED_COLS if c in sample_cols]
missing   = set(NEED_COLS) - set(load_cols)
if missing:
    print(f'  ⚠ 数据缺列（相关功能将降级）: {missing}')

df = pd.concat([pd.read_parquet(f, columns=load_cols) for f in files], ignore_index=True)
df['minute']        = pd.to_datetime(df['minute'])
df['delivery_date'] = pd.to_datetime(df['delivery_date'])

for col in ['bid1_volume', 'bid1', 'ask1', 'mid_price', 'iv',
            'delta', 'gamma', 'theta_1d', 'index_close', 'F']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df['bid1_volume'] = df['bid1_volume'].fillna(0.0)
df = df[df['exp_slot'].isin([1, 2])].copy()   # 仅保留近月(M0)和次月(M1)
df = df.sort_values('minute').reset_index(drop=True)

# kf = 行权价 / 期货价，衡量虚实程度（=1 为平值）
df['kf'] = df['strike_price'] / df['F']

HAS_DELTA = 'delta'    in df.columns and df['delta'].notna().any()
HAS_GAMMA = 'gamma'    in df.columns and df['gamma'].notna().any()
HAS_THETA = 'theta_1d' in df.columns and df['theta_1d'].notna().any()
HAS_INDEX = 'index_close' in df.columns and df['index_close'].notna().any()

print(f'  {len(df):,}行 | {df["minute"].min():%Y-%m-%d} ~ {df["minute"].max():%Y-%m-%d}')
print(f'  Greeks可用: delta={HAS_DELTA} gamma={HAS_GAMMA} theta={HAS_THETA}')


# ══════════════════════════════════════════════════════════════
#  【第2步】构建 IV Ratio 信号
#
#  iv_ratio = 次月ATM中位IV / 近月ATM中位IV
#  z-score = (iv_ratio - 过去N分钟均值) / 过去N分钟标准差
#
#  信号意义：z越高表示近月IV相对被低估（或权利金更厚），
#  此时卖出近月Strangle的性价比更好。
#
#  注意：使用shift(1)确保信号计算不包含当前分钟（防止前视偏差）。
# ══════════════════════════════════════════════════════════════
print('[2/8] 构建 IV Ratio 信号...')

# 取ATM区间内各分钟的中位IV（减少离群值影响）
atm    = df[df['kf'].between(KS_LO, KS_HI) & df['iv'].notna() & (df['iv'] > 0)].copy()
iv_grp = (atm.groupby(['minute', 'call_put', 'exp_slot'])['iv']
          .median().reset_index().rename(columns={'iv': 'iv_med'}))

iv_m0  = (iv_grp[iv_grp['exp_slot'] == 1][['minute', 'call_put', 'iv_med']]
          .rename(columns={'iv_med': 'iv_m0'}))
iv_m1  = (iv_grp[iv_grp['exp_slot'] == 2][['minute', 'call_put', 'iv_med']]
          .rename(columns={'iv_med': 'iv_m1'}))

sig_df = iv_m0.merge(iv_m1, on=['minute', 'call_put'], how='inner')
sig_df['iv_ratio'] = sig_df['iv_m1'] / sig_df['iv_m0'].replace(0, np.nan)
sig_df = sig_df[sig_df['iv_ratio'].between(0.3, 5.0)].copy()
sig_df = sig_df.sort_values(['call_put', 'minute']).reset_index(drop=True)

# 预计算多个窗口长度的滚动统计（HIGH体制使用缩短50%的窗口）
WIN_MULTS = sorted({1.0, REGIME_HIGH['win_mult']})
for cp in ['C', 'P']:
    mask    = sig_df['call_put'] == cp
    shifted = sig_df.loc[mask, 'iv_ratio'].shift(1)  # shift(1)防止前视偏差
    for wm in WIN_MULTS:
        eff_win = max(int(ROLLING_WIN * wm), 30)
        eff_min = max(int(MIN_PERIODS * wm), 20)
        sig_df.loc[mask, f'rm_{wm}'] = shifted.rolling(eff_win, min_periods=eff_min).mean()
        sig_df.loc[mask, f'rs_{wm}'] = shifted.rolling(eff_win, min_periods=eff_min).std()

    # 近月IV百分位：与自身历史均值比较，=50 表示处于历史中位，<35 表示IV偏低
    sm0 = sig_df.loc[mask, 'iv_m0'].shift(1)
    sig_df.loc[mask, 'pct_iv_m0'] = norm.cdf(
        ((sig_df.loc[mask, 'iv_m0'] - sm0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS//4).mean())
         / sm0.rolling(ROLLING_WIN, min_periods=MIN_PERIODS//4).std().replace(0, np.nan)).values
    ) * 100

sig_df = sig_df.dropna(subset=['rm_1.0']).copy()

# 构建O(1)查找表：(minute, call_put) → signal_dict
signal_lk: dict[tuple, dict] = {}
for row in sig_df.to_dict('records'):
    e = {'iv_m0': row['iv_m0'], 'iv_m1': row['iv_m1'],
         'iv_ratio': row['iv_ratio'], 'pct_iv_m0': row.get('pct_iv_m0', float('nan'))}
    for wm in WIN_MULTS:
        e[f'rm_{wm}'] = row.get(f'rm_{wm}', float('nan'))
        e[f'rs_{wm}'] = row.get(f'rs_{wm}', float('nan'))
    signal_lk[(row['minute'], row['call_put'])] = e

print(f'  信号分钟: C={sum(1 for k in signal_lk if k[1]=="C"):,}  '
      f'P={sum(1 for k in signal_lk if k[1]=="P"):,}')


def _get_z(sig: dict, wm: float) -> float:
    """计算当前分钟iv_ratio相对于滚动窗口的z-score"""
    rm = sig.get(f'rm_{wm}', sig.get('rm_1.0'))
    rs = sig.get(f'rs_{wm}', sig.get('rs_1.0'))
    if rm is None or rs is None or pd.isna(rm) or pd.isna(rs) or rs <= 0:
        return float('nan')
    return (sig['iv_ratio'] - rm) / rs


# ══════════════════════════════════════════════════════════════
#  【第3步】预计算 VoV Regime
#
#  计算步骤：
#    1. 每分钟对数收益率 → 240分钟滚动实现波动率（年化）
#    2. 实现波动率的1200分钟滚动标准差 = VoV（波动率的波动率）
#    3. 根据VoV历史分位数划分 LOW / MID / HIGH 体制
#
#  体制影响：
#    LOW  → 适当放宽入场阈值（sigma_mult=0.8）
#    HIGH → 资金上限减半，使用更短信号窗口（win_mult=0.5）
# ══════════════════════════════════════════════════════════════
print('[3/8] 预计算 VoV Regime...')

regime_lk:  dict[pd.Timestamp, str] = {}
vov_series  = None
vov_low_thr = vov_high_thr = 0.0
idx_ts      = pd.Series(dtype=float)

if REGIME_ENABLED and HAS_INDEX:
    idx_ts = (df[df['exp_slot'] == 1]
              .groupby('minute')['index_close'].first()
              .sort_index())
    idx_ts = idx_ts[idx_ts > 0].dropna()

    log_ret  = np.log(idx_ts / idx_ts.shift(1))
    realized = (log_ret.rolling(REGIME_WINDOW, min_periods=max(10, REGIME_WINDOW // 4))
                .std() * np.sqrt(240))  # 年化：240分钟/交易日

    vov_raw     = realized.rolling(VOV_WINDOW, min_periods=max(10, VOV_WINDOW // 4)).std().dropna()
    vov_shifted = vov_raw.shift(1).dropna()  # shift(1) 避免前视偏差

    vov_low_thr  = float(vov_shifted.quantile(REGIME_VOV_LOW_PCT  / 100))
    vov_high_thr = float(vov_shifted.quantile(REGIME_VOV_HIGH_PCT / 100))

    regime_lk  = {ts: ('LOW' if v <= vov_low_thr else 'HIGH' if v >= vov_high_thr else 'MID')
                  for ts, v in vov_shifted.items()}
    vov_series = vov_shifted
    counts = pd.Series(list(regime_lk.values())).value_counts()
    print(f'  VoV LOW≤{vov_low_thr:.4f}  HIGH≥{vov_high_thr:.4f}  分布:{counts.to_dict()}')


def _get_regime(t: pd.Timestamp) -> str:
    """查询当前分钟的市场体制（未命中则用当日最后一个体制）"""
    return regime_lk.get(t, regime_lk.get(t.normalize(), 'MID'))

def _regime_cfg(t: pd.Timestamp) -> dict:
    return {'LOW': REGIME_LOW, 'MID': REGIME_MID, 'HIGH': REGIME_HIGH}[_get_regime(t)]

def _max_cap(regime: str) -> float:
    """HIGH体制下仓位上限减半，其余体制使用正常上限"""
    return MAX_CAPITAL_DEPLOYED_HIGH if regime == 'HIGH' else MAX_CAPITAL_DEPLOYED


# ══════════════════════════════════════════════════════════════
#  【第4步】趋势过滤预计算
#
#  逻辑：计算每个交易日的近5日绝对涨跌幅，
#        超过8%视为单边趋势，当日禁止新开双卖。
#
#  实现为集合查找（O(1)），避免主循环内重复计算。
#
#  【相比5.1修正】阈值5%→8%，减少正常波动行情被误判为趋势。
# ══════════════════════════════════════════════════════════════
print('[4/8] 预计算趋势过滤...')

trend_block_days: set = set()   # 被过滤的日期集合（精确到自然日）

if not idx_ts.empty:
    daily_close = idx_ts.resample('B').last().dropna()   # 取每个交易日收盘价
    ret_5d      = (daily_close / daily_close.shift(TREND_FILTER_DAYS) - 1).abs()
    trend_block_days = set(ret_5d[ret_5d >= TREND_FILTER_LIMIT].index.normalize())
    print(f'  趋势过滤触发: {len(trend_block_days)}天 / 共{len(daily_close)}个交易日')


def _is_trending(t: pd.Timestamp) -> bool:
    """当前分钟所在交易日是否触发趋势过滤"""
    return t.normalize() in trend_block_days


# ══════════════════════════════════════════════════════════════
#  【第5步】Greeks & 价格查找表
#
#  将全量数据预索引为字典，主循环内O(1)查询，避免反复DataFrame过滤。
#  key = (minute, call_put, strike_price_int, delivery_date)
# ══════════════════════════════════════════════════════════════
print('[5/8] 构建 Greeks 查找表...')

delta_lk: dict[tuple, float] = {}
gamma_lk: dict[tuple, float] = {}
theta_lk: dict[tuple, float] = {}

gc = [c for c in ['delta', 'gamma', 'theta_1d'] if c in df.columns and df[c].notna().any()]
for row in df[['minute', 'call_put', 'strike_price', 'delivery_date'] + gc].itertuples(index=False):
    k = (row.minute, row.call_put, int(row.strike_price), row.delivery_date)
    if HAS_DELTA and hasattr(row, 'delta')    and pd.notna(row.delta):    delta_lk[k] = float(row.delta)
    if HAS_GAMMA and hasattr(row, 'gamma')    and pd.notna(row.gamma):    gamma_lk[k] = float(row.gamma)
    if HAS_THETA and hasattr(row, 'theta_1d') and pd.notna(row.theta_1d): theta_lk[k] = float(row.theta_1d)

print(f'  delta={len(delta_lk):,}  gamma={len(gamma_lk):,}  theta={len(theta_lk):,}')


# ══════════════════════════════════════════════════════════════
#  【第6步】交易日索引 & 强平窗口
# ══════════════════════════════════════════════════════════════
print('[6/8] 构建强平窗口与成交量查找表...')

gb              = df.groupby('minute', sort=True)
all_minutes     = sorted(df['minute'].unique())
all_trade_dates = sorted(df['minute'].dt.normalize().unique())
all_del_dates   = sorted(df['delivery_date'].unique())

# 预计算剩余交易日数：_days_cache[(trade_date, del_date)] = 剩余交易日数
_days_cache: dict[tuple, int] = {}
for dd in all_del_dates:
    dn  = pd.Timestamp(dd.year, dd.month, dd.day)
    idx = bisect_right(all_trade_dates, dn)
    for td in all_trade_dates:
        _days_cache[(td, dn)] = idx - bisect_right(all_trade_dates, td)

# 各到期日的强平开始时间（到期前FORCE_CLOSE_DAYS个交易日的指定时刻）
fc_window_start: dict[pd.Timestamp, pd.Timestamp] = {}
for dd in all_del_dates:
    dn = pd.Timestamp(dd.year, dd.month, dd.day)
    for td in all_trade_dates:
        if _days_cache.get((td, dn), 9999) == FORCE_CLOSE_DAYS:
            fc_window_start[dn] = pd.Timestamp(
                td.year, td.month, td.day, FORCE_CLOSE_HOUR, FORCE_CLOSE_MIN, 0)
            break
print(f'  强平窗口: {len(fc_window_start)}个到期日')

# 前日成交量查找表（用于流动性过滤，key=(trade_date, cp, K_int, del_date)）
m0_df     = df[df['exp_slot'] == 1].copy()
m0_df['t_date'] = m0_df['minute'].dt.normalize()
daily_vol = m0_df.groupby(['t_date', 'call_put', 'strike_price', 'delivery_date'])['bid1_volume'].sum()
prev_vol_lk: dict[tuple, float] = {}
for (cp, K, dd), grp in m0_df.groupby(['call_put', 'strike_price', 'delivery_date']):
    ds = sorted(grp['t_date'].unique())
    for i in range(1, len(ds)):
        prev_vol_lk[(ds[i], cp, int(K), dd)] = float(daily_vol.get((ds[i-1], cp, K, dd), 0.0))


# ══════════════════════════════════════════════════════════════
#  【工具函数】
# ══════════════════════════════════════════════════════════════

def _days_to_expiry(t_date: pd.Timestamp, del_norm: pd.Timestamp) -> int:
    return _days_cache.get((t_date, del_norm), 9999)

def _is_force_close(t: pd.Timestamp, del_norm: pd.Timestamp) -> bool:
    fc = fc_window_start.get(del_norm)
    return fc is not None and t >= fc

def _exec_buy(ms, cp: str, K: int, dd) -> tuple:
    """买入价：ask1穿越，无则用mid_price，均无则返回None"""
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == dd)]
    if rows.empty: return None, 0
    r  = rows.iloc[0]
    px = r['ask1'] if pd.notna(r['ask1']) and r['ask1'] > 0 else None
    if px: return float(px), 0
    mid = r['mid_price'] if pd.notna(r['mid_price']) and r['mid_price'] > 0 else None
    return (float(mid), 0) if mid else (None, 0)

def _exec_sell(ms, cp: str, K: int, dd) -> tuple:
    """卖出价：bid1穿越，无则用mid_price，均无则返回None"""
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == dd)]
    if rows.empty: return None, 0
    r  = rows.iloc[0]
    px = r['bid1'] if pd.notna(r['bid1']) and r['bid1'] > 0 else None
    if px: return float(px), 0
    mid = r['mid_price'] if pd.notna(r['mid_price']) and r['mid_price'] > 0 else None
    return (float(mid), 0) if mid else (None, 0)

def _get_mid(ms, cp: str, K: int, dd) -> float:
    """当前中间价（浮动盈亏估算用）"""
    rows = ms[(ms['call_put'] == cp) & (ms['strike_price'] == K) & (ms['delivery_date'] == dd)]
    if rows.empty: return float('nan')
    r = rows.iloc[0]
    if pd.notna(r['mid_price']) and r['mid_price'] > 0: return float(r['mid_price'])
    b, a = r.get('bid1', np.nan), r.get('ask1', np.nan)
    if pd.notna(b) and pd.notna(a) and b > 0 and a > 0: return (float(b) + float(a)) / 2
    return float('nan')

def _capital_strangle(px_c: float, px_p: float) -> float:
    """双卖每手保证金：(C+P)权利金 × MARGIN_RATIO × 2"""
    return (px_c + px_p) * CONTRACT_MULT * MARGIN_RATIO * 2.0

def _capital_tail(px: float) -> float:
    """买入Put每手成本：全额权利金（无杠杆）"""
    return px * CONTRACT_MULT

def _capital_hedge(px: float) -> float:
    """对冲腿每手成本：全额权利金（简化估算）"""
    return px * CONTRACT_MULT

def _calc_lots(cap_per_lot: float, avail_cash: float) -> int:
    """
    计算可开手数，取以下三项的最小值：
      1. 按总资金比例上限（LOT_CAPITAL_FRACTION）
      2. 按当前可用现金
      3. 单笔手数硬上限（MAX_LOTS_PER_TRADE）
    """
    if cap_per_lot <= 0 or avail_cash <= 0: return 0
    by_frac = max(1, int(INITIAL_CAPITAL * LOT_CAPITAL_FRACTION / cap_per_lot))
    by_cash = int(avail_cash / cap_per_lot)
    return min(by_frac, by_cash, MAX_LOTS_PER_TRADE)

def _tg(t: pd.Timestamp, K_c: int, K_p: int, dm, spot: float, iv_ann: float) -> float:
    """
    TG比率（修正单位版）
    ─────────────────────────────────────────────────
    theta_yuan = |net_theta| × CONTRACT_MULT           [元/日]
    sigma_d    = iv_ann / √252                         [日化波动率]
    gamma_pnl  = 0.5 × |net_gamma| × (sigma_d×S)² × CM [元/日，gamma的期望损耗]
    TG         = theta_yuan / gamma_pnl

    TG ≈ 1.0：BS理论均衡（theta收入恰好覆盖gamma风险）
    TG > 1.0：theta收入超过gamma成本，卖方合算
    TG < 0.6：gamma侵蚀已超出theta，持仓性价比低，触发退出
    """
    if not (HAS_GAMMA and HAS_THETA) or spot <= 0 or iv_ann <= 0:
        return float('nan')
    g_c  = gamma_lk.get((t, 'C', K_c, dm), 0.0)
    g_p  = gamma_lk.get((t, 'P', K_p, dm), 0.0)
    th_c = theta_lk.get((t, 'C', K_c, dm), 0.0)
    th_p = theta_lk.get((t, 'P', K_p, dm), 0.0)
    net_gamma  = g_c + g_p            # 空两腿承担的净gamma（正值）
    net_theta  = -(th_c + th_p)       # theta_1d为负，取负得每日theta收入（正值）
    sd         = iv_ann / np.sqrt(252)
    gamma_pnl  = 0.5 * abs(net_gamma) * (sd * spot) ** 2 * CONTRACT_MULT
    theta_yuan = abs(net_theta) * CONTRACT_MULT
    if gamma_pnl < 1e-8: return float('nan')
    return theta_yuan / gamma_pnl

def _net_delta(t: pd.Timestamp, ps: dict, pt: dict, ph: dict) -> float:
    """
    计算组合净Delta
    ─────────────────────────────────────────────────
    双卖：空Call+Put → 净Delta = (-delta_C - delta_P) × lots
          （ATM时Call delta≈+0.5，Put delta≈-0.5，组合≈0，但偏斜时不为零）
    TailPut：多Put → 净Delta = delta_P × lots（delta_P < 0，贡献负Delta）
    Hedge：买Put(hedge_buy) → 正贡献delta_P；卖Call(hedge_sell) → 负贡献delta_C
    """
    nd = 0.0
    for (K_c, K_p, dm), pos in ps.items():
        nd += (-delta_lk.get((t, 'C', K_c, dm), 0.0)
               -delta_lk.get((t, 'P', K_p, dm), 0.0)) * pos['lots']
    for (K, dm), pos in pt.items():
        nd += delta_lk.get((t, 'P', K, dm), 0.0) * pos['lots']
    for (cp, K, dm), pos in ph.items():
        d  = delta_lk.get((t, cp, K, dm), 0.0)
        nd += (d if pos['direction'] == 'hedge_buy' else -d) * pos['lots']
    return nd


# ── 统一记录生成函数 ──────────────────────────────────────────
# 所有字段必须存在；价格不可得时用开仓价兜底（确保记录完整，不丢失交易）

def _rec_strangle(pos: dict, t: pd.Timestamp, pk: tuple,
                  px_c, px_p, reason: str, sigma: float, regime: str) -> dict:
    """
    双卖平仓记录
    PnL = (开仓价 - 平仓价) × CM × lots × 2腿，扣手续费4腿
    价格兜底：px_c/px_p为None时用开仓价（PnL≈0，仍扣佣金，确保记录存在）
    """
    K_c, K_p, dm = pk
    lots = pos['lots']
    px_c = px_c if px_c is not None else pos['open_px_call']
    px_p = px_p if px_p is not None else pos['open_px_put']

    gross = ((pos['open_px_call'] - px_c) + (pos['open_px_put'] - px_p)) * CONTRACT_MULT * lots
    comm  = COMMISSION_PER_LEG * 4 * lots        # 开仓C+P + 平仓C+P = 4腿
    net   = gross - comm
    op    = pos['open_premium']
    cp_   = (px_c + px_p) * CONTRACT_MULT * lots
    pr    = (op - cp_) / op if op > 0 else float('nan')

    return {
        'open_time':       pos['open_time'],
        'close_time':      t,
        'close_date':      t.normalize(),
        'strat_type':      'strangle',
        'direction':       'strangle_sell',
        'K_call':          K_c,
        'K_put':           K_p,
        'del_m0':          dm.date(),
        'lots':            lots,
        'open_px_call':    round(pos['open_px_call'], 4),
        'open_px_put':     round(pos['open_px_put'],  4),
        'close_px_call':   round(px_c, 4),
        'close_px_put':    round(px_p, 4),
        'open_premium':    round(op,   2),
        'close_premium':   round(cp_,  2),
        'profit_ratio':    round(pr, 4) if not np.isnan(pr) else float('nan'),
        'pnl_gross':       round(gross, 2),
        'commission':      comm,
        'pnl_net':         round(net, 2),
        'close_reason':    reason,
        'hold_minutes':    int((t - pos['open_time']).total_seconds() / 60),
        'entry_sigma':     sigma,
        'regime_at_open':  pos.get('regime_open', 'MID'),
        'regime_at_close': regime,
        'open_tg':         round(pos.get('open_tg',     float('nan')), 4),
        'open_iv_atm':     round(pos.get('open_iv_atm', float('nan')), 4),
        'z_at_open':       round(pos.get('z_open', 0.0), 4),
        'capital_used':    round(pos['capital_used'], 2),
        'month':           str(t.to_period('M')),
    }


def _rec_tail(pos: dict, t: pd.Timestamp, pk: tuple,
              px_cl, reason: str, regime: str) -> dict:
    """
    尾部Put平仓记录
    多Put平仓PnL = (平仓价 - 开仓价) × CM × lots
    止盈时(tail_profit)：px_cl > open_px，PnL为正
    """
    K, dm = pk
    lots  = pos['lots']
    op    = pos['open_px']
    px_cl = px_cl if px_cl is not None else op   # 价格兜底

    gross = (px_cl - op) * CONTRACT_MULT * lots
    comm  = COMMISSION_PER_LEG * 2 * lots         # 开1腿 + 平1腿
    net   = gross - comm
    pr    = (px_cl - op) / op if op > 0 else float('nan')

    return {
        'open_time':       pos['open_time'],
        'close_time':      t,
        'close_date':      t.normalize(),
        'strat_type':      'tail_put',
        'direction':       'tail_long_put',
        'K_call':          0,
        'K_put':           K,
        'del_m0':          dm.date(),
        'lots':            lots,
        'open_px_call':    0.0,
        'open_px_put':     round(op,    4),
        'close_px_call':   0.0,
        'close_px_put':    round(px_cl, 4),
        'open_premium':    round(op * CONTRACT_MULT * lots, 2),
        'close_premium':   round(px_cl * CONTRACT_MULT * lots, 2),
        'profit_ratio':    round(pr, 4) if not np.isnan(pr) else float('nan'),
        'pnl_gross':       round(gross, 2),
        'commission':      comm,
        'pnl_net':         round(net, 2),
        'close_reason':    reason,
        'hold_minutes':    int((t - pos['open_time']).total_seconds() / 60),
        'entry_sigma':     0.0,
        'regime_at_open':  pos.get('regime_open', 'MID'),
        'regime_at_close': regime,
        'open_tg':         float('nan'),
        'open_iv_atm':     float('nan'),
        'z_at_open':       0.0,
        'capital_used':    round(pos['capital_used'], 2),
        'month':           str(t.to_period('M')),
    }


def _rec_hedge(pos: dict, t: pd.Timestamp, pk: tuple,
               px_cl, reason: str, regime: str) -> dict:
    """
    对冲腿平仓记录
    hedge_buy(买Put/Call)：平仓价高于开仓价为正（期权涨价）
    hedge_sell(卖Put/Call)：开仓价高于平仓价为正（期权跌价）
    sign = +1(buy) or -1(sell) 确保方向正确
    """
    cp, K, dm = pk
    lots   = pos['lots']
    op     = pos['open_px']
    px_cl  = px_cl if px_cl is not None else op

    sign  = 1 if pos['direction'] == 'hedge_buy' else -1
    gross = sign * (px_cl - op) * CONTRACT_MULT * lots
    comm  = COMMISSION_PER_LEG * 2 * lots
    net   = gross - comm

    return {
        'open_time':       pos['open_time'],
        'close_time':      t,
        'close_date':      t.normalize(),
        'strat_type':      'hedge',
        'direction':       pos['direction'],
        'K_call':          K if cp == 'C' else 0,
        'K_put':           K if cp == 'P' else 0,
        'del_m0':          dm.date(),
        'lots':            lots,
        'open_px_call':    round(op, 4) if cp == 'C' else 0.0,
        'open_px_put':     round(op, 4) if cp == 'P' else 0.0,
        'close_px_call':   round(px_cl, 4) if cp == 'C' else 0.0,
        'close_px_put':    round(px_cl, 4) if cp == 'P' else 0.0,
        'open_premium':    round(op * CONTRACT_MULT * lots, 2),
        'close_premium':   round(px_cl * CONTRACT_MULT * lots, 2),
        'profit_ratio':    float('nan'),
        'pnl_gross':       round(gross, 2),
        'commission':      comm,
        'pnl_net':         round(net, 2),
        'close_reason':    reason,
        'hold_minutes':    int((t - pos['open_time']).total_seconds() / 60),
        'entry_sigma':     0.0,
        'regime_at_open':  regime,
        'regime_at_close': regime,
        'open_tg':         float('nan'),
        'open_iv_atm':     float('nan'),
        'z_at_open':       0.0,
        'capital_used':    round(pos['capital_used'], 2),
        'month':           str(t.to_period('M')),
    }


# ══════════════════════════════════════════════════════════════
#  【第7步】回测主循环（多σ独立运行）
#
#  每个sigma是完全独立的回测实验，使用相同数据但不同入场阈值。
#  最终选择其中一个sigma的结果作为实盘参考。
# ══════════════════════════════════════════════════════════════
print(f'[7/8] 执行回测，σ列表={ENTRY_SIGMA_LIST}...')

closed_trades: dict[float, list] = {}
daily_pnl_all: dict[float, dict] = {}
daily_cap_all: dict[float, dict] = {}
stats_all:     dict[float, dict] = {}

for sigma in ENTRY_SIGMA_LIST:

    # ── 初始化本sigma状态 ──────────────────────────────────────
    # 仓位字典：key为(K_call, K_put, del_m0) / (K_put, del_m0) / (cp, K, del_m0)
    pos_str:  dict = {}   # 双卖仓位
    pos_tail: dict = {}   # 尾部Put仓位
    pos_hdg:  dict = {}   # Delta对冲腿仓位
    closed:   list = []   # 本sigma所有平仓记录

    daily_pnl: dict = {}  # t_date → 当日实现PnL
    daily_cap: dict = {}  # t_date → 当日末资金占用

    cash     = float(INITIAL_CAPITAL)   # 可用现金
    cap_used = 0.0                       # 已占用资金（保证金 + 权利金）
    hdg_cnt  = 0                         # 对冲检查计数器（每DELTA_HEDGE_INTERVAL分钟触发）

    stats = {
        'str_open': 0, 'tail_open': 0, 'hdg_open': 0,
        'skip_trend': 0, 'skip_iv_pct': 0, 'skip_cap': 0, 'skip_expiry': 0,
        'exit_force_close': 0, 'exit_max_hold': 0,
        'exit_iv_spike': 0,    'exit_tg_deteriorate': 0,
        'exit_tail_profit': 0, 'exit_delta_neutral': 0,
    }

    print(f'\n  ── σ={sigma} 开始 ──')

    for mi, t in enumerate(all_minutes):
        if mi % 10000 == 0:
            print(f'    {t:%Y-%m-%d %H:%M}  str={len(pos_str)} '
                  f'tail={len(pos_tail)} hdg={len(pos_hdg)}  现金={cash/1e4:.0f}万')

        t_date = t.normalize()
        try:
            ms = gb.get_group(t)
        except KeyError:
            continue   # 该分钟无数据（非交易时段）

        regime = _get_regime(t)
        rcfg   = _regime_cfg(t)
        daily_pnl.setdefault(t_date, 0.0)
        min_pnl = 0.0   # 本分钟所有平仓的累计净PnL

        # 当前分钟市场快照
        spot   = (float(ms['index_close'].dropna().iloc[0])
                  if HAS_INDEX and ms['index_close'].notna().any() else 0.0)
        iv_atm = (float(ms[ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]['iv'].median())
                  if ms['kf'].between(KS_LO, KS_HI).any() else 0.0)

        # ══════════════════════════════════════════════════════
        #  A. 双卖出场扫描
        #  每分钟从头扫描所有仓位，按优先级决定是否退出。
        #  使用列表收集，本分钟结束后统一执行，避免迭代中修改字典。
        # ══════════════════════════════════════════════════════
        to_close_str = []   # [(pk, reason)]

        for pk, pos in list(pos_str.items()):
            K_c, K_p, dm = pk
            dn  = pd.Timestamp(dm.year, dm.month, dm.day)
            hm  = (t - pos['open_time']).total_seconds() / 60

            # 优先级1：到期强平（硬性约束，必须退出）
            if _is_force_close(t, dn):
                to_close_str.append((pk, 'force_close')); continue

            # 优先级2：最长持仓（时间兜底，避免永久持仓）
            if hm >= STRANGLE_MAX_HOLD_MIN:
                to_close_str.append((pk, 'max_hold')); continue

            # 优先级3：IV飙升（风险预警，当前ATM IV超出开仓时1.4倍）
            oi = pos.get('open_iv_atm', 0.0)
            if iv_atm > 0 and oi > 0 and iv_atm / oi > IV_SPIKE_MULT:
                to_close_str.append((pk, 'iv_spike')); continue

            # 优先级4：TG恶化（期权定价质量，持仓1日后才检查避免误触）
            if TG_ENABLED and hm >= STRANGLE_MIN_HOLD_MIN and spot > 0 and iv_atm > 0:
                tg = _tg(t, K_c, K_p, dm, spot, iv_atm)
                if not np.isnan(tg) and tg < EXIT_TG_SELL:
                    to_close_str.append((pk, 'tg_deteriorate')); continue

        # 执行双卖平仓（买回两腿）
        for pk, reason in to_close_str:
            pos  = pos_str.pop(pk)
            K_c, K_p, dm = pk
            px_c, _ = _exec_buy(ms, 'C', K_c, dm)
            px_p, _ = _exec_buy(ms, 'P', K_p, dm)
            rec = _rec_strangle(pos, t, pk, px_c, px_p, reason, sigma, regime)
            closed.append(rec)
            cash     += pos['capital_used'] + rec['pnl_net']
            cap_used -= pos['capital_used']
            min_pnl  += rec['pnl_net']
            stats[f'exit_{reason}'] += 1

        # ══════════════════════════════════════════════════════
        #  B. 尾部Put出场扫描
        #  两种退出：到期强平 or 浮盈超过成本150%时止盈
        # ══════════════════════════════════════════════════════
        to_close_tail = []

        for pk, pos in list(pos_tail.items()):
            K, dm = pk
            dn = pd.Timestamp(dm.year, dm.month, dm.day)

            # 到期强平
            if _is_force_close(t, dn):
                to_close_tail.append((pk, 'force_close')); continue

            # 止盈：Put浮盈超过开仓成本的150%（保护奏效，及时兑现）
            mid = _get_mid(ms, 'P', K, dm)
            if not np.isnan(mid) and mid >= pos['open_px'] * TAIL_PROFIT_MULT:
                to_close_tail.append((pk, 'tail_profit')); continue

        for pk, reason in to_close_tail:
            pos  = pos_tail.pop(pk)
            K, dm = pk
            px, _ = _exec_sell(ms, 'P', K, dm)
            rec = _rec_tail(pos, t, pk, px, reason, regime)
            closed.append(rec)
            cash     += pos['capital_used'] + rec['pnl_net']
            cap_used -= pos['capital_used']
            min_pnl  += rec['pnl_net']
            stats[f'exit_{reason}' if reason == 'force_close' else 'exit_tail_profit'] += 1

        # ══════════════════════════════════════════════════════
        #  C. 对冲腿出场（净Delta恢复中性时平仓）
        #  当组合净Delta < DELTA_HEDGE_EXIT_THR，对冲已完成使命，清空对冲腿。
        #  若对冲腿堆积超上限，清掉最老的一个。
        # ══════════════════════════════════════════════════════
        to_close_hdg = []
        nd_now = _net_delta(t, pos_str, pos_tail, pos_hdg)

        if abs(nd_now) < DELTA_HEDGE_EXIT_THR:
            to_close_hdg = list(pos_hdg.keys())   # 净Delta已回归，清空所有对冲腿
        elif len(pos_hdg) > DELTA_HEDGE_MAX_POS:
            oldest = min(pos_hdg, key=lambda p: pos_hdg[p]['open_time'])
            to_close_hdg = [oldest]                # 超上限，清掉最老的

        for pk in to_close_hdg:
            pos  = pos_hdg.pop(pk)
            cp, K, dm = pk
            # hedge_buy用卖出平仓；hedge_sell用买入平仓
            px, _ = (_exec_sell(ms, cp, K, dm) if pos['direction'] == 'hedge_buy'
                     else _exec_buy(ms, cp, K, dm))
            rec = _rec_hedge(pos, t, pk, px, 'delta_neutral', regime)
            closed.append(rec)
            cash     += pos['capital_used'] + rec['pnl_net']
            cap_used -= pos['capital_used']
            min_pnl  += rec['pnl_net']
            stats['exit_delta_neutral'] += 1

        # ══════════════════════════════════════════════════════
        #  D. Delta对冲（每DELTA_HEDGE_INTERVAL分钟检查一次）
        #  若净Delta偏离阈值，买入Put（降正Delta）或卖出Call（降负Delta）
        # ══════════════════════════════════════════════════════
        hdg_cnt += 1
        if (DELTA_HEDGE_ENABLED and HAS_DELTA
                and hdg_cnt % DELTA_HEDGE_INTERVAL == 0
                and len(pos_hdg) < DELTA_HEDGE_MAX_POS):

            nd = _net_delta(t, pos_str, pos_tail, pos_hdg)

            if abs(nd) > DELTA_HEDGE_THRESHOLD:
                # 净Delta > 0（偏多）→ 买Put降Delta；净Delta < 0（偏空）→ 卖Call升Delta
                need_buy = (nd > 0)
                h_cp     = 'P' if need_buy else 'C'

                # 从ATM附近选最近的行权价作为对冲工具
                cands = ms[(ms['exp_slot'] == 1) & (ms['call_put'] == h_cp)
                           & ms['kf'].between(KS_LO, KS_HI) & ms['iv'].notna()]
                if not cands.empty:
                    h_row   = cands.sort_values('kf', key=lambda x: abs(x - 1.0)).iloc[0]
                    h_K     = int(h_row['strike_price'])
                    h_dm    = h_row['delivery_date']
                    h_pk    = (h_cp, h_K, h_dm)
                    h_delta = abs(delta_lk.get((t, h_cp, h_K, h_dm), 0.5))
                    h_lots  = max(1, min(DELTA_HEDGE_MAX_LOTS,
                                        int(abs(nd) / max(h_delta, 0.1))))

                    h_px, _ = (_exec_buy(ms, h_cp, h_K, h_dm)  if need_buy
                               else _exec_sell(ms, h_cp, h_K, h_dm))
                    h_dir   = 'hedge_buy' if need_buy else 'hedge_sell'

                    if h_px and h_px > 0 and h_pk not in pos_hdg:
                        h_cap = _capital_hedge(h_px) * h_lots
                        if cash >= h_cap:
                            pos_hdg[h_pk] = {
                                'open_time': t, 'direction': h_dir,
                                'open_px':   h_px, 'lots': h_lots,
                                'capital_used': h_cap,
                            }
                            cash     -= h_cap
                            cap_used += h_cap
                            stats['hdg_open'] += 1

        # ══════════════════════════════════════════════════════
        #  E. 记录当日P&L和资金占用
        # ══════════════════════════════════════════════════════
        daily_pnl[t_date] = daily_pnl.get(t_date, 0.0) + min_pnl
        daily_cap[t_date] = cap_used

        # ══════════════════════════════════════════════════════
        #  F. 开仓过滤层（按顺序检查，任一不满足则跳过本分钟开仓）
        # ══════════════════════════════════════════════════════

        # F1. 趋势过滤：今日近5日涨跌超8%，单边行情中gamma风险过大
        if _is_trending(t):
            stats['skip_trend'] += 1
            continue

        # F2. IV Ratio 信号：C和P均需存在，平均z-score达到阈值
        sig_c = signal_lk.get((t, 'C'))
        sig_p = signal_lk.get((t, 'P'))
        if not (sig_c or sig_p):
            continue

        eff_wm  = rcfg['win_mult']
        eff_sig = sigma * rcfg['sigma_mult']

        z_c = _get_z(sig_c, eff_wm) if sig_c else float('nan')
        z_p = _get_z(sig_p, eff_wm) if sig_p else float('nan')
        zs  = [v for v in [z_c, z_p] if not np.isnan(v)]
        if not zs or float(np.mean(zs)) < eff_sig:
            continue
        z_avg = float(np.mean(zs))

        # F3. IV分位过滤：近月ATM IV低于历史35%分位，权利金太薄不开仓
        pcts = [sig_c.get('pct_iv_m0', float('nan')) if sig_c else float('nan'),
                sig_p.get('pct_iv_m0', float('nan')) if sig_p else float('nan')]
        pct_valid = [v for v in pcts if not np.isnan(v)]
        if pct_valid and float(np.mean(pct_valid)) < IV_PCT_MIN:
            stats['skip_iv_pct'] += 1
            continue

        # ══════════════════════════════════════════════════════
        #  G. 行权价选择（微OTM）
        #  Call目标kf≈1.03，Put目标kf≈0.97，各自独立筛选最近的行权价
        #  若微OTM范围无行权价（流动性差），退化到ATM范围
        # ══════════════════════════════════════════════════════
        ms_c = ms[(ms['exp_slot'] == 1) & (ms['call_put'] == 'C')
                  & ms['kf'].between(CALL_KF_TARGET - KF_TOL, CALL_KF_TARGET + KF_TOL)
                  & ms['iv'].notna() & (ms['iv'] > 0)]
        ms_p = ms[(ms['exp_slot'] == 1) & (ms['call_put'] == 'P')
                  & ms['kf'].between(PUT_KF_TARGET - KF_TOL, PUT_KF_TARGET + KF_TOL)
                  & ms['iv'].notna() & (ms['iv'] > 0)]

        if ms_c.empty:   # 退化到ATM
            ms_c = ms[(ms['exp_slot']==1)&(ms['call_put']=='C')
                      &ms['kf'].between(KS_LO,KS_HI)&ms['iv'].notna()]
        if ms_p.empty:
            ms_p = ms[(ms['exp_slot']==1)&(ms['call_put']=='P')
                      &ms['kf'].between(KS_LO,KS_HI)&ms['iv'].notna()]
        if ms_c.empty or ms_p.empty:
            continue

        best_c = ms_c.sort_values('kf', key=lambda x: abs(x - CALL_KF_TARGET)).iloc[0]
        best_p = ms_p.sort_values('kf', key=lambda x: abs(x - PUT_KF_TARGET)).iloc[0]
        K_c    = int(best_c['strike_price'])
        K_p    = int(best_p['strike_price'])

        # 取最近的近月到期日
        del_m0      = sorted(ms_c['delivery_date'].unique())[0]
        del_m0_norm = pd.Timestamp(del_m0.year, del_m0.month, del_m0.day)

        # 到期日约束
        if _days_to_expiry(t_date, del_m0_norm) < NO_OPEN_DAYS: continue
        if _is_force_close(t, del_m0_norm): continue

        # 流动性约束（C和P均需满足前日成交量门槛）
        if (prev_vol_lk.get((t_date, 'C', K_c, del_m0), 0) < MIN_VOLUME_M0 or
            prev_vol_lk.get((t_date, 'P', K_p, del_m0), 0) < MIN_VOLUME_M0):
            continue

        # 同一到期日仓位分散约束（最多2笔）
        exp_cnt = sum(1 for (kc, kp, dm) in pos_str if dm == del_m0)
        if exp_cnt >= MAX_STRANGLE_PER_EXPIRY:
            stats['skip_expiry'] += 1
            continue

        # 防止重复开仓（相同行权价+到期日）
        pk = (K_c, K_p, del_m0)
        if pk in pos_str:
            continue

        # ══════════════════════════════════════════════════════
        #  H. 执行开仓（卖Call + 卖Put）
        # ══════════════════════════════════════════════════════
        px_sc, _ = _exec_sell(ms, 'C', K_c, del_m0)
        px_sp, _ = _exec_sell(ms, 'P', K_p, del_m0)
        if px_sc is None or px_sp is None:
            continue   # 无法获得执行价，跳过

        cap_lot  = _capital_strangle(px_sc, px_sp)
        lots     = _calc_lots(cap_lot, cash)
        cap_need = cap_lot * lots

        # 资金上限约束（HIGH体制减半）
        if cap_used + cap_need > _max_cap(regime) or cash < cap_need:
            stats['skip_cap'] += 1
            continue

        open_prem = (px_sc + px_sp) * CONTRACT_MULT * lots
        open_tg   = _tg(t, K_c, K_p, del_m0, spot, iv_atm)

        pos_str[pk] = {
            'open_time':    t,
            'lots':         lots,
            'open_px_call': px_sc,
            'open_px_put':  px_sp,
            'open_premium': open_prem,
            'z_open':       z_avg,
            'regime_open':  regime,
            'open_tg':      open_tg,
            'open_iv_atm':  iv_atm,   # 记录开仓时ATM IV，用于iv_spike计算
            'capital_used': cap_need,
        }
        cash     -= cap_need
        cap_used += cap_need
        stats['str_open'] += 1

        # ══════════════════════════════════════════════════════
        #  I. 尾部Put管理（M1到期，3%虚值）
        #  双卖仓位达到最低数量后，配置OTM Put保护极端下跌。
        #  使用M1合约：保护窗口不随M0到期而断档。
        # ══════════════════════════════════════════════════════
        if TAIL_ENABLED and len(pos_str) >= TAIL_MIN_STRANGLES:
            needed = max(1, len(pos_str) // TAIL_STRANGLES_PER_PUT)

            if len(pos_tail) < needed and spot > 0:
                lo_mn, hi_mn = TAIL_PUT_MONEYNESS - TAIL_MONEYNESS_TOL, TAIL_PUT_MONEYNESS + TAIL_MONEYNESS_TOL

                # 从M1（exp_slot=2）选Put，确保到期日晚于当前M0双卖
                tail_cands = ms[(ms['exp_slot'] == 2) & (ms['call_put'] == 'P')
                                & ms['kf'].between(lo_mn, hi_mn)
                                & ms['iv'].notna() & (ms['iv'] > 0)].copy()

                if not tail_cands.empty:
                    tail_cands['dist'] = (tail_cands['strike_price'] - spot * TAIL_PUT_MONEYNESS).abs()
                    t_row = tail_cands.sort_values('dist').iloc[0]
                    t_K   = int(t_row['strike_price'])
                    t_dm  = t_row['delivery_date']
                    t_dn  = pd.Timestamp(t_dm.year, t_dm.month, t_dm.day)
                    t_pk  = (t_K, t_dm)

                    if (t_pk not in pos_tail
                            and _days_to_expiry(t_date, t_dn) >= NO_OPEN_DAYS
                            and not _is_force_close(t, t_dn)):
                        t_px, _ = _exec_buy(ms, 'P', t_K, t_dm)
                        if t_px and t_px > 0:
                            t_cap = _capital_tail(t_px)
                            if cash >= t_cap:
                                pos_tail[t_pk] = {
                                    'open_time':    t,
                                    'lots':         1,
                                    'open_px':      t_px,
                                    'capital_used': t_cap,
                                    'regime_open':  regime,
                                }
                                cash     -= t_cap
                                cap_used += t_cap
                                stats['tail_open'] += 1

    # ── 期末强平所有剩余持仓 ──────────────────────────────────
    # 用最后一分钟的价格强制平仓，确保所有持仓都有记录
    if all_minutes:
        t_last = all_minutes[-1]
        try:
            ms_last = gb.get_group(t_last)
        except KeyError:
            ms_last = None

        if ms_last is not None:
            for pk, pos in list(pos_str.items()):
                K_c, K_p, dm = pk
                px_c, _ = _exec_buy(ms_last, 'C', K_c, dm)
                px_p, _ = _exec_buy(ms_last, 'P', K_p, dm)
                closed.append(_rec_strangle(pos, t_last, pk, px_c, px_p,
                                            'end_of_data', sigma, 'MID'))
            for pk, pos in list(pos_tail.items()):
                K, dm = pk
                px, _ = _exec_sell(ms_last, 'P', K, dm)
                closed.append(_rec_tail(pos, t_last, pk, px, 'end_of_data', 'MID'))
            for pk, pos in list(pos_hdg.items()):
                cp, K, dm = pk
                px, _ = (_exec_sell(ms_last, cp, K, dm) if pos['direction'] == 'hedge_buy'
                         else _exec_buy(ms_last, cp, K, dm))
                closed.append(_rec_hedge(pos, t_last, pk, px, 'end_of_data', 'MID'))

    # 保存结果
    closed_trades[sigma] = closed
    daily_pnl_all[sigma] = daily_pnl
    daily_cap_all[sigma] = daily_cap
    stats_all[sigma]     = stats

    total_net = sum(r['pnl_net'] for r in closed)
    print(f'  σ={sigma} 完成：{len(closed)}条记录  净利={total_net:+,.0f}')
    print(f'    开仓 str={stats["str_open"]} tail={stats["tail_open"]} hdg={stats["hdg_open"]}')
    print(f'    退出 force={stats["exit_force_close"]} maxhold={stats["exit_max_hold"]} '
          f'ivspike={stats["exit_iv_spike"]} tg={stats["exit_tg_deteriorate"]} '
          f'tailprofit={stats["exit_tail_profit"]} deltaneutral={stats["exit_delta_neutral"]}')
    print(f'    跳过 trend={stats["skip_trend"]} ivpct={stats["skip_iv_pct"]} '
          f'cap={stats["skip_cap"]} expiry={stats["skip_expiry"]}')


# ══════════════════════════════════════════════════════════════
#  【第8步】整理输出
# ══════════════════════════════════════════════════════════════
print('\n[8/8] 整理结果与输出...')

all_trades_dfs: dict = {}
all_pnl_ts:     dict = {}
all_cap_ts:     dict = {}
summary_rows:   list = []

for sigma in ENTRY_SIGMA_LIST:
    if not closed_trades.get(sigma):
        continue

    df_t = pd.DataFrame(closed_trades[sigma])
    df_t['open_time']  = pd.to_datetime(df_t['open_time'])
    df_t['close_time'] = pd.to_datetime(df_t['close_time'])
    df_t = df_t.sort_values('close_time').reset_index(drop=True)
    all_trades_dfs[sigma] = df_t

    # 日度P&L时间序列
    pnl_ts = pd.Series(daily_pnl_all[sigma], dtype=float).sort_index()
    cap_ts = pd.Series(daily_cap_all[sigma], dtype=float).sort_index()

    cum_pnl  = pnl_ts.cumsum()
    roll_max = cum_pnl.cummax()
    drawdown = cum_pnl - roll_max

    total_pnl = df_t['pnl_net'].sum()
    n_days    = max((df_t['close_time'].max() - df_t['open_time'].min()).days, 1)
    ann_ret   = total_pnl / INITIAL_CAPITAL / n_days * 365
    sharpe    = (pnl_ts.mean() / pnl_ts.std() * np.sqrt(252)) if pnl_ts.std() > 0 else 0.0
    win_rate  = (df_t['pnl_net'] > 0).mean()

    # 按策略类型汇总
    by_type = df_t.groupby('strat_type')['pnl_net'].agg(['sum', 'count', 'mean'])
    def _bt(s): return by_type.loc[s, 'sum'] if s in by_type.index else 0

    # 按出场原因汇总（仅双卖）
    str_df   = df_t[df_t['strat_type'] == 'strangle']
    by_rsn   = str_df.groupby('close_reason')['pnl_net'].agg(['sum', 'count', 'mean'])

    summary_rows.append({
        'sigma':       sigma,
        'n_records':   len(df_t),
        'str_trades':  len(str_df),
        'total_pnl':   round(total_pnl, 0),
        'win_rate':    round(win_rate, 4),
        'sharpe':      round(sharpe, 3),
        'ann_ret_pct': round(ann_ret * 100, 2),
        'max_dd':      round(drawdown.min(), 0),
        'str_pnl':     round(_bt('strangle'), 0),
        'tail_pnl':    round(_bt('tail_put'), 0),
        'hdg_pnl':     round(_bt('hedge'), 0),
    })

    all_pnl_ts[sigma] = (pnl_ts, cum_pnl, drawdown)
    all_cap_ts[sigma] = cap_ts

    # 输出各sigma交易记录
    df_t.to_csv(_out(f'trades_sigma{sigma}.csv'), index=False, encoding='utf-8-sig')
    print(f'  σ={sigma}: 净利={total_pnl:+,.0f}  胜率={win_rate:.1%}  '
          f'年化={ann_ret*100:.1f}%  Sharpe={sharpe:.3f}  最大回撤={drawdown.min():,.0f}')
    print(f'    双卖={_bt("strangle"):+,.0f}  TailPut={_bt("tail_put"):+,.0f}  '
          f'Hedge={_bt("hedge"):+,.0f}')

# 合并所有sigma记录
if all_trades_dfs:
    all_df = pd.concat(all_trades_dfs.values())
    all_df.to_csv(_out('trades_all.csv'), index=False, encoding='utf-8-sig')

# 汇总表
if summary_rows:
    pd.DataFrame(summary_rows).to_csv(_out('summary.csv'), index=False, encoding='utf-8-sig')

# ── 图表输出 ──────────────────────────────────────────────────
C_G, C_R, C_D = '#16a34a', '#dc2626', '#111827'

n_panels = 4 + (1 if vov_series is not None else 0)
fig, axes = plt.subplots(n_panels, 1, figsize=(16, 4 + n_panels * 3),
                         facecolor='#f8f9fa', sharex=True)
fig.suptitle(f'Backtest 5.1.1 | 微OTM Strangle + Delta对冲 + 3%虚值TailPut | {RUN_TS}',
             fontsize=10, fontweight='bold', y=1.01)

# (a) 累积净值曲线
ax = axes[0]; ax.set_facecolor('#fdfdfd')
for sigma, clr in SIGMA_COLORS.items():
    if sigma in all_pnl_ts:
        _, cum, _ = all_pnl_ts[sigma]
        ax.plot(cum.index, cum.values / 1e4, lw=1.8, color=clr, label=f'σ={sigma}')
ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
ax.set_ylabel('累积盈亏（万元）'); ax.legend(fontsize=9)
ax.set_title('(a) 累积净值', fontsize=9); ax.grid(True, alpha=0.2, ls='--')

# (b) 回撤（参考sigma=2.1）
ref_s = ENTRY_SIGMA_LIST[0]
ax = axes[1]; ax.set_facecolor('#fdfdfd')
if ref_s in all_pnl_ts:
    _, _, dd = all_pnl_ts[ref_s]
    ax.fill_between(dd.index, dd.values / 1e4, 0, color=C_R, alpha=0.35)
    ax.plot(dd.index, dd.values / 1e4, color=C_R, lw=0.8)
ax.set_ylabel('回撤（万元）'); ax.set_title(f'(b) 回撤（σ={ref_s}）', fontsize=9)
ax.grid(True, alpha=0.2, ls='--')

# (c) 月度P&L柱状图
ax = axes[2]; ax.set_facecolor('#fdfdfd')
if ref_s in all_pnl_ts:
    mo = all_pnl_ts[ref_s][0].resample('ME').sum()
    ax.bar(mo.index, mo.values / 1e4,
           color=[C_G if v >= 0 else C_R for v in mo.values], alpha=0.7, width=20)
    ax.axhline(0, color='black', lw=0.8, ls='--')
ax.set_ylabel('月度P&L（万元）'); ax.set_title('(c) 月度P&L', fontsize=9)
ax.grid(True, alpha=0.2, ls='--')

# (d) 资金占用
ax = axes[3]; ax.set_facecolor('#fdfdfd')
if ref_s in all_cap_ts:
    cap = all_cap_ts[ref_s]
    ax.fill_between(cap.index, cap.values / 1e4, 0, color='#2563eb', alpha=0.25)
    ax.plot(cap.index, cap.values / 1e4, color='#2563eb', lw=1.0)
    ax.axhline(MAX_CAPITAL_DEPLOYED / 1e4, color='red', lw=0.8, ls=':', label='正常上限')
    ax.axhline(MAX_CAPITAL_DEPLOYED_HIGH / 1e4, color='orange', lw=0.8, ls=':', label='HIGH上限')
    ax.legend(fontsize=8)
ax.set_ylabel('占用资金（万元）'); ax.set_title('(d) 资金占用', fontsize=9)
ax.grid(True, alpha=0.2, ls='--')

# (e) VoV体制（可选）
if vov_series is not None and n_panels > 4:
    ax = axes[4]; ax.set_facecolor('#fdfdfd')
    ax.plot(vov_series.index, vov_series.values, color='#7c3aed', lw=0.8, alpha=0.7)
    ax.axhline(vov_low_thr, color=C_G, lw=1.0, ls='--', alpha=0.8, label=f'LOW≤{vov_low_thr:.4f}')
    ax.axhline(vov_high_thr, color=C_R, lw=1.0, ls='--', alpha=0.8, label=f'HIGH≥{vov_high_thr:.4f}')
    ax.set_ylabel('VoV'); ax.legend(fontsize=8)
    ax.set_title('(e) VoV Regime', fontsize=9); ax.grid(True, alpha=0.2, ls='--')

for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.tick_params(axis='x', rotation=30)

plt.tight_layout()
fig.savefig(_out('pnl_overview.png'), bbox_inches='tight', dpi=150)
plt.close(fig)

# 各sigma详细分析图
for sigma in ENTRY_SIGMA_LIST:
    if sigma not in all_trades_dfs:
        continue
    df_t = all_trades_dfs[sigma]
    _, cum_pnl, drawdown = all_pnl_ts[sigma]
    r    = next((x for x in summary_rows if x['sigma'] == sigma), {})
    clr  = SIGMA_COLORS.get(sigma, 'gray')
    str_df = df_t[df_t['strat_type'] == 'strangle']

    fig2 = plt.figure(figsize=(20, 14)); fig2.patch.set_facecolor('#f8f9fa')
    gs   = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.45, wspace=0.35,
                             left=0.06, right=0.97, top=0.92, bottom=0.07)

    # 净值曲线
    ax1 = fig2.add_subplot(gs[0, :]); ax1.set_facecolor('#fdfdfd')
    df_t['cum_pnl']  = df_t['pnl_net'].cumsum()
    df_t['trade_no'] = range(1, len(df_t) + 1)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] >= 0, alpha=0.15, color=C_G)
    ax1.fill_between(df_t['trade_no'], df_t['cum_pnl'], 0,
                     where=df_t['cum_pnl'] < 0, alpha=0.15, color=C_R)
    ax1.plot(df_t['trade_no'], df_t['cum_pnl'], color=C_D, lw=1.8)
    type_clr = {'strangle': '#2563eb', 'tail_put': '#16a34a', 'hedge': '#f59e0b'}
    rsn_mk   = {'force_close': '^', 'max_hold': 'v', 'iv_spike': 'D',
                 'tg_deteriorate': 's', 'tail_profit': 'o', 'delta_neutral': 'p',
                 'end_of_data': 'x'}
    for _, row in df_t.iterrows():
        ax1.scatter(row['trade_no'], row['cum_pnl'],
                    color=C_G if row['pnl_net'] > 0 else C_R,
                    marker=rsn_mk.get(row['close_reason'], 'o'),
                    edgecolors=type_clr.get(row['strat_type'], 'gray'),
                    s=16, zorder=6, alpha=0.6, linewidths=0.6)
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
    ax1.set_title(
        f'5.1.1 σ={sigma} | 净利={r.get("total_pnl",0):+,.0f}  '
        f'胜率={r.get("win_rate",0):.1%}  年化={r.get("ann_ret_pct",0):.1f}%  '
        f'Sharpe={r.get("sharpe",0):.3f}  最大回撤={r.get("max_dd",0):,.0f}\n'
        f'双卖={r.get("str_pnl",0):+,.0f}  TailPut={r.get("tail_pnl",0):+,.0f}  '
        f'Hedge={r.get("hdg_pnl",0):+,.0f}',
        fontsize=8, fontweight='bold')
    ax1.set_xlabel('记录序号'); ax1.set_ylabel('累积盈亏（元）')
    ax1.legend(handles=[mpatches.Patch(color=c, alpha=0.7, label=l)
                        for l, c in [('双卖','#2563eb'),('TailPut','#16a34a'),('Hedge','#f59e0b')]],
               fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.2, ls='--')

    # 持仓时间分布
    ax2 = fig2.add_subplot(gs[1, 0]); ax2.set_facecolor('#fdfdfd')
    if not str_df.empty:
        ax2.hist(str_df['hold_minutes'].clip(upper=25000), bins=35, color=clr, alpha=0.7, edgecolor='white')
    ax2.set_title('双卖持仓时间分布', fontsize=9); ax2.set_xlabel('分钟')
    ax2.grid(True, alpha=0.2, ls='--')

    # 单笔P&L分布
    ax3 = fig2.add_subplot(gs[1, 1]); ax3.set_facecolor('#fdfdfd')
    if not str_df.empty:
        ax3.hist(str_df['pnl_net'], bins=35, color=clr, alpha=0.7, edgecolor='white')
    ax3.axvline(0, color='black', lw=1.2, ls='--')
    ax3.set_title('双卖单笔净P&L分布', fontsize=9); ax3.set_xlabel('元')
    ax3.grid(True, alpha=0.2, ls='--')

    # 出场原因 × 平均P&L
    ax4 = fig2.add_subplot(gs[1, 2]); ax4.set_facecolor('#fdfdfd')
    if not str_df.empty:
        rp  = str_df.groupby('close_reason')['pnl_net'].mean().sort_values()
        rc  = str_df['close_reason'].value_counts()
        ax4.barh(range(len(rp)), rp.values / 1e4,
                 color=[C_G if v >= 0 else C_R for v in rp.values], alpha=0.7)
        ax4.set_yticks(range(len(rp)))
        ax4.set_yticklabels([f'{k}(n={rc.get(k,0)})' for k in rp.index], fontsize=8)
        ax4.axvline(0, color='black', lw=1.0, ls='--')
    ax4.set_title('出场原因 × 均盈（万元）', fontsize=9)
    ax4.grid(True, alpha=0.2, ls='--')

    plt.suptitle(f'Backtest 5.1.1  σ={sigma}  {all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}',
                 fontsize=10, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig2.savefig(_out(f'analysis_sigma{sigma}.png'), bbox_inches='tight', dpi=150)
    plt.close(fig2)

print(f'\n[完成] 结果输出至：{OUT_DIR}')
print('\n=== 汇总 ===')
for r in summary_rows:
    print(f"  σ={r['sigma']}: 净利={r['total_pnl']:+,.0f}  年化={r['ann_ret_pct']:.1f}%  "
          f"Sharpe={r['sharpe']:.3f}  回撤={r['max_dd']:,.0f}  "
          f"双卖={r['str_pnl']:+,.0f}  TailPut={r['tail_pnl']:+,.0f}  Hedge={r['hdg_pnl']:+,.0f}")