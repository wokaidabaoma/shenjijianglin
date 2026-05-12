#!/usr/bin/env python3
"""
MO 期权 Tick 数据 — 成交量 Top10 Call/Put 价差分析
扫描 MO_Tick_Data/ 目录下所有 parquet 文件，统计：
  1. 各合约代码的实际成交活跃度（lastPrice 变动次数作为成交笔数代理）
  2. 分 Call / Put 选出成交量最大 Top10
  3. 对这 20 张期权计算实际买卖价差分布（bid-ask spread）
  4. 输出策略假设建议
"""

import glob
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── 配置 ──────────────────────────────────────────────────────────────
TICK_DIR   = Path(__file__).parent / "MO_Tick_Data"
TOP_N      = 10          # 每边各取 Top N
TICK_SIZE  = 0.2         # MO 最小变动价位
CONTRACT_MULT = 100      # 每手乘数

# 若要限制扫描范围，设置日期过滤（None = 全部）
# 例如只看最近 3 个月：DATE_FROM = "2025-12-01"
DATE_FROM  = None        # "2025-12-01"
DATE_TO    = None        # None 表示全部

# ─────────────────────────────────────────────────────────────────────

def parse_code(code: str):
    """从 securityCode 解析 call_put 和 strike"""
    m = re.match(r"MO\d{4}-([CP])-(\d+)", code)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


def process_one_file(fpath: Path) -> pd.DataFrame:
    """
    读取单个快照 parquet，返回每个合约的：
      - trade_count  : lastPrice 发生变动的次数（成交笔数代理）
      - tick_count   : 快照总条数（行情活跃度）
      - spread_abs   : 各 tick 的 (ask - bid) 绝对价差列表
      - spread_rel   : 各 tick 的 (ask - bid) / mid  相对价差列表
      - mid_list     : 对应的 mid price（用于后续统计）
    """
    df = pd.read_parquet(fpath)
    df["bid"]  = pd.to_numeric(df["bidPrice1"],  errors="coerce")
    df["ask"]  = pd.to_numeric(df["offerPrice1"], errors="coerce")
    df["last"] = pd.to_numeric(df["lastPrice"],   errors="coerce")
    df["mid"]  = (df["bid"] + df["ask"]) / 2.0

    # 只保留 bid < ask 且均 > 0 的有效行
    valid = df[(df["bid"] > 0) & (df["ask"] > df["bid"]) & (df["mid"] > 0)].copy()

    # 计算价差
    valid["spread_abs"] = valid["ask"] - valid["bid"]
    valid["spread_rel"] = valid["spread_abs"] / valid["mid"]

    # lastPrice 变动次数 = 成交代理
    df_sorted = df.sort_values(["securityCode", "origTime"])
    df_sorted["lp_changed"] = df_sorted.groupby("securityCode")["last"].diff().ne(0)
    trade_counts = df_sorted[df_sorted["lp_changed"]].groupby("securityCode").size().rename("trade_count")

    # 每个合约的快照总条数
    tick_counts = df.groupby("securityCode").size().rename("tick_count")

    # 按合约聚合价差统计（保留列表用于后续分位数）
    agg = valid.groupby("securityCode").agg(
        spread_abs_mean=("spread_abs", "mean"),
        spread_abs_p25 =("spread_abs", lambda x: x.quantile(0.25)),
        spread_abs_p50 =("spread_abs", "median"),
        spread_abs_p75 =("spread_abs", lambda x: x.quantile(0.75)),
        spread_rel_mean=("spread_rel", "mean"),
        spread_rel_p50 =("spread_rel", "median"),
        mid_mean       =("mid",  "mean"),
        n_valid_ticks  =("spread_abs", "count"),
    )

    result = agg.join(trade_counts, how="left").join(tick_counts, how="left")
    result["trade_count"] = result["trade_count"].fillna(0).astype(int)
    result["file_date"]   = fpath.stem.replace("MOSnapshot_", "")
    return result.reset_index()


# ── 主流程 ────────────────────────────────────────────────────────────
all_files = sorted(TICK_DIR.glob("MOSnapshot_*.parquet"))

# 日期过滤
if DATE_FROM or DATE_TO:
    def extract_date(p):
        return p.stem.replace("MOSnapshot_", "").replace(".", "-")
    if DATE_FROM:
        all_files = [f for f in all_files if extract_date(f) >= DATE_FROM]
    if DATE_TO:
        all_files = [f for f in all_files if extract_date(f) <= DATE_TO]

print(f"共扫描 {len(all_files)} 个 tick 文件...")
print(f"日期范围：{all_files[0].stem} → {all_files[-1].stem}")

chunks = []
for i, fp in enumerate(all_files, 1):
    if i % 20 == 0 or i == 1 or i == len(all_files):
        print(f"  [{i}/{len(all_files)}] {fp.name}")
    try:
        chunks.append(process_one_file(fp))
    except Exception as e:
        print(f"  ⚠️  跳过 {fp.name}: {e}")

raw = pd.concat(chunks, ignore_index=True)

# 解析期权类型 & 行权价
raw[["call_put", "strike"]] = raw["securityCode"].apply(
    lambda x: pd.Series(parse_code(x))
)
raw = raw.dropna(subset=["call_put"])

print(f"\n原始记录数：{len(raw):,}（合约×日期）")

# ── 按合约汇总（跨所有日期）─────────────────────────────────────────
agg_total = (
    raw.groupby(["securityCode", "call_put", "strike"])
    .agg(
        total_trade_count =("trade_count",      "sum"),
        total_tick_count  =("tick_count",       "sum"),
        n_valid_ticks     =("n_valid_ticks",    "sum"),
        n_days            =("file_date",        "nunique"),
        # 价差：用加权平均（权重 = 有效 tick 数）
        spread_abs_mean   =("spread_abs_mean",  "mean"),
        spread_abs_p25    =("spread_abs_p25",   "mean"),
        spread_abs_p50    =("spread_abs_p50",   "mean"),
        spread_abs_p75    =("spread_abs_p75",   "mean"),
        spread_rel_mean   =("spread_rel_mean",  "mean"),
        spread_rel_p50    =("spread_rel_p50",   "mean"),
        mid_mean          =("mid_mean",         "mean"),
    )
    .reset_index()
)

# 换算：绝对价差 → tick 数
agg_total["spread_ticks_mean"] = agg_total["spread_abs_mean"] / TICK_SIZE
agg_total["spread_ticks_p50"]  = agg_total["spread_abs_p50"]  / TICK_SIZE
agg_total["spread_ticks_p75"]  = agg_total["spread_abs_p75"]  / TICK_SIZE

# ── 分 C / P 各取 Top10 ───────────────────────────────────────────────
top_calls = (
    agg_total[agg_total["call_put"] == "C"]
    .sort_values("total_trade_count", ascending=False)
    .head(TOP_N)
    .reset_index(drop=True)
)
top_puts  = (
    agg_total[agg_total["call_put"] == "P"]
    .sort_values("total_trade_count", ascending=False)
    .head(TOP_N)
    .reset_index(drop=True)
)

# ── 打印结果 ──────────────────────────────────────────────────────────
COLS_SHOW = [
    "securityCode", "n_days",
    "total_trade_count",
    "mid_mean",
    "spread_abs_mean", "spread_abs_p50", "spread_abs_p75",
    "spread_ticks_mean", "spread_ticks_p50", "spread_ticks_p75",
    "spread_rel_mean",
]

pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)

print("\n" + "═"*80)
print(f"  ✅  成交最活跃 Call Top{TOP_N}")
print("═"*80)
print(top_calls[COLS_SHOW].to_string(index=True))

print("\n" + "═"*80)
print(f"  ✅  成交最活跃 Put Top{TOP_N}")
print("═"*80)
print(top_puts[COLS_SHOW].to_string(index=True))


# ── 合并计算分层统计 ──────────────────────────────────────────────────
def tier_summary(df_top: pd.DataFrame, label: str):
    """输出分档策略假设"""
    print(f"\n{'─'*70}")
    print(f"  策略假设建议 — {label}")
    print(f"{'─'*70}")

    # 按价差分三档
    df_top = df_top.copy()
    # 用 spread_abs_p50 (中位价差) 作为分档依据
    lo_th  = df_top["spread_abs_p50"].quantile(0.33)
    hi_th  = df_top["spread_abs_p50"].quantile(0.67)

    def tier(v):
        if v <= lo_th:   return "流动性好"
        elif v <= hi_th: return "流动性中"
        else:            return "流动性差"

    df_top["tier"] = df_top["spread_abs_p50"].apply(tier)

    for t_label in ["流动性好", "流动性中", "流动性差"]:
        sub = df_top[df_top["tier"] == t_label]
        if sub.empty: continue
        sp_abs_med  = sub["spread_abs_p50"].mean()
        sp_abs_p75  = sub["spread_abs_p75"].mean()
        sp_ticks    = sp_abs_p75 / TICK_SIZE           # 保守用 p75
        sp_rel      = sub["spread_rel_mean"].mean()
        mid_avg     = sub["mid_mean"].mean()
        # 建议开仓滑点
        slip_buy  = sp_abs_p75 / 2                     # 主动买 = half-spread + 余量
        slip_sell = sp_abs_p75 / 2
        print(f"\n  【{t_label}】合约：{', '.join(sub['securityCode'].tolist())}")
        print(f"    典型 Mid Price    : {mid_avg:.1f}")
        print(f"    价差中位 (abs)    : {sp_abs_med:.3f}  ({sp_abs_med/TICK_SIZE:.1f} ticks)")
        print(f"    价差 P75  (abs)   : {sp_abs_p75:.3f}  ({sp_ticks:.1f} ticks)")
        print(f"    相对价差均值      : {sp_rel*100:.2f}%")
        print(f"    ★ 策略假设（建议）：")
        print(f"      • 买入滑点假设  : +{slip_buy:.3f}  (≈ ask + {sp_ticks/2:.1f} tick 余量)")
        print(f"      • 卖出滑点假设  : -{slip_sell:.3f}  (≈ bid - {sp_ticks/2:.1f} tick 余量)")
        print(f"      • 单腿成本估算  : {sp_abs_p75/2*CONTRACT_MULT:.1f} 元/手 (P75 half-spread)")
        print(f"      • 往返摩擦估算  : {sp_abs_p75*CONTRACT_MULT:.1f} 元/手 (开平各一次)")

tier_summary(top_calls, "Call Top10")
tier_summary(top_puts,  "Put Top10")

# ── 整体汇总 ──────────────────────────────────────────────────────────
print("\n" + "═"*80)
print("  📌  整体价差分布汇总（Call + Put Top10 合并）")
print("═"*80)
combined = pd.concat([top_calls, top_puts], ignore_index=True)

for metric, name in [
    ("spread_abs_p50",   "中位价差 (abs)"),
    ("spread_abs_p75",   "P75 价差  (abs)"),
    ("spread_ticks_p50", "中位价差 (ticks)"),
    ("spread_ticks_p75", "P75 价差  (ticks)"),
    ("spread_rel_mean",  "相对价差均值"),
]:
    vals = combined[metric]
    if "rel" in metric:
        print(f"  {name:20s}: min={vals.min()*100:.2f}%  med={vals.median()*100:.2f}%  max={vals.max()*100:.2f}%")
    else:
        print(f"  {name:20s}: min={vals.min():.3f}  med={vals.median():.3f}  max={vals.max():.3f}")

print(f"\n  → Mid-price 范围 : {combined['mid_mean'].min():.1f} ~ {combined['mid_mean'].max():.1f}")
print(f"  → 平均出现天数   : {combined['n_days'].mean():.0f} 天")

# 输出 CSV
out = Path(__file__).parent / "spread_analysis_result.csv"
combined.sort_values(["call_put","total_trade_count"], ascending=[True,False]).to_csv(out, index=False, encoding="utf-8-sig")
print(f"\n  结果已保存至：{out}")
