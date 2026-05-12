from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd


def classify_atm_iv_regime(
        atm_iv_df: pd.DataFrame,
        iv_col: str = "atm_iv",
        date_col: str = "trade_date",
        lookback: int = 20,
        trend_window: int = 5,
        high_z: float = 0.5,
        low_z: float = -0.5,
        trend_slope_threshold: float = 0.0015,
        
        # ── VRP 确认信号（可选） ─────────────────────────────────
        rv_col: Optional[str] = None,          # 已计算好的 RV 列名；NAN跳过
        vrp_quantile_window: int = 1200,       # VRP 滚动分位数窗口
        vrp_quantile_pct: float = 0.6,         # VRP 高阈值分位数



) -> pd.DataFrame:

    if iv_col not in atm_iv_df.columns:
        raise ValueError(f"输入数据缺少列: {iv_col}")
    if date_col not in atm_iv_df.columns:
        raise ValueError(f"输入数据缺少列: {date_col}")
    if rv_col is not None and rv_col not in atm_iv_df.columns:
        raise ValueError(f"输入数据缺少列: {rv_col}")
    if lookback < 2:
        raise ValueError("lookback 至少为 2")
    if trend_window < 2:
        raise ValueError("trend_window 至少为 2")

    out = atm_iv_df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)
    out[iv_col] = pd.to_numeric(out[iv_col], errors="coerce")

    # ── 原有的Regime 指标 ───────────────────────────────────────────────
    out["iv_mean"] = out[iv_col].rolling(lookback, min_periods=lookback).mean()
    out["iv_std"]  = out[iv_col].rolling(lookback, min_periods=lookback).std()

    eps = 1e-12
    out["iv_zscore"] = (out[iv_col] - out["iv_mean"]) / (out["iv_std"] + eps)
    out.loc[out["iv_std"].isna(), "iv_zscore"] = np.nan

    out["iv_mean_trend"] = out["iv_mean"].diff(trend_window - 1) / float(trend_window - 1)

    # 小修改：向量化 regime 分类 ────────────────────────────────────────
    iv_v  = out[iv_col].values
    mn_v  = out["iv_mean"].values
    z_v   = out["iv_zscore"].values
    sl_v  = out["iv_mean_trend"].values

    inv   = ~np.isfinite(iv_v) | ~np.isfinite(mn_v)
    has_z = np.isfinite(z_v)

    level = np.where(
        inv, "未知",
        np.where(has_z & (z_v >= high_z),  "高波动",
        np.where(has_z & (z_v <= low_z),   "低波动",
        np.where(iv_v >= mn_v,             "高波动", "低波动")))
    )

    ta    = np.isfinite(sl_v) & (np.abs(sl_v) >= trend_slope_threshold)
    trend = np.where(
        inv, "未知",
        np.where(ta & (sl_v > 0), "向上",
        np.where(ta & (sl_v < 0), "向下", "无趋势"))
    )

    s_level = pd.Series(level)
    s_trend = pd.Series(trend)
    label   = np.where(
        s_level == "未知", "未知",
        np.where(s_trend == "无趋势",
                 s_level + "无趋势",
                 s_level + "趋势")
    )

    out["iv_regime_level"] = level
    out["iv_regime_trend"] = trend
    out["iv_regime"]       = label

    # 新增VRP 确认信号）
    if rv_col is not None:
        out["vrp"]   = out[iv_col] - out[rv_col]
        out["vrp_q"] = (out["vrp"]
                        .rolling(vrp_quantile_window, min_periods=vrp_quantile_window)
                        .quantile(vrp_quantile_pct))
        out["vrp_signal"] = (
            out["vrp"].notna() & out["vrp_q"].notna()
            & (out["vrp"] > out["vrp_q"])
        )
        
        # 开仓信号：高波动（无趋势-弱信号 或者 趋势向下-强信号）+ VRP 确认
        regime_ok = (
            (out["iv_regime"] == "高波动无趋势") |
            ((out["iv_regime_level"] == "高波动") & (out["iv_regime_trend"] == "向下"))
        )
        out["open_signal"] = (regime_ok & out["vrp_signal"]).astype(int)

    return out

    