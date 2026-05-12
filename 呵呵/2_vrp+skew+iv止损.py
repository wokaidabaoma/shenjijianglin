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

        # VRP
        rv_col: Optional[str] = None,
        vrp_quantile_window: int = 1200,
        vrp_quantile_pct: float = 0.6,

        # skew veto —— skew_25d 列名传进来，没有就跳过
        # skew_25d = median_iv(put, |delta|∈[0.2,0.3]) - median_iv(call, |delta|∈[0.2,0.3])
        # z < -1.5 时 call iv 异常高，上行尾风险大，不开
        skew_col: Optional[str] = None,
        skew_window: int = 1200,
        skew_mp: int = 600,
        skew_veto_thr: float = -1.5,

        # IV 止损：开仓时记录 atm_iv，持仓中 (iv_cur - iv_open)/iv_open > thr 就平
        # 这个参数不在这里用，由外部回测循环读取，放这里只是让接口自文档一下
        iv_stop_thr: Optional[float] = 0.25,

) -> pd.DataFrame:

    out = atm_iv_df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)
    out[iv_col] = pd.to_numeric(out[iv_col], errors="coerce")

    # regime
    out["iv_mean"] = out[iv_col].rolling(lookback, min_periods=lookback).mean()
    out["iv_std"]  = out[iv_col].rolling(lookback, min_periods=lookback).std()
    out["iv_zscore"] = (out[iv_col] - out["iv_mean"]) / (out["iv_std"] + 1e-12)
    out.loc[out["iv_std"].isna(), "iv_zscore"] = np.nan
    out["iv_mean_trend"] = out["iv_mean"].diff(trend_window - 1) / float(trend_window - 1)

    iv_v = out[iv_col].values
    mn_v = out["iv_mean"].values
    z_v  = out["iv_zscore"].values
    sl_v = out["iv_mean_trend"].values

    inv   = ~np.isfinite(iv_v) | ~np.isfinite(mn_v)
    has_z = np.isfinite(z_v)

    level = np.where(inv, "未知",
            np.where(has_z & (z_v >= high_z),  "高波动",
            np.where(has_z & (z_v <= low_z),   "低波动",
            np.where(iv_v >= mn_v,             "高波动", "低波动"))))

    ta    = np.isfinite(sl_v) & (np.abs(sl_v) >= trend_slope_threshold)
    trend = np.where(inv, "未知",
            np.where(ta & (sl_v > 0), "向上",
            np.where(ta & (sl_v < 0), "向下", "无趋势")))

    s_level = pd.Series(level)
    s_trend = pd.Series(trend)
    out["iv_regime_level"] = level
    out["iv_regime_trend"] = trend
    out["iv_regime"] = np.where(s_level == "未知", "未知",
                       np.where(s_trend == "无趋势", s_level + "无趋势", s_level + "趋势"))

    regime_ok = (
        (out["iv_regime"] == "高波动无趋势") |
        ((out["iv_regime_level"] == "高波动") & (out["iv_regime_trend"] == "向下"))
    )

    # VRP
    if rv_col is not None:
        out["vrp"]   = out[iv_col] - out[rv_col]
        out["vrp_q"] = out["vrp"].rolling(vrp_quantile_window,
                                          min_periods=vrp_quantile_window).quantile(vrp_quantile_pct)
        vrp_ok = out["vrp"].notna() & out["vrp_q"].notna() & (out["vrp"] > out["vrp_q"])
    else:
        vrp_ok = pd.Series(True, index=out.index)

    # skew veto —— 没传列就全放行
    if skew_col is not None and skew_col in out.columns:
        sk = out[skew_col]
        rm = sk.rolling(skew_window, min_periods=skew_mp).mean()
        rs = sk.rolling(skew_window, min_periods=skew_mp).std()
        out["skew_z"]    = (sk - rm) / (rs + 1e-12)
        out["skew_veto"] = out["skew_z"].notna() & (out["skew_z"] < skew_veto_thr)
    else:
        out["skew_z"]    = np.nan
        out["skew_veto"] = False

    out["open_signal"] = (regime_ok & vrp_ok & ~out["skew_veto"]).astype(int)

    return out
