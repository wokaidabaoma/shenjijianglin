def classify_atm_iv_regime(
        atm_iv_df: pd.DataFrame,
        iv_col: str = "atm_iv",
        date_col: str = "trade_date",
        lookback: int = 20,
        trend_window: int = 5,
        high_z: float = 0.5,
        low_z: float = -0.5,
        trend_slope_threshold: float = 0.0015,
) -> pd.DataFrame:
    """
    根据 ATM IV 的滚动均值与标准差，判断当前 IV 所处环境。

    分类目标：
    - 高波动趋势（向上/向下）
    - 低波动趋势（向上/向下）
    - 高波动无趋势
    - 低波动无趋势

    说明
    ----
    1) 高/低波动：使用 z-score 判断
       z = (atm_iv - rolling_mean) / rolling_std
       z >= high_z -> 高波动
       z <= low_z  -> 低波动
       其余区间按“相对均值高低”归类（>=0 视作高，否则低）
    2) 趋势：使用短窗口 rolling_mean 的斜率近似
       slope = (rolling_mean_t - rolling_mean_{t-trend_window+1}) / (trend_window-1)
       |slope| >= trend_slope_threshold -> 趋势
       slope > 0 -> 向上；slope < 0 -> 向下
    """
    if iv_col not in atm_iv_df.columns:
        raise ValueError(f"输入数据缺少列: {iv_col}")
    if date_col not in atm_iv_df.columns:
        raise ValueError(f"输入数据缺少列: {date_col}")
    if lookback < 2:
        raise ValueError("lookback 至少为 2")
    if trend_window < 2:
        raise ValueError("trend_window 至少为 2")

    out = atm_iv_df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)
    out[iv_col] = pd.to_numeric(out[iv_col], errors="coerce")

    out["iv_mean"] = out[iv_col].rolling(lookback, min_periods=lookback).mean()
    out["iv_std"] = out[iv_col].rolling(lookback, min_periods=lookback).std()

    eps = 1e-12
    out["iv_zscore"] = (out[iv_col] - out["iv_mean"]) / (out["iv_std"] + eps)
    out.loc[out["iv_std"].isna(), "iv_zscore"] = np.nan

    out["iv_mean_trend"] = out["iv_mean"].diff(trend_window - 1) / float(trend_window - 1)

    regime_level: List[str] = []
    regime_trend: List[str] = []
    regime_label: List[str] = []

    for _, row in out.iterrows():
        z = row["iv_zscore"]
        iv = row[iv_col]
        iv_mean = row["iv_mean"]
        slope = row["iv_mean_trend"]

        if not np.isfinite(iv) or not np.isfinite(iv_mean):
            regime_level.append("未知")
            regime_trend.append("未知")
            regime_label.append("未知")
            continue

        # 高/低波动分层
        if np.isfinite(z):
            if z >= high_z:
                level = "高波动"
            elif z <= low_z:
                level = "低波动"
            else:
                level = "高波动" if iv >= iv_mean else "低波动"
        else:
            level = "高波动" if iv >= iv_mean else "低波动"

        # 趋势识别
        if np.isfinite(slope) and abs(slope) >= trend_slope_threshold:
            trend = "向上" if slope > 0 else "向下"
            label = f"{level}趋势"
        else:
            trend = "无趋势"
            label = f"{level}无趋势"

        regime_level.append(level)
        regime_trend.append(trend)
        regime_label.append(label)

    out["iv_regime_level"] = regime_level
    out["iv_regime_trend"] = regime_trend
    out["iv_regime"] = regime_label

    return out