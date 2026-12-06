"""Technical indicators for TXF 30m trend strategy (strictly causal, zero lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Wilder's ATR(period) using strictly causal operations.

    True Range:
        TR[t] = max(high[t] - low[t], |high[t] - close[t-1]|, |low[t] - close[t-1]|)
    ATR(period):
        Wilder RMA (EMA with alpha = 1 / period, adjust=False, min_periods=period).
    """
    if period <= 0:
        raise ValueError(f"atr_period must be positive, got {period}")

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def compute_indicators(
    df: pd.DataFrame,
    ma_fast: int = 5,
    ma_mid: int = 20,
    ma_slow: int = 60,
    atr_period: int = 14,
    price_col_prefix: str = "",
) -> pd.DataFrame:
    """Attach strictly causal MA5/MA20/MA60, their slopes, and Wilder ATR(14).

    Parameters
    ----------
    df:
        OHLC DataFrame ordered chronologically. Must contain columns
        ``{prefix}open``, ``{prefix}high``, ``{prefix}low``, ``{prefix}close``.
    ma_fast, ma_mid, ma_slow:
        Simple moving average windows (default 5, 20, 60).
    atr_period:
        Wilder ATR lookback window (default 14).
    price_col_prefix:
        Optional prefix (e.g. ``"adj_"``) if computing indicators on
        rollover-adjusted prices while keeping raw execution prices intact.
    """
    required = [f"{price_col_prefix}{c}" for c in ("open", "high", "low", "close")]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for indicators: {missing}")

    out = df.copy()
    high = out[f"{price_col_prefix}high"].astype(float)
    low = out[f"{price_col_prefix}low"].astype(float)
    close = out[f"{price_col_prefix}close"].astype(float)

    out["ma5"] = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    out["ma20"] = close.rolling(window=ma_mid, min_periods=ma_mid).mean()
    out["ma60"] = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    out["ma5_slope"] = out["ma5"].diff()
    out["ma20_slope"] = out["ma20"].diff()
    out["ma60_slope"] = out["ma60"].diff()

    out["ma5_up"] = out["ma5_slope"] > 0
    out["ma5_down"] = out["ma5_slope"] < 0
    out["ma20_up"] = out["ma20_slope"] > 0
    out["ma20_down"] = out["ma20_slope"] < 0
    out["ma60_up"] = out["ma60_slope"] > 0
    out["ma60_down"] = out["ma60_slope"] < 0

    out["atr"] = compute_wilder_atr(high, low, close, period=atr_period)
    out["atr_slope"] = out["atr"].diff()
    out["atr_up"] = out["atr_slope"] > 0

    # Price position relative to 20MA (using the same price series as MA20)
    out["above_ma20"] = close > out["ma20"]
    out["below_ma20"] = close < out["ma20"]

    # Bullish / bearish alignment flags (多空排列濾網)
    out["bull_aligned"] = (close > out["ma5"]) & (out["ma5"] > out["ma20"]) & (out["ma20"] > out["ma60"])
    out["bear_aligned"] = (close < out["ma5"]) & (out["ma5"] < out["ma20"]) & (out["ma20"] < out["ma60"])

    # Replace NaN booleans cleanly (pandas comparisons with NaN already yield False,
    # ensure strict boolean dtype with no NA).
    bool_cols = [
        "ma5_up",
        "ma5_down",
        "ma20_up",
        "ma20_down",
        "ma60_up",
        "ma60_down",
        "atr_up",
        "above_ma20",
        "below_ma20",
        "bull_aligned",
        "bear_aligned",
    ]
    for col in bool_cols:
        out[col] = out[col].fillna(False).astype(bool)

    return out
