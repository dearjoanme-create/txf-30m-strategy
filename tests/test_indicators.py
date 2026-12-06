"""Unit tests for strictly causal indicators (MA5/20/60, slopes, Wilder ATR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from txf_strategy.indicators import compute_indicators, compute_wilder_atr


def _make_sample_ohlc(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 25, size=n)
    close = 40000.0 + np.cumsum(steps)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(5, 30, size=n)
    low = np.minimum(open_, close) - rng.uniform(5, 30, size=n)
    ts = pd.date_range("2026-11-01 09:00", periods=n, freq="30min", tz="Asia/Taipei")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close})


def test_ma_and_slopes_exact_values():
    df = _make_sample_ohlc(80)
    out = compute_indicators(df)

    # First 4 rows of MA5 are NaN, index 4 equals exact mean of first 5 closes
    assert out["ma5"].iloc[:4].isna().all()
    assert np.isclose(out["ma5"].iloc[4], df["close"].iloc[:5].mean())
    assert np.isclose(out["ma20"].iloc[19], df["close"].iloc[:20].mean())
    assert np.isclose(out["ma60"].iloc[59], df["close"].iloc[:60].mean())

    # Slopes equal exact first differences
    assert np.isclose(out["ma20_slope"].iloc[20], out["ma20"].iloc[20] - out["ma20"].iloc[19])
    assert out["ma20_up"].iloc[20] == (out["ma20_slope"].iloc[20] > 0)
    assert out["ma20_down"].iloc[20] == (out["ma20_slope"].iloc[20] < 0)


def test_wilder_atr_matches_manual_recurrence():
    df = _make_sample_ohlc(40, seed=7)
    atr = compute_wilder_atr(df["high"], df["low"], df["close"], period=14)

    # Verify TR and Wilder EMA recurrence: atr[t] = (1 - 1/14)*atr[t-1] + (1/14)*tr[t]
    tr = []
    for i in range(len(df)):
        h, l = df["high"].iloc[i], df["low"].iloc[i]
        if i == 0:
            tr.append(h - l)
        else:
            pc = df["close"].iloc[i - 1]
            tr.append(max(h - l, abs(h - pc), abs(l - pc)))

    alpha = 1.0 / 14.0
    ema = tr[0]
    for i in range(1, len(df)):
        ema = (1.0 - alpha) * ema + alpha * tr[i]
        if i >= 13:
            assert np.isclose(atr.iloc[i], ema, rtol=1e-9, atol=1e-9)


def test_indicators_strictly_causal_no_lookahead():
    df_orig = _make_sample_ohlc(90, seed=123)
    cutoff = 65

    df_perturbed = df_orig.copy()
    # Massively shock all bars AFTER cutoff
    df_perturbed.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 1.5

    ind_orig = compute_indicators(df_orig)
    ind_pert = compute_indicators(df_perturbed)

    cols = ["ma5", "ma20", "ma60", "ma5_slope", "ma20_slope", "ma60_slope", "atr", "atr_slope", "bull_aligned", "bear_aligned"]
    pd.testing.assert_frame_equal(ind_orig.loc[:cutoff, cols], ind_pert.loc[:cutoff, cols])


def test_invalid_atr_period_raises():
    df = _make_sample_ohlc(20)
    with pytest.raises(ValueError):
        compute_wilder_atr(df["high"], df["low"], df["close"], period=0)
