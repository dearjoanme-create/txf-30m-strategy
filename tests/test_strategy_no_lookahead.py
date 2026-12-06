"""Tests verifying strategy signal rules and strict zero-lookahead properties."""

from __future__ import annotations

import numpy as np
import pandas as pd

from txf_strategy.backtest import BacktestConfig, run_backtest
from txf_strategy.strategy import (
    STRATEGY_PRIMARY,
    STRATEGY_TRIPLE_MA,
    STRATEGY_TRIPLE_MA_ALIGNED,
    evaluate_signals,
)


def _make_trending_ohlc(n: int = 120) -> pd.DataFrame:
    # Smoothly rising then falling curve with expanding volatility
    t = np.arange(n, dtype=float)
    base = 40000.0 + 1800.0 * np.sin(t / 18.0) + 15.0 * t
    spread = 20.0 + 0.8 * (t % 25)
    open_ = np.r_[base[0], base[:-1]]
    close = base
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    ts = pd.date_range("2026-11-01 09:00", periods=n, freq="30min", tz="Asia/Taipei")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close})


def test_primary_strategy_signal_conditions():
    df = _make_trending_ohlc(120)
    sig = evaluate_signals(df, strategy=STRATEGY_PRIMARY)

    expected_long = sig["ma20_up"] & sig["above_ma20"] & sig["atr_up"]
    expected_short = sig["ma20_down"] & sig["below_ma20"] & sig["atr_up"]
    pd.testing.assert_series_equal(sig["long_entry"], expected_long, check_names=False)
    pd.testing.assert_series_equal(sig["short_entry"], expected_short, check_names=False)

    # Long and short entry can never fire on the same bar
    assert not (sig["long_entry"] & sig["short_entry"]).any()


def test_triple_ma_and_aligned_hierarchy():
    df = _make_trending_ohlc(120)
    sig_triple = evaluate_signals(df, strategy=STRATEGY_TRIPLE_MA)
    sig_aligned = evaluate_signals(df, strategy=STRATEGY_TRIPLE_MA_ALIGNED)

    # Aligned signals MUST be a strict subset of triple-MA signals
    assert (sig_aligned["long_entry"] <= sig_triple["long_entry"]).all()
    assert (sig_aligned["short_entry"] <= sig_triple["short_entry"]).all()

    # Every aligned long must satisfy close > ma5 > ma20 > ma60
    al_long = sig_aligned[sig_aligned["long_entry"]]
    assert (al_long["close"] > al_long["ma5"]).all()
    assert (al_long["ma5"] > al_long["ma20"]).all()
    assert (al_long["ma20"] > al_long["ma60"]).all()


def test_backtest_prefix_invariance_no_lookahead():
    """Modifying or truncating future bars after bar K must not alter any signal <= K
    or any trade completed on or before bar K."""
    df_full = _make_trending_ohlc(120)
    cutoff = 85
    df_cut = df_full.iloc[: cutoff + 1].copy()

    for strat in (STRATEGY_PRIMARY, STRATEGY_TRIPLE_MA, STRATEGY_TRIPLE_MA_ALIGNED):
        cfg = BacktestConfig(strategy=strat, stop_loss_pct=0.01, round_trip_cost_pts=3.0)
        res_full = run_backtest(df_full, config=cfg, close_at_end=False)
        res_cut = run_backtest(df_cut, config=cfg, close_at_end=False)

        # Bar-by-bar equity curve up to cutoff MUST be identical
        pd.testing.assert_frame_equal(
            res_full.equity_curve.iloc[: cutoff + 1].reset_index(drop=True),
            res_cut.equity_curve.reset_index(drop=True),
        )

        # Every trade completed on or before cutoff timestamp must match identically
        cut_ts = df_full["timestamp"].iloc[cutoff]
        trades_before_cut = [t for t in res_full.trades if t.exit_time <= cut_ts]
        assert trades_before_cut == res_cut.trades
