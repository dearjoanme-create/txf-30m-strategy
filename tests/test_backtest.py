"""Unit tests for next-bar-open backtest execution, 3-pt cost, and stop-loss protection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from txf_strategy.backtest import BacktestConfig, run_backtest
from txf_strategy.strategy import STRATEGY_PRIMARY


def _build_breakout_then_crash_df() -> pd.DataFrame:
    """Construct deterministic OHLC series that triggers a primary long entry,
    then drops sharply enough to hit the 1% protection price."""
    rows = []
    # 20 flat-ish bars around 40000 with tight range (ATR ~ 20)
    for i in range(20):
        c = 40000.0 - (i % 2) * 2.0
        rows.append((c, c + 10.0, c - 10.0, c))
    # Bar 20: strong up bar -> MA20 turns up, Close > MA20, ATR rises -> LONG SIGNAL!
    rows.append((40000.0, 40220.0, 39990.0, 40200.0))
    # Bar 21: Next-bar OPEN entry at 40250 -> 1% stop = 40250 * 0.99 = 39847.5
    # Intrabar stays above stop
    rows.append((40250.0, 40350.0, 40180.0, 40320.0))
    # Bar 22: Crash intrabar below 39847.5 (open 40300 > stop, low 39700 <= stop)
    rows.append((40300.0, 40310.0, 39700.0, 39800.0))
    # Bar 23: Flat recovery
    rows.append((39800.0, 39820.0, 39780.0, 39800.0))

    ts = pd.date_range("2026-11-10 09:00", periods=len(rows), freq="30min", tz="Asia/Taipei")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"]).assign(timestamp=ts)


def test_next_bar_open_entry_1pct_stop_and_3pt_cost():
    df = _build_breakout_then_crash_df()
    cfg = BacktestConfig(strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01, round_trip_cost_pts=3.0)
    res = run_backtest(df, config=cfg, close_at_end=True)

    # Confirm signal fired on bar 20, executed at bar 21 OPEN (40250.0, NOT bar 20 close 40200)
    assert len(res.trades) >= 1
    first = res.trades[0]
    assert first.direction == 1
    assert first.signal_time == df["timestamp"].iloc[20]
    assert first.entry_time == df["timestamp"].iloc[21]
    assert np.isclose(first.entry_price, 40250.0)

    expected_stop = 40250.0 * 0.99
    assert np.isclose(first.stop_price, expected_stop)
    assert first.exit_reason == "STOP_LOSS"
    assert first.exit_time == df["timestamp"].iloc[22]
    assert np.isclose(first.exit_price, expected_stop)
    assert np.isclose(first.gross_pnl_pts, expected_stop - 40250.0)
    assert np.isclose(first.cost_pts, 3.0)
    assert np.isclose(first.net_pnl_pts, (expected_stop - 40250.0) - 3.0)


def test_gap_through_stop_fills_at_open():
    df = _build_breakout_then_crash_df()
    # Make bar 22 gap down BELOW the 1% stop price (39847.5) right at open = 39600
    df.loc[22, ["open", "high", "low", "close"]] = [39600.0, 39700.0, 39550.0, 39650.0]

    cfg = BacktestConfig(strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01, round_trip_cost_pts=3.0)
    res = run_backtest(df, config=cfg, close_at_end=True)

    first = res.trades[0]
    assert first.exit_reason == "STOP_LOSS"
    # Must conservatively fill at the gap open (39600), not the idealized stop (39847.5)
    assert np.isclose(first.exit_price, 39600.0)
    assert np.isclose(first.net_pnl_pts, (39600.0 - 40250.0) - 3.0)


def test_2x_atr_stop_uses_signal_bar_atr():
    df = _build_breakout_then_crash_df()
    cfg = BacktestConfig(strategy=STRATEGY_PRIMARY, stop_loss_pct=None, atr_stop_mult=2.0, round_trip_cost_pts=3.0)
    res = run_backtest(df, config=cfg, close_at_end=True)

    first = res.trades[0]
    sig_atr = float(res.signals_df["atr"].iloc[20])
    assert np.isclose(first.stop_price, 40250.0 - 2.0 * sig_atr)
