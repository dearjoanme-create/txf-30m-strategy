"""Strict no-lookahead backtest engine for TXF 30m trend strategies.

Execution guarantees:
1. All entry/exit signals are confirmed ONLY at bar t close using data <= t.
2. Market orders execute at bar t+1 OPEN (never bar t close).
3. Stop-loss protection (percentage-based or ATR-multiple) is checked intrabar
   on bar k >= entry_bar using conservative gap-through fill pricing:
   - Long stop: if open <= stop -> fill at open; else if low <= stop -> fill at stop.
   - Short stop: if open >= stop -> fill at open; else if high >= stop -> fill at stop.
4. Every completed round-trip trade deducts ``round_trip_cost_pts`` (default 3.0 pts).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .strategy import STRATEGY_PRIMARY, evaluate_signals

TXF_POINT_VALUE_TWD = 200.0  # 大台每點 NT$200


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a backtest run."""

    strategy: str = STRATEGY_PRIMARY
    stop_loss_pct: Optional[float] = 0.01  # 1% protection price; None disables pct stop
    atr_stop_mult: Optional[float] = None  # e.g., 2.0 for 2x ATR stop (mutually exclusive with pct)
    round_trip_cost_pts: float = 3.0
    ma_fast: int = 5
    ma_mid: int = 20
    ma_slow: int = 60
    atr_period: int = 14
    use_adjusted_prices: bool = True  # Use adj_* columns when available (TAIFEX rollover)
    point_value_twd: float = TXF_POINT_VALUE_TWD

    def stop_label(self) -> str:
        if self.atr_stop_mult is not None:
            return f"{self.atr_stop_mult:g}x ATR"
        if self.stop_loss_pct is not None:
            return f"{self.stop_loss_pct * 100:.1f}%"
        return "無停損"


@dataclass
class Trade:
    """Single completed round-trip trade record."""

    direction: int  # +1 long, -1 short
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: Optional[float]
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str  # "STOP_LOSS", "MA20_EXIT", "MA20_REVERSAL", "END_OF_DATA"
    gross_pnl_pts: float
    cost_pts: float
    net_pnl_pts: float
    holding_bars: int
    entry_contract: Optional[str] = None
    exit_contract: Optional[str] = None

    @property
    def side_label(self) -> str:
        return "LONG" if self.direction == 1 else "SHORT"


@dataclass
class OpenPosition:
    """Active open position state (used both during backtest and live replay)."""

    direction: int  # +1 long, -1 short
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_bar_idx: int
    entry_price: float
    stop_price: Optional[float]
    entry_contract: Optional[str] = None


@dataclass
class BacktestResult:
    """Full backtest output including trades, equity curve, and summary metrics."""

    config: BacktestConfig
    trades: List[Trade]
    equity_curve: pd.DataFrame
    signals_df: pd.DataFrame
    open_position: Optional[OpenPosition]
    metrics: Dict[str, float] = field(default_factory=dict)


def _compute_stop_price(
    direction: int,
    entry_price: float,
    signal_atr: float,
    config: BacktestConfig,
) -> Optional[float]:
    if config.atr_stop_mult is not None:
        if pd.isna(signal_atr) or signal_atr <= 0:
            return None
        dist = config.atr_stop_mult * float(signal_atr)
        return entry_price - dist if direction == 1 else entry_price + dist
    if config.stop_loss_pct is not None and config.stop_loss_pct > 0:
        if direction == 1:
            return entry_price * (1.0 - config.stop_loss_pct)
        return entry_price * (1.0 + config.stop_loss_pct)
    return None


def _compute_metrics(
    trades: List[Trade],
    equity_curve: pd.DataFrame,
    point_value_twd: float,
) -> Dict[str, float]:
    n = len(trades)
    if n == 0:
        return {
            "total_trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl_pts": 0.0,
            "gross_pnl_pts": 0.0,
            "total_cost_pts": 0.0,
            "net_pnl_twd": 0.0,
            "avg_pnl_pts": 0.0,
            "avg_win_pts": 0.0,
            "avg_loss_pts": 0.0,
            "profit_factor": 0.0,
            "payoff_ratio": 0.0,
            "max_drawdown_pts": 0.0,
            "stop_loss_count": 0,
            "stop_loss_rate_pct": 0.0,
            "avg_holding_bars": 0.0,
            "sharpe_trade": 0.0,
            "calmar_pts": 0.0,
        }

    pnls = np.array([t.net_pnl_pts for t in trades], dtype=float)
    gross = np.array([t.gross_pnl_pts for t in trades], dtype=float)
    costs = np.array([t.cost_pts for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    net_pnl = float(pnls.sum())
    gross_pnl = float(gross.sum())
    total_cost = float(costs.sum())
    win_rate = float(len(wins) / n * 100.0)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    sum_wins = float(wins.sum()) if len(wins) else 0.0
    sum_losses_abs = float(abs(losses.sum())) if len(losses) else 0.0

    if sum_losses_abs > 0:
        profit_factor = sum_wins / sum_losses_abs
    elif sum_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    payoff_ratio = (avg_win / abs(avg_loss)) if avg_loss < 0 else (float("inf") if avg_win > 0 else 0.0)

    # Max drawdown from bar-by-bar mark-to-market equity curve
    if len(equity_curve) > 0:
        eq = equity_curve["equity_pts"].to_numpy(dtype=float)
        running_max = np.maximum.accumulate(eq)
        drawdowns = eq - running_max
        max_dd = float(abs(drawdowns.min()))
    else:
        max_dd = 0.0

    stop_count = sum(1 for t in trades if t.exit_reason == "STOP_LOSS")
    avg_hold = float(np.mean([t.holding_bars for t in trades]))
    std_pnl = float(pnls.std(ddof=1)) if n > 1 else 0.0
    sharpe_trade = float((pnls.mean() / std_pnl) * np.sqrt(n)) if std_pnl > 0 else 0.0
    calmar = (net_pnl / max_dd) if max_dd > 0 else (float("inf") if net_pnl > 0 else 0.0)

    return {
        "total_trades": n,
        "long_trades": sum(1 for t in trades if t.direction == 1),
        "short_trades": sum(1 for t in trades if t.direction == -1),
        "win_rate_pct": round(win_rate, 2),
        "net_pnl_pts": round(net_pnl, 2),
        "gross_pnl_pts": round(gross_pnl, 2),
        "total_cost_pts": round(total_cost, 2),
        "net_pnl_twd": round(net_pnl * point_value_twd, 0),
        "avg_pnl_pts": round(float(pnls.mean()), 2),
        "avg_win_pts": round(avg_win, 2),
        "avg_loss_pts": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else 999.0,
        "payoff_ratio": round(payoff_ratio, 2) if np.isfinite(payoff_ratio) else 999.0,
        "max_drawdown_pts": round(max_dd, 2),
        "stop_loss_count": stop_count,
        "stop_loss_rate_pct": round(stop_count / n * 100.0, 2),
        "avg_holding_bars": round(avg_hold, 2),
        "sharpe_trade": round(sharpe_trade, 2),
        "calmar_pts": round(calmar, 2) if np.isfinite(calmar) else 999.0,
    }


def run_backtest(
    df: pd.DataFrame,
    config: Optional[BacktestConfig] = None,
    close_at_end: bool = True,
) -> BacktestResult:
    """Run strict next-bar-open backtest with intrabar stop-loss protection.

    Parameters
    ----------
    df:
        Chronologically ordered 30m OHLC DataFrame with a ``timestamp`` column
        (or DatetimeIndex).
    config:
        BacktestConfig instance.
    close_at_end:
        If True (default for backtesting), force-close any remaining open position
        at the final bar's close for complete PnL accounting.
        If False (used by live monitor state replay), preserve ``open_position``
        so the monitor knows the active position and stop-loss level.
    """
    cfg = config or BacktestConfig()
    if df.empty:
        return BacktestResult(
            config=cfg,
            trades=[],
            equity_curve=pd.DataFrame(columns=["timestamp", "equity_pts", "realized_pts", "position"]),
            signals_df=df.copy(),
            open_position=None,
            metrics=_compute_metrics([], pd.DataFrame(), cfg.point_value_twd),
        )

    work = df.copy()
    if "timestamp" not in work.columns:
        work["timestamp"] = work.index
    work = work.reset_index(drop=True)

    has_adj = all(f"adj_{c}" in work.columns for c in ("open", "high", "low", "close"))
    prefix = "adj_" if (cfg.use_adjusted_prices and has_adj) else ""

    sig_df = evaluate_signals(
        work,
        strategy=cfg.strategy,
        ma_fast=cfg.ma_fast,
        ma_mid=cfg.ma_mid,
        ma_slow=cfg.ma_slow,
        atr_period=cfg.atr_period,
        price_col_prefix=prefix,
    )

    opens = sig_df[f"{prefix}open"].to_numpy(dtype=float)
    highs = sig_df[f"{prefix}high"].to_numpy(dtype=float)
    lows = sig_df[f"{prefix}low"].to_numpy(dtype=float)
    closes = sig_df[f"{prefix}close"].to_numpy(dtype=float)
    atrs = sig_df["atr"].to_numpy(dtype=float)
    timestamps = sig_df["timestamp"].tolist()
    contracts = sig_df["contract"].tolist() if "contract" in sig_df.columns else [None] * len(sig_df)

    long_entries = sig_df["long_entry"].to_numpy(dtype=bool)
    short_entries = sig_df["short_entry"].to_numpy(dtype=bool)
    long_exits = sig_df["long_exit"].to_numpy(dtype=bool)
    short_exits = sig_df["short_exit"].to_numpy(dtype=bool)

    trades: List[Trade] = []
    pos: Optional[OpenPosition] = None
    realized_pts = 0.0

    # Pending order decided at bar t-1 close, to execute at bar t open
    # Tuple: (action, signal_time, signal_atr)
    # action in {"ENTER_LONG", "ENTER_SHORT", "EXIT_ONLY", "REVERSE_TO_LONG", "REVERSE_TO_SHORT"}
    pending_order: Optional[tuple[str, pd.Timestamp, float]] = None

    eq_rows = []
    n_bars = len(sig_df)

    for i in range(n_bars):
        ts = timestamps[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        contract = contracts[i]

        # ------------------------------------------------------------------
        # Step 1: Execute pending order decided on bar i-1 close at bar i OPEN
        # ------------------------------------------------------------------
        if pending_order is not None:
            action, sig_ts, sig_atr = pending_order
            pending_order = None

            if action in ("EXIT_ONLY", "REVERSE_TO_LONG", "REVERSE_TO_SHORT") and pos is not None:
                gross = (o - pos.entry_price) * pos.direction
                net = gross - cfg.round_trip_cost_pts
                realized_pts += net
                reason = "MA20_REVERSAL" if action.startswith("REVERSE") else "MA20_EXIT"
                trades.append(
                    Trade(
                        direction=pos.direction,
                        signal_time=pos.signal_time,
                        entry_time=pos.entry_time,
                        entry_price=pos.entry_price,
                        stop_price=pos.stop_price,
                        exit_time=ts,
                        exit_price=o,
                        exit_reason=reason,
                        gross_pnl_pts=round(gross, 4),
                        cost_pts=cfg.round_trip_cost_pts,
                        net_pnl_pts=round(net, 4),
                        holding_bars=i - pos.entry_bar_idx,
                        entry_contract=pos.entry_contract,
                        exit_contract=contract,
                    )
                )
                pos = None

            if action in ("ENTER_LONG", "REVERSE_TO_LONG") and pos is None:
                stop_p = _compute_stop_price(+1, o, sig_atr, cfg)
                pos = OpenPosition(
                    direction=+1,
                    signal_time=sig_ts,
                    entry_time=ts,
                    entry_bar_idx=i,
                    entry_price=o,
                    stop_price=stop_p,
                    entry_contract=contract,
                )
            elif action in ("ENTER_SHORT", "REVERSE_TO_SHORT") and pos is None:
                stop_p = _compute_stop_price(-1, o, sig_atr, cfg)
                pos = OpenPosition(
                    direction=-1,
                    signal_time=sig_ts,
                    entry_time=ts,
                    entry_bar_idx=i,
                    entry_price=o,
                    stop_price=stop_p,
                    entry_contract=contract,
                )

        # ------------------------------------------------------------------
        # Step 2: Check intrabar stop-loss protection on bar i
        # ------------------------------------------------------------------
        stopped_this_bar = False
        if pos is not None and pos.stop_price is not None:
            if pos.direction == 1:
                if o <= pos.stop_price:
                    fill_p = o
                    stopped_this_bar = True
                elif l <= pos.stop_price:
                    fill_p = pos.stop_price
                    stopped_this_bar = True
            else:
                if o >= pos.stop_price:
                    fill_p = o
                    stopped_this_bar = True
                elif h >= pos.stop_price:
                    fill_p = pos.stop_price
                    stopped_this_bar = True

            if stopped_this_bar:
                gross = (fill_p - pos.entry_price) * pos.direction
                net = gross - cfg.round_trip_cost_pts
                realized_pts += net
                trades.append(
                    Trade(
                        direction=pos.direction,
                        signal_time=pos.signal_time,
                        entry_time=pos.entry_time,
                        entry_price=pos.entry_price,
                        stop_price=pos.stop_price,
                        exit_time=ts,
                        exit_price=fill_p,
                        exit_reason="STOP_LOSS",
                        gross_pnl_pts=round(gross, 4),
                        cost_pts=cfg.round_trip_cost_pts,
                        net_pnl_pts=round(net, 4),
                        holding_bars=max(1, i - pos.entry_bar_idx),
                        entry_contract=pos.entry_contract,
                        exit_contract=contract,
                    )
                )
                pos = None

        # ------------------------------------------------------------------
        # Step 3: Record mark-to-market equity at bar i close
        # ------------------------------------------------------------------
        unrealized = 0.0
        if pos is not None:
            unrealized = (c - pos.entry_price) * pos.direction
        eq_rows.append(
            {
                "timestamp": ts,
                "equity_pts": realized_pts + unrealized,
                "realized_pts": realized_pts,
                "position": pos.direction if pos is not None else 0,
            }
        )

        # ------------------------------------------------------------------
        # Step 4: Evaluate bar i close signals -> schedule order for bar i+1 OPEN
        # (Skip scheduling on last bar if closing at end)
        # ------------------------------------------------------------------
        if i < n_bars - 1:
            if pos is None:
                if long_entries[i] and not short_entries[i]:
                    pending_order = ("ENTER_LONG", ts, atrs[i])
                elif short_entries[i] and not long_entries[i]:
                    pending_order = ("ENTER_SHORT", ts, atrs[i])
            elif pos.direction == 1:
                if long_exits[i]:
                    if short_entries[i]:
                        pending_order = ("REVERSE_TO_SHORT", ts, atrs[i])
                    else:
                        pending_order = ("EXIT_ONLY", ts, atrs[i])
            elif pos.direction == -1:
                if short_exits[i]:
                    if long_entries[i]:
                        pending_order = ("REVERSE_TO_LONG", ts, atrs[i])
                    else:
                        pending_order = ("EXIT_ONLY", ts, atrs[i])

    # Optional end-of-data close for clean full-sample PnL accounting
    if close_at_end and pos is not None:
        last_ts = timestamps[-1]
        last_c = closes[-1]
        gross = (last_c - pos.entry_price) * pos.direction
        net = gross - cfg.round_trip_cost_pts
        realized_pts += net
        trades.append(
            Trade(
                direction=pos.direction,
                signal_time=pos.signal_time,
                entry_time=pos.entry_time,
                entry_price=pos.entry_price,
                stop_price=pos.stop_price,
                exit_time=last_ts,
                exit_price=last_c,
                exit_reason="END_OF_DATA",
                gross_pnl_pts=round(gross, 4),
                cost_pts=cfg.round_trip_cost_pts,
                net_pnl_pts=round(net, 4),
                holding_bars=max(1, (n_bars - 1) - pos.entry_bar_idx),
                entry_contract=pos.entry_contract,
                exit_contract=contracts[-1],
            )
        )
        pos = None
        if eq_rows:
            eq_rows[-1]["equity_pts"] = realized_pts
            eq_rows[-1]["realized_pts"] = realized_pts
            eq_rows[-1]["position"] = 0

    equity_curve = pd.DataFrame(eq_rows)
    metrics = _compute_metrics(trades, equity_curve, cfg.point_value_twd)
    return BacktestResult(
        config=cfg,
        trades=trades,
        equity_curve=equity_curve,
        signals_df=sig_df,
        open_position=pos,
        metrics=metrics,
    )
