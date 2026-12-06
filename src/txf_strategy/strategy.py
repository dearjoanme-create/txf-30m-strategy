"""Strategy signal definitions for TXF 30m 5/20/60MA + ATR trend system.

All signals are strictly causal and evaluated at bar close t.
Order execution occurs at bar t+1 open (handled by the backtest/monitor engines).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd

from .indicators import compute_indicators

STRATEGY_PRIMARY = "primary_20ma_atr"
STRATEGY_TRIPLE_MA = "triple_ma_atr"
STRATEGY_TRIPLE_MA_ALIGNED = "triple_ma_aligned"

STRATEGY_LABELS = {
    STRATEGY_PRIMARY: "主策略 (20MA上彎/下彎 + 站上/跌破20MA + ATR向上)",
    STRATEGY_TRIPLE_MA: "次策略 (5/20/60MA三線同步 + ATR向上)",
    STRATEGY_TRIPLE_MA_ALIGNED: "次策略加強版 (5/20/60MA三線同步 + 多空排列濾網 + ATR向上)",
}


@dataclass(frozen=True)
class SignalSnapshot:
    """Human-readable breakdown of the latest closed bar's indicator & signal state."""

    timestamp: pd.Timestamp
    close: float
    ma5: float | None
    ma20: float | None
    ma60: float | None
    atr: float | None
    ma5_slope: float | None
    ma20_slope: float | None
    ma60_slope: float | None
    atr_slope: float | None
    long_entry: bool
    short_entry: bool
    long_exit: bool
    short_exit: bool
    triple_long: bool
    triple_short: bool
    triple_aligned_long: bool
    triple_aligned_short: bool
    reasons: List[str]


def evaluate_signals(
    df: pd.DataFrame,
    strategy: str = STRATEGY_PRIMARY,
    ma_fast: int = 5,
    ma_mid: int = 20,
    ma_slow: int = 60,
    atr_period: int = 14,
    price_col_prefix: str = "",
) -> pd.DataFrame:
    """Compute indicators and attach strictly causal entry/exit signal columns.

    Added boolean columns:
        - ``long_entry``: confirmed at bar t close → enter long at bar t+1 open
        - ``short_entry``: confirmed at bar t close → enter short at bar t+1 open
        - ``long_exit``: confirmed at bar t close → exit long at bar t+1 open
        - ``short_exit``: confirmed at bar t close → exit short at bar t+1 open
        - ``triple_long``, ``triple_short``, ``triple_aligned_long``, ``triple_aligned_short``
    """
    if strategy not in STRATEGY_LABELS:
        raise ValueError(f"Unknown strategy '{strategy}'. Expected one of {list(STRATEGY_LABELS)}")

    out = compute_indicators(
        df,
        ma_fast=ma_fast,
        ma_mid=ma_mid,
        ma_slow=ma_slow,
        atr_period=atr_period,
        price_col_prefix=price_col_prefix,
    )

    # Primary strategy signals
    primary_long = out["ma20_up"] & out["above_ma20"] & out["atr_up"]
    primary_short = out["ma20_down"] & out["below_ma20"] & out["atr_up"]

    # Secondary strategy (triple MA slope sync + ATR rising + price side of 20MA)
    triple_long = out["ma5_up"] & out["ma20_up"] & out["ma60_up"] & out["above_ma20"] & out["atr_up"]
    triple_short = out["ma5_down"] & out["ma20_down"] & out["ma60_down"] & out["below_ma20"] & out["atr_up"]

    # Enhanced secondary strategy (+ bullish/bearish MA alignment filter)
    triple_aligned_long = triple_long & out["bull_aligned"]
    triple_aligned_short = triple_short & out["bear_aligned"]

    out["primary_long"] = primary_long
    out["primary_short"] = primary_short
    out["triple_long"] = triple_long
    out["triple_short"] = triple_short
    out["triple_aligned_long"] = triple_aligned_long
    out["triple_aligned_short"] = triple_aligned_short

    if strategy == STRATEGY_PRIMARY:
        out["long_entry"] = primary_long
        out["short_entry"] = primary_short
    elif strategy == STRATEGY_TRIPLE_MA:
        out["long_entry"] = triple_long
        out["short_entry"] = triple_short
    elif strategy == STRATEGY_TRIPLE_MA_ALIGNED:
        out["long_entry"] = triple_aligned_long
        out["short_entry"] = triple_aligned_short

    # Unified 20MA trend exit rules (evaluated at bar close -> executed next bar open)
    out["long_exit"] = out["ma20_down"] | out["below_ma20"]
    out["short_exit"] = out["ma20_up"] | out["above_ma20"]

    return out


def build_signal_reasons(row: pd.Series, strategy: str = STRATEGY_PRIMARY) -> List[str]:
    """Generate human-readable Traditional Chinese condition checklist for a bar."""
    reasons: List[str] = []

    def _fmt_slope(val: float | None) -> str:
        if val is None or pd.isna(val):
            return "N/A"
        return f"{val:+.2f}"

    ma20_dir = "上彎" if bool(row.get("ma20_up")) else ("下彎" if bool(row.get("ma20_down")) else "走平")
    reasons.append(f"20MA {ma20_dir} ({_fmt_slope(row.get('ma20_slope'))})")

    if bool(row.get("above_ma20")):
        reasons.append("收盤站上 20MA ✓")
    elif bool(row.get("below_ma20")):
        reasons.append("收盤跌破 20MA ✓")
    else:
        reasons.append("收盤貼近 20MA")

    atr_dir = "向上 ✓" if bool(row.get("atr_up")) else "向下/走平 ✗"
    reasons.append(f"ATR(14) {atr_dir} ({_fmt_slope(row.get('atr_slope'))})")

    if strategy in (STRATEGY_TRIPLE_MA, STRATEGY_TRIPLE_MA_ALIGNED) or bool(row.get("triple_long")) or bool(row.get("triple_short")):
        if bool(row.get("ma5_up")) and bool(row.get("ma20_up")) and bool(row.get("ma60_up")):
            reasons.append("5/20/60MA 三線同步上彎 ✓")
        elif bool(row.get("ma5_down")) and bool(row.get("ma20_down")) and bool(row.get("ma60_down")):
            reasons.append("5/20/60MA 三線同步下彎 ✓")
        else:
            reasons.append("5/20/60MA 未三線同步")

    if bool(row.get("bull_aligned")):
        reasons.append("均線多頭排列 (Close > MA5 > MA20 > MA60) ✓")
    elif bool(row.get("bear_aligned")):
        reasons.append("均線空頭排列 (Close < MA5 < MA20 < MA60) ✓")

    return reasons
