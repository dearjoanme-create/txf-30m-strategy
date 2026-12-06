"""Cross-validation between TAIFEX tick-synthesized 30m bars and Yahoo TW WTX& 30m bars."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .strategy import STRATEGY_PRIMARY, evaluate_signals


@dataclass(frozen=True)
class ValidationSummary:
    """Quantitative agreement metrics between TAIFEX and Yahoo WTX& 30m feeds."""

    overlap_bars: int
    overlap_start: str
    overlap_end: str
    close_mae_pts: float
    close_max_diff_pts: float
    open_mae_pts: float
    high_mae_pts: float
    low_mae_pts: float
    exact_close_match_pct: float
    close_corr: float
    signal_agreement_pct: float
    long_signal_agreement_pct: float
    short_signal_agreement_pct: float
    merged_df: pd.DataFrame

    def to_dict(self) -> Dict[str, object]:
        return {
            "overlap_bars": self.overlap_bars,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
            "close_mae_pts": self.close_mae_pts,
            "close_max_diff_pts": self.close_max_diff_pts,
            "open_mae_pts": self.open_mae_pts,
            "high_mae_pts": self.high_mae_pts,
            "low_mae_pts": self.low_mae_pts,
            "exact_close_match_pct": self.exact_close_match_pct,
            "close_corr": self.close_corr,
            "signal_agreement_pct": self.signal_agreement_pct,
            "long_signal_agreement_pct": self.long_signal_agreement_pct,
            "short_signal_agreement_pct": self.short_signal_agreement_pct,
        }


def cross_validate_taifex_vs_yahoo(
    taifex_df: pd.DataFrame,
    yahoo_df: pd.DataFrame,
    strategy: str = STRATEGY_PRIMARY,
) -> ValidationSummary:
    """Align TAIFEX 30m bars with Yahoo WTX& 30m bars by (trading_date, bar_time).

    Note:
        TAIFEX records Friday night sessions under the real calendar date
        (Fri 15:00 ~ Sat 05:00 inside Monday's Daily_YYYY_MM_DD.zip), whereas
        Yahoo TW shifts Friday night timestamps to (Mon-1 15:30 ~ Mon 05:00).
        Aligning by ``(trading_date, bar_time)`` matches every single session bar
        1-to-1 regardless of weekend/holiday calendar gaps.
    """
    t_sig = evaluate_signals(taifex_df, strategy=strategy, price_col_prefix="")
    y_sig = evaluate_signals(yahoo_df, strategy=strategy, price_col_prefix="")

    cols = ["trading_date", "bar_time", "session", "open", "high", "low", "close", "long_entry", "short_entry", "long_exit", "short_exit"]
    merged = pd.merge(
        t_sig[cols],
        y_sig[cols],
        on=["trading_date", "bar_time"],
        suffixes=("_taifex", "_yahoo"),
        how="inner",
    )

    if merged.empty:
        return ValidationSummary(
            overlap_bars=0,
            overlap_start="",
            overlap_end="",
            close_mae_pts=0.0,
            close_max_diff_pts=0.0,
            open_mae_pts=0.0,
            high_mae_pts=0.0,
            low_mae_pts=0.0,
            exact_close_match_pct=0.0,
            close_corr=0.0,
            signal_agreement_pct=0.0,
            long_signal_agreement_pct=0.0,
            short_signal_agreement_pct=0.0,
            merged_df=merged,
        )

    merged["close_diff"] = (merged["close_taifex"] - merged["close_yahoo"]).abs()
    merged["open_diff"] = (merged["open_taifex"] - merged["open_yahoo"]).abs()
    merged["high_diff"] = (merged["high_taifex"] - merged["high_yahoo"]).abs()
    merged["low_diff"] = (merged["low_taifex"] - merged["low_yahoo"]).abs()

    # Skip first 20 warmup bars of overlap when checking signal agreement
    sig_slice = merged.iloc[25:] if len(merged) > 30 else merged
    long_agree = (sig_slice["long_entry_taifex"] == sig_slice["long_entry_yahoo"]).mean() * 100.0
    short_agree = (sig_slice["short_entry_taifex"] == sig_slice["short_entry_yahoo"]).mean() * 100.0
    both_agree = (
        (sig_slice["long_entry_taifex"] == sig_slice["long_entry_yahoo"])
        & (sig_slice["short_entry_taifex"] == sig_slice["short_entry_yahoo"])
    ).mean() * 100.0

    corr = float(np.corrcoef(merged["close_taifex"], merged["close_yahoo"])[0, 1]) if len(merged) > 1 else 1.0

    return ValidationSummary(
        overlap_bars=int(len(merged)),
        overlap_start=f"{merged['trading_date'].iloc[0]} {merged['bar_time'].iloc[0]}",
        overlap_end=f"{merged['trading_date'].iloc[-1]} {merged['bar_time'].iloc[-1]}",
        close_mae_pts=round(float(merged["close_diff"].mean()), 3),
        close_max_diff_pts=round(float(merged["close_diff"].max()), 3),
        open_mae_pts=round(float(merged["open_diff"].mean()), 3),
        high_mae_pts=round(float(merged["high_diff"].mean()), 3),
        low_mae_pts=round(float(merged["low_diff"].mean()), 3),
        exact_close_match_pct=round(float((merged["close_diff"] == 0).mean() * 100.0), 2),
        close_corr=round(corr, 6),
        signal_agreement_pct=round(float(both_agree), 2),
        long_signal_agreement_pct=round(float(long_agree), 2),
        short_signal_agreement_pct=round(float(short_agree), 2),
        merged_df=merged,
    )
