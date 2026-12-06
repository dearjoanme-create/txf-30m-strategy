"""TXF 30m 5/20/60MA + ATR trend strategy backtesting and Discord alerting package."""

from .indicators import compute_indicators
from .strategy import (
    STRATEGY_PRIMARY,
    STRATEGY_TRIPLE_MA,
    STRATEGY_TRIPLE_MA_ALIGNED,
    evaluate_signals,
)
from .backtest import BacktestConfig, BacktestResult, run_backtest

__all__ = [
    "compute_indicators",
    "STRATEGY_PRIMARY",
    "STRATEGY_TRIPLE_MA",
    "STRATEGY_TRIPLE_MA_ALIGNED",
    "evaluate_signals",
    "BacktestConfig",
    "BacktestResult",
    "run_backtest",
]
