#!/usr/bin/env python3
"""Run complete TXF 30m strategy backtest, 60-trading-day ^TWII analysis,
TAIFEX archive accumulation, cross-validation, and per-trade CSV export.

Outputs:
- data/taifex_tx_30m_history.csv   (accumulated TAIFEX full-session 30m bars, rolling up to 60 trading days)
- data/taifex_rollovers.json       (rollover basis gap metadata)
- data/twii_60td_30m.csv           (~60-trading-day ^TWII 30m bars)
- reports/backtest_summary.json
- reports/backtest_report.md
- reports/equity_curves.png
- reports/trades/*.csv             (detailed per-trade entry/exit logs)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from txf_strategy.backtest import BacktestConfig, BacktestResult, run_backtest
from txf_strategy.data_loader import (
    fetch_yahoo_twii_30m,
    fetch_yahoo_wtx_30m,
    filter_day_session,
    update_taifex_archive,
)
from txf_strategy.strategy import (
    STRATEGY_LABELS,
    STRATEGY_PRIMARY,
    STRATEGY_TRIPLE_MA,
    STRATEGY_TRIPLE_MA_ALIGNED,
)
from txf_strategy.validation import cross_validate_taifex_vs_yahoo


def _format_metrics_row(label: str, res: BacktestResult) -> Dict[str, object]:
    m = res.metrics
    return {
        "label": label,
        "strategy": res.config.strategy,
        "stop_rule": res.config.stop_label(),
        **m,
    }


def _to_markdown_table(rows: List[Dict[str, object]], columns: List[Tuple[str, str]]) -> str:
    header = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for r in rows:
        vals = []
        for key, _ in columns:
            v = r.get(key, "")
            if isinstance(v, float):
                vals.append(f"{v:,.2f}")
            elif isinstance(v, int):
                vals.append(f"{v:,}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def export_trades_csv(res: BacktestResult, out_path: Path) -> None:
    """Export detailed per-trade round-trip log with cumulative PnL to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    cum_pts = 0.0
    pv = res.config.point_value_twd
    for idx, t in enumerate(res.trades, start=1):
        cum_pts += t.net_pnl_pts
        rows.append(
            {
                "trade_no": idx,
                "direction": t.direction,
                "side": t.side_label,
                "signal_time": pd.Timestamp(t.signal_time).isoformat(),
                "entry_time": pd.Timestamp(t.entry_time).isoformat(),
                "entry_price": round(t.entry_price, 2),
                "stop_price": "" if t.stop_price is None else round(t.stop_price, 2),
                "exit_time": pd.Timestamp(t.exit_time).isoformat(),
                "exit_price": round(t.exit_price, 2),
                "exit_reason": t.exit_reason,
                "gross_pnl_pts": round(t.gross_pnl_pts, 2),
                "cost_pts": round(t.cost_pts, 2),
                "net_pnl_pts": round(t.net_pnl_pts, 2),
                "net_pnl_twd": round(t.net_pnl_pts * pv, 0),
                "cum_net_pnl_pts": round(cum_pts, 2),
                "holding_bars": t.holding_bars,
                "entry_contract": t.entry_contract or "",
                "exit_contract": t.exit_contract or "",
            }
        )
    cols = [
        "trade_no",
        "direction",
        "side",
        "signal_time",
        "entry_time",
        "entry_price",
        "stop_price",
        "exit_time",
        "exit_price",
        "exit_reason",
        "gross_pnl_pts",
        "cost_pts",
        "net_pnl_pts",
        "net_pnl_twd",
        "cum_net_pnl_pts",
        "holding_bars",
        "entry_contract",
        "exit_contract",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(out_path, index=False)


def _generate_charts(
    full_results: Dict[str, BacktestResult],
    sens_results: Dict[str, BacktestResult],
    twii_results: Dict[str, BacktestResult],
    val_merged: pd.DataFrame,
    taifex_tdays: int,
    twii_tdays: int,
    out_path: Path,
) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(4, 1, figsize=(12, 17), constrained_layout=True)

    colors = {
        STRATEGY_PRIMARY: "#2563EB",
        STRATEGY_TRIPLE_MA: "#16A34A",
        STRATEGY_TRIPLE_MA_ALIGNED: "#EA580C",
    }
    short_names = {
        STRATEGY_PRIMARY: "Primary: 20MA + ATR (1% SL)",
        STRATEGY_TRIPLE_MA: "Secondary: 5/20/60MA Sync + ATR (1% SL)",
        STRATEGY_TRIPLE_MA_ALIGNED: "Secondary+: 5/20/60MA Aligned + ATR (1% SL)",
    }

    # Panel 1: TAIFEX Full-Session strategy comparison
    ax1 = axes[0]
    for key, res in full_results.items():
        eq = res.equity_curve
        if not eq.empty:
            ax1.plot(
                range(len(eq)),
                eq["equity_pts"],
                label=f"{short_names[key]} ({res.metrics['net_pnl_pts']:+.1f} pts)",
                color=colors.get(key),
                linewidth=1.8,
            )
    ax1.axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax1.set_title(f"TAIFEX {taifex_tdays}-Trading-Day Full-Session TXF 30m: Strategy Equity Curves (Net of 3 pts RT Cost)")
    ax1.set_ylabel("Cumulative Net PnL (pts)")
    ax1.set_xlabel("30m Bar Index")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=9)

    # Panel 2: Stop-loss sensitivity on Primary strategy (TAIFEX)
    ax2 = axes[1]
    for label, res in sens_results.items():
        eq = res.equity_curve
        if not eq.empty:
            lw = 2.4 if label == "1.0%" else 1.4
            disp_label = "No SL" if label == "無停損" else label
            ax2.plot(
                range(len(eq)),
                eq["equity_pts"],
                label=f"SL {disp_label} ({res.metrics['net_pnl_pts']:+.1f} pts, MDD {res.metrics['max_drawdown_pts']:.0f})",
                linewidth=lw,
            )
    ax2.axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax2.set_title("Primary Strategy (20MA + ATR): Stop-Loss Sensitivity Comparison (TAIFEX Full-Session)")
    ax2.set_ylabel("Cumulative Net PnL (pts)")
    ax2.set_xlabel("30m Bar Index")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=9, ncol=2)

    # Panel 3: ~60-Trading-Day ^TWII 30m strategy equity curves
    ax3 = axes[2]
    for key, res in twii_results.items():
        eq = res.equity_curve
        if not eq.empty:
            ax3.plot(
                range(len(eq)),
                eq["equity_pts"],
                label=f"{short_names[key]} ({res.metrics['net_pnl_pts']:+.1f} pts, PF {res.metrics['profit_factor']:.2f})",
                color=colors.get(key),
                linewidth=1.8,
            )
    ax3.axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax3.set_title(f"Yahoo ^TWII {twii_tdays}-Trading-Day 30m Benchmark: Strategy Equity Curves (1% SL, Net of 3 pts RT Cost)")
    ax3.set_ylabel("Cumulative Net PnL (pts)")
    ax3.set_xlabel("30m Bar Index")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="best", fontsize=9)

    # Panel 4: TAIFEX vs Yahoo WTX& 30m cross-validation
    ax4 = axes[3]
    if not val_merged.empty:
        x = range(len(val_merged))
        ax4.plot(x, val_merged["close_taifex"], label="TAIFEX Tick-Synthesized 30m Close", color="#0F172A", linewidth=1.8)
        ax4.plot(x, val_merged["close_yahoo"], label="Yahoo TW WTX& 30m Close", color="#EF4444", linestyle="--", linewidth=1.2)
        ax4.set_title(f"Cross-Validation: TAIFEX Official Ticks vs Yahoo TW WTX& ({len(val_merged)} Overlapping 30m Bars)")
        ax4.set_ylabel("Index Points")
        ax4.set_xlabel("Overlapping 30m Bar Index")
        ax4.grid(alpha=0.25)
        ax4.legend(loc="best", fontsize=9)
    else:
        ax4.text(0.5, 0.5, "No overlapping bars", ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TXF 30m backtest, archive update, and 60-trading-day reports")
    parser.add_argument(
        "--max-archive-days",
        type=int,
        default=60,
        help="Maximum rolling trading days kept in data/taifex_tx_30m_history.csv (default: 60)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    data_dir = REPO_ROOT / "data"
    reports_dir = REPO_ROOT / "reports"
    trades_dir = reports_dir / "trades"
    data_dir.mkdir(parents=True, exist_ok=True)
    trades_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/4 Updating TAIFEX official TX 30m archive (rolling up to {args.max_archive_days} trading days)...")
    taifex_full, rollovers = update_taifex_archive(
        archive_csv=data_dir / "taifex_tx_30m_history.csv",
        rollovers_json=data_dir / "taifex_rollovers.json",
        cache_dir=data_dir / "raw",
        max_trading_days=args.max_archive_days,
    )
    taifex_day = filter_day_session(taifex_full)
    taifex_tdays = int(taifex_full["trading_date"].nunique())
    print(
        f"    TAIFEX Full-Session: {len(taifex_full)} bars ({taifex_tdays} trading days: "
        f"{taifex_full['trading_date'].iloc[0]} ~ {taifex_full['trading_date'].iloc[-1]}), "
        f"Day-Only: {len(taifex_day)} bars, Rollovers: {len(rollovers)}"
    )
    for rv in rollovers:
        print(
            f"    Rollover: {rv.trading_date} ({rv.session}) "
            f"{rv.old_contract} ({rv.old_price}) -> {rv.new_contract} ({rv.new_price}), "
            f"basis_gap={rv.basis_gap:+.2f} pts"
        )

    print("2/4 Fetching Yahoo TW WTX& 30m K-lines for cross-validation...")
    yahoo_wtx = fetch_yahoo_wtx_30m(drop_unclosed=False)
    print(f"    Yahoo WTX& 30m: {len(yahoo_wtx)} bars ({yahoo_wtx['timestamp'].iloc[0]} ~ {yahoo_wtx['timestamp'].iloc[-1]})")
    val_summary = cross_validate_taifex_vs_yahoo(taifex_full, yahoo_wtx, strategy=STRATEGY_PRIMARY)
    print(
        f"    Cross-Validation ({val_summary.overlap_bars} bars): "
        f"Close MAE={val_summary.close_mae_pts} pts, MaxDiff={val_summary.close_max_diff_pts} pts, "
        f"ExactMatch={val_summary.exact_close_match_pct}%, Corr={val_summary.close_corr}, "
        f"SignalAgree={val_summary.signal_agreement_pct}%"
    )

    print("3/4 Fetching Yahoo Finance ^TWII ~60-trading-day 30m K-lines and saving CSV snapshot...")
    twii_60d = fetch_yahoo_twii_30m()
    twii_tdays = int(twii_60d["trading_date"].nunique())
    twii_out = twii_60d.copy()
    twii_out["timestamp"] = twii_out["timestamp"].apply(lambda t: pd.Timestamp(t).isoformat())
    twii_out.to_csv(data_dir / "twii_60td_30m.csv", index=False)
    print(
        f"    ^TWII 30m: {len(twii_60d)} bars ({twii_tdays} trading days: "
        f"{twii_60d['trading_date'].iloc[0]} ~ {twii_60d['trading_date'].iloc[-1]})"
    )

    print("4/4 Running backtests, sensitivity comparisons, and exporting trade CSVs...")
    strategies = [STRATEGY_PRIMARY, STRATEGY_TRIPLE_MA, STRATEGY_TRIPLE_MA_ALIGNED]
    strat_slugs = {
        STRATEGY_PRIMARY: "primary",
        STRATEGY_TRIPLE_MA: "triple_ma",
        STRATEGY_TRIPLE_MA_ALIGNED: "triple_aligned",
    }

    # A. Core 3 strategies on TAIFEX Full-Session (1% protection stop)
    full_results: Dict[str, BacktestResult] = {}
    core_rows: List[Dict[str, object]] = []
    for strat in strategies:
        res = run_backtest(
            taifex_full,
            BacktestConfig(strategy=strat, stop_loss_pct=0.01, round_trip_cost_pts=3.0, use_adjusted_prices=True),
        )
        full_results[strat] = res
        core_rows.append(_format_metrics_row(STRATEGY_LABELS[strat], res))
        export_trades_csv(res, trades_dir / f"taifex_full_{strat_slugs[strat]}_1pct.csv")

    # B. Core 3 strategies on ~60-Trading-Day ^TWII 30m (1% protection stop)
    twii_results: Dict[str, BacktestResult] = {}
    twii_core_rows: List[Dict[str, object]] = []
    for strat in strategies:
        res = run_backtest(
            twii_60d,
            BacktestConfig(strategy=strat, stop_loss_pct=0.01, round_trip_cost_pts=3.0, use_adjusted_prices=False),
        )
        twii_results[strat] = res
        twii_core_rows.append(_format_metrics_row(STRATEGY_LABELS[strat], res))
        export_trades_csv(res, trades_dir / f"twii_60td_{strat_slugs[strat]}_1pct.csv")

    # C. Stop-loss sensitivity on TAIFEX Full-Session & ^TWII ~60-Trading-Day
    stop_variants = [
        ("0.5%", dict(stop_loss_pct=0.005, atr_stop_mult=None)),
        ("1.0%", dict(stop_loss_pct=0.010, atr_stop_mult=None)),
        ("1.5%", dict(stop_loss_pct=0.015, atr_stop_mult=None)),
        ("2.0%", dict(stop_loss_pct=0.020, atr_stop_mult=None)),
        ("2x ATR", dict(stop_loss_pct=None, atr_stop_mult=2.0)),
        ("無停損", dict(stop_loss_pct=None, atr_stop_mult=None)),
    ]
    sens_primary_results: Dict[str, BacktestResult] = {}
    sens_primary_rows: List[Dict[str, object]] = []
    sens_triple_aligned_rows: List[Dict[str, object]] = []
    sens_twii_primary_rows: List[Dict[str, object]] = []
    sens_twii_aligned_rows: List[Dict[str, object]] = []

    for sl_label, sl_kwargs in stop_variants:
        res_p = run_backtest(
            taifex_full,
            BacktestConfig(strategy=STRATEGY_PRIMARY, round_trip_cost_pts=3.0, use_adjusted_prices=True, **sl_kwargs),
        )
        sens_primary_results[sl_label] = res_p
        sens_primary_rows.append(_format_metrics_row(f"主策略 / {sl_label}", res_p))

        res_ta = run_backtest(
            taifex_full,
            BacktestConfig(strategy=STRATEGY_TRIPLE_MA_ALIGNED, round_trip_cost_pts=3.0, use_adjusted_prices=True, **sl_kwargs),
        )
        sens_triple_aligned_rows.append(_format_metrics_row(f"次策略加強版 / {sl_label}", res_ta))

        res_tw_p = run_backtest(
            twii_60d,
            BacktestConfig(strategy=STRATEGY_PRIMARY, round_trip_cost_pts=3.0, use_adjusted_prices=False, **sl_kwargs),
        )
        sens_twii_primary_rows.append(_format_metrics_row(f"^TWII 主策略 / {sl_label}", res_tw_p))

        res_tw_ta = run_backtest(
            twii_60d,
            BacktestConfig(strategy=STRATEGY_TRIPLE_MA_ALIGNED, round_trip_cost_pts=3.0, use_adjusted_prices=False, **sl_kwargs),
        )
        sens_twii_aligned_rows.append(_format_metrics_row(f"^TWII 次策略加強版 / {sl_label}", res_tw_ta))

    # D. Cross-dataset comparison
    datasets = [
        (f"TAIFEX 全盤 ({taifex_tdays} 交易日)", taifex_full, True),
        (f"TAIFEX 純日盤 ({taifex_tdays} 交易日)", taifex_day, True),
        ("Yahoo WTX& 全盤近期 30分K", yahoo_wtx, False),
        (f"Yahoo ^TWII ({twii_tdays} 交易日 30分K)", twii_60d, False),
    ]
    dataset_rows: List[Dict[str, object]] = []
    for ds_label, ds_df, use_adj in datasets:
        for strat in strategies:
            res = run_backtest(
                ds_df,
                BacktestConfig(strategy=strat, stop_loss_pct=0.01, round_trip_cost_pts=3.0, use_adjusted_prices=use_adj),
            )
            short_s = {
                STRATEGY_PRIMARY: "主策略(20MA+ATR)",
                STRATEGY_TRIPLE_MA: "次策略(三線同步)",
                STRATEGY_TRIPLE_MA_ALIGNED: "次策略加強版(多空排列)",
            }[strat]
            dataset_rows.append(
                {
                    "dataset": ds_label,
                    "bars": len(ds_df),
                    **_format_metrics_row(short_s, res),
                }
            )

    # Generate visual chart
    chart_path = reports_dir / "equity_curves.png"
    _generate_charts(
        full_results,
        sens_primary_results,
        twii_results,
        val_summary.merged_df,
        taifex_tdays=taifex_tdays,
        twii_tdays=twii_tdays,
        out_path=chart_path,
    )

    # Save structured JSON summary
    summary = {
        "taifex_full_meta": {
            "bars": int(len(taifex_full)),
            "trading_days": taifex_tdays,
            "archive_cap_trading_days": args.max_archive_days,
            "start_date": str(taifex_full["trading_date"].iloc[0]),
            "end_date": str(taifex_full["trading_date"].iloc[-1]),
            "start_ts": str(taifex_full["timestamp"].iloc[0]),
            "end_ts": str(taifex_full["timestamp"].iloc[-1]),
            "day_bars": int(len(taifex_day)),
            "night_bars": int(len(taifex_full) - len(taifex_day)),
            "rollovers": [asdict(r) for r in rollovers],
        },
        "yahoo_wtx_meta": {
            "bars": int(len(yahoo_wtx)),
            "start_ts": str(yahoo_wtx["timestamp"].iloc[0]),
            "end_ts": str(yahoo_wtx["timestamp"].iloc[-1]),
        },
        "twii_60d_meta": {
            "bars": int(len(twii_60d)),
            "trading_days": twii_tdays,
            "start_date": str(twii_60d["trading_date"].iloc[0]),
            "end_date": str(twii_60d["trading_date"].iloc[-1]),
            "start_ts": str(twii_60d["timestamp"].iloc[0]),
            "end_ts": str(twii_60d["timestamp"].iloc[-1]),
        },
        "cross_validation": val_summary.to_dict(),
        "core_strategies_taifex_full": core_rows,
        "core_strategies_twii_60td": twii_core_rows,
        "stop_loss_sensitivity_primary": sens_primary_rows,
        "stop_loss_sensitivity_triple_aligned": sens_triple_aligned_rows,
        "stop_loss_sensitivity_twii_primary": sens_twii_primary_rows,
        "stop_loss_sensitivity_twii_triple_aligned": sens_twii_aligned_rows,
        "cross_dataset_comparison": dataset_rows,
    }
    (reports_dir / "backtest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metric_cols = [
        ("label", "策略 / 參數"),
        ("total_trades", "交易次數"),
        ("win_rate_pct", "勝率(%)"),
        ("net_pnl_pts", "淨損益(點)"),
        ("net_pnl_twd", "大台淨損益(元)"),
        ("profit_factor", "獲利因子"),
        ("payoff_ratio", "盈虧比"),
        ("max_drawdown_pts", "最大回撤(點)"),
        ("stop_loss_count", "停損次數"),
        ("avg_holding_bars", "平均持有K數"),
    ]
    ds_cols = [
        ("dataset", "資料集"),
        ("bars", "K棒數"),
        ("label", "策略"),
        ("total_trades", "次數"),
        ("win_rate_pct", "勝率(%)"),
        ("net_pnl_pts", "淨損益(點)"),
        ("profit_factor", "PF"),
        ("max_drawdown_pts", "MDD(點)"),
        ("stop_loss_count", "停損次"),
    ]

    md_lines = [
        "# TXF 30分K 5/20/60MA + ATR 趨勢策略完整回測報告",
        "",
        "## 1. 資料範圍、歷史累積與換月紀錄",
        f"- **TAIFEX 官方逐筆合成全盤 30分K（持續累積上限 {args.max_archive_days} 交易日）**：目前累積 `{taifex_tdays}` 個交易日，共 `{len(taifex_full)}` 根 K 棒（日盤 `{len(taifex_day)}` 根 ＋ 夜盤 `{len(taifex_full) - len(taifex_day)}` 根），涵蓋 `{taifex_full['trading_date'].iloc[0]}` ～ `{taifex_full['trading_date'].iloc[-1]}`（存於 `data/taifex_tx_30m_history.csv`）。",
        f"- **Yahoo Finance ^TWII 近 60 交易日 30分K**：共 `{twii_tdays}` 個交易日、`{len(twii_60d)}` 根 K 棒（`{twii_60d['trading_date'].iloc[0]}` ～ `{twii_60d['trading_date'].iloc[-1]}`，存於 `data/twii_60td_30m.csv`）。",
        f"- **Yahoo 股市 WTX& 30分K**：共 `{len(yahoo_wtx)}` 根 K 棒（`{yahoo_wtx['timestamp'].iloc[0]}` ～ `{yahoo_wtx['timestamp'].iloc[-1]}`）。",
        "- **交易成本與執行假設**：嚴格收盤確認訊號 → 次棒開盤進場，每筆來回扣除 **3 點**（大台 1 點 = NT\\$200），盤中觸及停損價採保守跳空成交價。",
        "- **逐筆交易明細**：已匯出至 `reports/trades/`（含 TAIFEX 全盤與 `^TWII` 近 60 交易日各策略逐筆進出場價與損益 CSV）。",
        "",
        "### 換月處理 (Panama Back-Adjusted Continuous)",
    ]
    if rollovers:
        for rv in rollovers:
            md_lines.append(
                f"- `{rv.trading_date}` ({rv.session})：`{rv.old_contract}` (`{rv.old_price:,.1f}`) → `{rv.new_contract}` (`{rv.new_price:,.1f}`)，換月價差 `{rv.basis_gap:+.1f}` 點（歷史指標與回測價格已回溯調整消除換月跳空失真）。"
            )
    else:
        md_lines.append("- 本回測區間無換月事件。")

    md_lines += [
        "",
        "## 2. TAIFEX vs Yahoo WTX& 30分K 交叉驗證",
        f"- 重疊區間：`{val_summary.overlap_start}` ～ `{val_summary.overlap_end}`（共 `{val_summary.overlap_bars}` 根重疊 30分K）",
        f"- 收盤價完全一致率：**{val_summary.exact_close_match_pct:.2f}%**",
        f"- 收盤價平均絕對誤差 (MAE)：**{val_summary.close_mae_pts:.3f} 點**（最大差異 `{val_summary.close_max_diff_pts:.2f}` 點）",
        f"- 開/高/低 MAE：`O={val_summary.open_mae_pts:.3f}` / `H={val_summary.high_mae_pts:.3f}` / `L={val_summary.low_mae_pts:.3f}` 點",
        f"- 收盤價相關係數：**{val_summary.close_corr:.6f}**",
        f"- 主策略進場訊號一致率：**{val_summary.signal_agreement_pct:.2f}%**（做多 `{val_summary.long_signal_agreement_pct:.2f}%` / 做空 `{val_summary.short_signal_agreement_pct:.2f}%`）",
        "",
        f"## 3. TAIFEX 全盤 30分K 回測（{taifex_tdays} 交易日，1% 交易保護價）",
        _to_markdown_table(core_rows, metric_cols),
        "",
        "### 停損敏感度對照（TAIFEX 全盤：主策略）",
        _to_markdown_table(sens_primary_rows, metric_cols),
        "",
        "### 停損敏感度對照（TAIFEX 全盤：次策略加強版）",
        _to_markdown_table(sens_triple_aligned_rows, metric_cols),
        "",
        f"## 4. Yahoo ^TWII 近 60 交易日 30分K 詳細回測（{twii_tdays} 交易日，1% 交易保護價）",
        _to_markdown_table(twii_core_rows, metric_cols),
        "",
        "### 停損敏感度對照（^TWII 近 60 交易日：主策略）",
        _to_markdown_table(sens_twii_primary_rows, metric_cols),
        "",
        "### 停損敏感度對照（^TWII 近 60 交易日：次策略加強版）",
        _to_markdown_table(sens_twii_aligned_rows, metric_cols),
        "",
        "## 5. 全盤 vs 純日盤 vs Yahoo WTX& vs 近 60 交易日 ^TWII 總覽（1% 保護價）",
        _to_markdown_table(dataset_rows, ds_cols),
        "",
        "## 6. 績效與驗證圖表",
        "![Equity Curves & Cross-Validation](equity_curves.png)",
        "",
    ]

    (reports_dir / "backtest_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Done! Archive saved to {data_dir}, reports & trade CSVs written to {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
