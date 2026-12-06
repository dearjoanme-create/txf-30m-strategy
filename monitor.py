#!/usr/bin/env python3
"""Real-time TXF 30m K-line monitor and Discord alert runner.

Uses Yahoo TW WTX& 30m API (full session: day 08:45-13:45 + night 15:00-05:00),
replays recent closed 30m bars through the strict no-lookahead strategy engine
to reconstruct active virtual position and protection price, evaluates the latest
closed bar's signal + custom PRICE_ALERTS, and sends a Discord Embed alert.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# Allow running directly as `python monitor.py` without editable install
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from txf_strategy.backtest import BacktestConfig, run_backtest
from txf_strategy.data_loader import TW_TZ, fetch_yahoo_wtx_30m
from txf_strategy.discord_notifier import (
    ACTION_BUY_LONG,
    ACTION_COVER_SHORT,
    ACTION_EXIT_LONG,
    ACTION_SELL_SHORT,
    ACTION_WAIT,
    MonitorDecision,
    build_discord_payload,
    check_price_alerts,
    parse_price_alerts,
    send_discord_webhook,
)
from txf_strategy.strategy import (
    STRATEGY_LABELS,
    STRATEGY_PRIMARY,
    STRATEGY_TRIPLE_MA,
    STRATEGY_TRIPLE_MA_ALIGNED,
    build_signal_reasons,
)

STRATEGY_ALIASES = {
    "primary": STRATEGY_PRIMARY,
    STRATEGY_PRIMARY: STRATEGY_PRIMARY,
    "triple_ma": STRATEGY_TRIPLE_MA,
    STRATEGY_TRIPLE_MA: STRATEGY_TRIPLE_MA,
    "triple_ma_aligned": STRATEGY_TRIPLE_MA_ALIGNED,
    STRATEGY_TRIPLE_MA_ALIGNED: STRATEGY_TRIPLE_MA_ALIGNED,
}

SIGNAL_LOG_COLUMNS = [
    "logged_at_tw",
    "bar_timestamp",
    "session",
    "strategy",
    "action",
    "action_detail",
    "ref_price",
    "stop_loss_pct",
    "long_protection_price",
    "short_protection_price",
    "active_protection_price",
    "ma20_exit_price",
    "ma5",
    "ma60",
    "atr",
    "triggered_price_alerts",
    "reasons",
]


def append_signal_log(
    log_path: Path,
    decision: MonitorDecision,
    logged_at_tw: datetime,
) -> bool:
    """Append a dispatched signal record to logs/signal_history.csv with deduplication.

    Returns True if a new row was written, False if an identical (bar_timestamp, action,
    triggered_price_alerts) entry already existed.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    bar_key = decision.bar_timestamp.isoformat()
    alerts_str = " | ".join(decision.triggered_price_alerts)

    if log_path.exists() and log_path.stat().st_size > 0:
        with log_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (
                    row.get("bar_timestamp") == bar_key
                    and row.get("action") == decision.action
                    and row.get("triggered_price_alerts", "") == alerts_str
                ):
                    return False

    write_header = not log_path.exists() or log_path.stat().st_size == 0
    row_data = {
        "logged_at_tw": logged_at_tw.isoformat(timespec="seconds"),
        "bar_timestamp": bar_key,
        "session": decision.session_label,
        "strategy": decision.strategy_name,
        "action": decision.action,
        "action_detail": decision.action_detail,
        "ref_price": round(decision.ref_price, 2),
        "stop_loss_pct": decision.stop_loss_pct,
        "long_protection_price": round(decision.long_protection_price, 2),
        "short_protection_price": round(decision.short_protection_price, 2),
        "active_protection_price": "" if decision.active_protection_price is None else round(decision.active_protection_price, 2),
        "ma20_exit_price": "" if decision.ma20_exit_price is None else round(decision.ma20_exit_price, 2),
        "ma5": "" if decision.ma5 is None else round(decision.ma5, 2),
        "ma60": "" if decision.ma60 is None else round(decision.ma60, 2),
        "atr": "" if decision.atr is None else round(decision.atr, 2),
        "triggered_price_alerts": alerts_str,
        "reasons": " | ".join(decision.reasons),
    }

    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SIGNAL_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row_data)
    return True


def load_monitor_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_monitor_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_live_decision(
    df: pd.DataFrame,
    strategy: str = STRATEGY_PRIMARY,
    stop_loss_pct: float = 0.01,
    price_alerts_spec: str = "",
    notify_on_hold: bool = False,
) -> MonitorDecision:
    """Evaluate latest closed 30m bar and derive recommended trading action.

    Strict no-lookahead:
    - Replays bars ``0..N-1`` with ``close_at_end=False`` to determine active
      position and whether an intrabar stop-loss occurred on bar ``N-1``.
    - Evaluates bar ``N-1`` close signals to issue the recommended action for
      next-bar open execution.
    """
    if df.empty or len(df) < 25:
        raise ValueError(f"Insufficient 30m bars for indicator calculation: got {len(df)}")

    cfg = BacktestConfig(
        strategy=strategy,
        stop_loss_pct=stop_loss_pct,
        round_trip_cost_pts=3.0,
        use_adjusted_prices=False,
    )
    result = run_backtest(df, config=cfg, close_at_end=False)
    sig_df = result.signals_df
    last = sig_df.iloc[-1]
    prev = sig_df.iloc[-2]
    last_ts = pd.Timestamp(last["timestamp"])

    ref_price = float(last["close"])
    long_prot = round(ref_price * (1.0 - stop_loss_pct), 2)
    short_prot = round(ref_price * (1.0 + stop_loss_pct), 2)

    # Check if an intrabar stop-loss fired during the latest closed bar
    stopped_trade = None
    if result.trades:
        last_trade = result.trades[-1]
        if last_trade.exit_time == last_ts and last_trade.exit_reason == "STOP_LOSS":
            stopped_trade = last_trade

    pos = result.open_position
    pos_before = pos.direction if pos is not None else (stopped_trade.direction if stopped_trade else 0)
    entry_cost = pos.entry_price if pos is not None else (stopped_trade.entry_price if stopped_trade else None)
    active_prot = pos.stop_price if pos is not None else (stopped_trade.stop_price if stopped_trade else None)

    long_entry = bool(last["long_entry"])
    short_entry = bool(last["short_entry"])
    long_exit = bool(last["long_exit"])
    short_exit = bool(last["short_exit"])

    reasons = build_signal_reasons(last, strategy=strategy)
    action = ACTION_WAIT
    action_detail = "目前無進出場訊號，維持觀望"
    pos_after_expected = pos.direction if pos is not None else 0
    signal_triggered = False

    if stopped_trade is not None:
        signal_triggered = True
        pct_text = f"{stop_loss_pct * 100:.1f}%"
        if stopped_trade.direction == 1:
            reasons.insert(0, f"觸及多單 {pct_text} 交易保護價 ({stopped_trade.stop_price:,.1f}) 停損出場")
            if short_entry:
                action = ACTION_SELL_SHORT
                action_detail = "原多單已觸及保護價停損，收盤同步轉出做空訊號"
                pos_after_expected = -1
                active_prot = short_prot
            else:
                action = ACTION_EXIT_LONG
                action_detail = f"多單觸及 {pct_text} 交易保護價停損，平倉轉空手"
                pos_after_expected = 0
        else:
            reasons.insert(0, f"觸及空單 {pct_text} 交易保護價 ({stopped_trade.stop_price:,.1f}) 停損回補")
            if long_entry:
                action = ACTION_BUY_LONG
                action_detail = "原空單已觸及保護價停損，收盤同步轉出做多訊號"
                pos_after_expected = +1
                active_prot = long_prot
            else:
                action = ACTION_COVER_SHORT
                action_detail = f"空單觸及 {pct_text} 交易保護價停損，回補轉空手"
                pos_after_expected = 0
    elif pos is None:
        if long_entry and not short_entry:
            action = ACTION_BUY_LONG
            action_detail = "收盤確認多方趨勢訊號，建議次棒開盤買進做多"
            pos_after_expected = +1
            active_prot = long_prot
            signal_triggered = True
        elif short_entry and not long_entry:
            action = ACTION_SELL_SHORT
            action_detail = "收盤確認空方趨勢訊號，建議次棒開盤賣出做空"
            pos_after_expected = -1
            active_prot = short_prot
            signal_triggered = True
        else:
            action = ACTION_WAIT
            action_detail = "空手狀態且未達進場門檻，建議空手觀望"
            pos_after_expected = 0
    elif pos.direction == 1:
        if long_exit:
            signal_triggered = True
            exit_why = []
            if bool(last["ma20_down"]):
                exit_why.append("20MA 轉向下彎")
            if bool(last["below_ma20"]):
                exit_why.append("收盤跌破 20MA")
            reasons.insert(0, "觸發多單出場條件：" + "、".join(exit_why))
            if short_entry:
                action = ACTION_SELL_SHORT
                action_detail = "原多單平倉並反手賣出做空"
                pos_after_expected = -1
                active_prot = short_prot
            else:
                action = ACTION_EXIT_LONG
                action_detail = "收盤觸發 20MA 出場條件，建議次棒開盤多單平倉"
                pos_after_expected = 0
        else:
            action = ACTION_WAIT
            action_detail = f"未觸發新訊號（空手者觀望；既有模擬多單續抱，成本 {pos.entry_price:,.1f}）"
            pos_after_expected = +1
    elif pos.direction == -1:
        if short_exit:
            signal_triggered = True
            exit_why = []
            if bool(last["ma20_up"]):
                exit_why.append("20MA 轉向上彎")
            if bool(last["above_ma20"]):
                exit_why.append("收盤站回 20MA")
            reasons.insert(0, "觸發空單回補條件：" + "、".join(exit_why))
            if long_entry:
                action = ACTION_BUY_LONG
                action_detail = "原空單回補並反手買進做多"
                pos_after_expected = +1
                active_prot = long_prot
            else:
                action = ACTION_COVER_SHORT
                action_detail = "收盤觸發 20MA 出場條件，建議次棒開盤空單回補"
                pos_after_expected = 0
        else:
            action = ACTION_WAIT
            action_detail = f"未觸發新訊號（空手者觀望；既有模擬空單續抱，成本 {pos.entry_price:,.1f}）"
            pos_after_expected = -1

    # Custom PRICE_ALERTS evaluation
    alert_rules = parse_price_alerts(price_alerts_spec)
    triggered_alerts = check_price_alerts(
        alert_rules,
        bar_high=float(last["high"]),
        bar_low=float(last["low"]),
        bar_close=ref_price,
        prev_close=float(prev["close"]),
    )

    # Secondary strategy snapshot (5/20/60MA triple sync + alignment filter)
    if bool(last["triple_aligned_long"]):
        sec_summary = "🟢 三線同步上彎 ＋ 多頭排列 ＋ ATR向上（加強版做多確認）"
    elif bool(last["triple_aligned_short"]):
        sec_summary = "🔴 三線同步下彎 ＋ 空頭排列 ＋ ATR向上（加強版做空確認）"
    elif bool(last["triple_long"]):
        sec_summary = "🟢 5/20/60MA 三線同步上彎 ＋ ATR向上（基本版做多）"
    elif bool(last["triple_short"]):
        sec_summary = "🔴 5/20/60MA 三線同步下彎 ＋ ATR向上（基本版做空）"
    else:
        sec_summary = "⚪ 5/20/60MA 三線尚未同步觸發進場條件"

    session_raw = str(last.get("session", ""))
    session_label = "日盤 (08:45-13:45)" if session_raw == "day" else "夜盤 (15:00-05:00)"

    should_notify = signal_triggered or bool(triggered_alerts) or notify_on_hold

    return MonitorDecision(
        action=action,
        action_detail=action_detail,
        should_notify=should_notify,
        bar_timestamp=last_ts,
        session_label=session_label,
        strategy_name=STRATEGY_LABELS.get(strategy, strategy),
        ref_price=ref_price,
        stop_loss_pct=stop_loss_pct,
        long_protection_price=long_prot,
        short_protection_price=short_prot,
        active_protection_price=active_prot,
        ma20_exit_price=None if pd.isna(last["ma20"]) else float(last["ma20"]),
        ma5=None if pd.isna(last["ma5"]) else float(last["ma5"]),
        ma60=None if pd.isna(last["ma60"]) else float(last["ma60"]),
        atr=None if pd.isna(last["atr"]) else float(last["atr"]),
        ma20_slope=None if pd.isna(last["ma20_slope"]) else float(last["ma20_slope"]),
        atr_slope=None if pd.isna(last["atr_slope"]) else float(last["atr_slope"]),
        position_before=pos_before,
        position_after_expected=pos_after_expected,
        entry_cost_price=entry_cost,
        reasons=reasons,
        secondary_summary=sec_summary,
        triggered_price_alerts=triggered_alerts,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TXF 30m 5/20/60MA + ATR Discord 即時通知監控")
    parser.add_argument(
        "--strategy",
        default=os.getenv("STRATEGY_MODE", "primary"),
        choices=list(STRATEGY_ALIASES.keys()),
        help="策略模式 (預設: primary)",
    )
    parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=float(os.getenv("STOP_LOSS_PCT", "0.01")),
        help="交易保護價比例，例如 0.01 代表 1%% (預設: 0.01)",
    )
    parser.add_argument(
        "--price-alerts",
        default=os.getenv("PRICE_ALERTS", ""),
        help="自訂到點通知價位，例如 '>=41500:突破壓力,<=40000:跌破支撐'",
    )
    parser.add_argument(
        "--notify-on-hold",
        action="store_true",
        default=os.getenv("NOTIFY_ON_HOLD", "false").lower() in ("1", "true", "yes"),
        help="無進出場訊號時也發送空手觀望/續抱狀態卡片",
    )
    parser.add_argument(
        "--force-notify",
        action="store_true",
        help="忽略重複推播去重並強制發送通知（適合手動測試）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="僅印出 Discord Payload JSON，不實際發送 Webhook",
    )
    parser.add_argument(
        "--state-file",
        default=os.getenv("MONITOR_STATE_FILE", "state/monitor_state.json"),
        help="去重狀態檔路徑",
    )
    parser.add_argument(
        "--log-file",
        default=os.getenv("SIGNAL_LOG_FILE", "logs/signal_history.csv"),
        help="即時推播訊號歷史紀錄 CSV 路徑",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    strategy = STRATEGY_ALIASES[args.strategy]
    now_tw = datetime.now(TW_TZ)

    print(f"[{now_tw.strftime('%Y-%m-%d %H:%M:%S %Z')}] Fetching Yahoo TW WTX& 30m K-lines...")
    df = fetch_yahoo_wtx_30m(drop_unclosed=True, now_tw=now_tw)
    if df.empty:
        print("No closed 30m bars available yet; skipping.")
        return 0

    decision = evaluate_live_decision(
        df=df,
        strategy=strategy,
        stop_loss_pct=args.stop_loss_pct,
        price_alerts_spec=args.price_alerts,
        notify_on_hold=args.notify_on_hold or args.force_notify,
    )

    state_path = Path(args.state_file)
    state = load_monitor_state(state_path)
    bar_key = decision.bar_timestamp.isoformat()
    already_sent = (
        state.get("last_notified_bar") == bar_key
        and state.get("last_action") == decision.action
        and state.get("last_alerts") == decision.triggered_price_alerts
    )

    payload = build_discord_payload(decision)

    print(
        f"Latest closed bar: {bar_key} | Close={decision.ref_price:,.1f} | "
        f"Action={decision.action} | ShouldNotify={decision.should_notify} | AlreadySent={already_sent}"
    )

    if args.dry_run:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if not decision.should_notify:
        print("No actionable signal or price alert triggered; skipping Discord push.")
        return 0

    if already_sent and not args.force_notify:
        print(f"Bar {bar_key} already notified with identical action/alerts; deduplicating.")
        return 0

    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        print("ERROR: DISCORD_WEBHOOK_URL environment variable is not set.", file=sys.stderr)
        return 1

    send_discord_webhook(webhook_url, payload)
    save_monitor_state(
        state_path,
        {
            "last_notified_bar": bar_key,
            "last_action": decision.action,
            "last_alerts": decision.triggered_price_alerts,
            "updated_at_tw": now_tw.isoformat(),
        },
    )
    if args.log_file:
        logged = append_signal_log(Path(args.log_file), decision, now_tw)
        print(f"Signal log {'appended' if logged else 'deduplicated'}: {args.log_file}")
    print(f"Discord notification sent successfully for bar {bar_key} ({decision.action}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
