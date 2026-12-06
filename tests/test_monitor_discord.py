"""Unit tests for monitor.py live action decisions, PRICE_ALERTS, and Discord Embed layout."""

from __future__ import annotations

import pandas as pd

from monitor import evaluate_live_decision
from txf_strategy.discord_notifier import (
    ACTION_BUY_LONG,
    ACTION_EXIT_LONG,
    ACTION_SELL_SHORT,
    ACTION_WAIT,
    build_discord_payload,
    check_price_alerts,
    parse_price_alerts,
)
from txf_strategy.strategy import STRATEGY_PRIMARY


def _make_flat_base(n: int = 30, level: float = 40000.0) -> list[tuple[float, float, float, float]]:
    rows = []
    for i in range(n):
        c = level + (i % 2) * 1.0
        rows.append((c, c + 10.0, c - 10.0, c))
    return rows


def _rows_to_df(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    ts = pd.date_range("2026-12-01 09:00", periods=len(rows), freq="30min", tz="Asia/Taipei")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"]).assign(
        timestamp=ts,
        session="day",
    )


def test_parse_and_check_price_alerts():
    rules = parse_price_alerts(">=41500:突破壓力, <=40000:跌破支撐; 40800:整數關卡, above:42000")
    assert len(rules) == 4
    assert rules[0].operator == ">=" and rules[0].price == 41500.0 and rules[0].label == "突破壓力"
    assert rules[1].operator == "<=" and rules[1].price == 40000.0 and rules[1].label == "跌破支撐"
    assert rules[2].operator == "touch" and rules[2].price == 40800.0
    assert rules[3].operator == ">=" and rules[3].price == 42000.0

    hits = check_price_alerts(rules, bar_high=41600.0, bar_low=40750.0, bar_close=41550.0, prev_close=40700.0)
    assert len(hits) == 2
    assert any("突破壓力" in h for h in hits)
    assert any("整數關卡" in h for h in hits)


def test_monitor_buy_long_and_discord_card_layout():
    rows = _make_flat_base(30, 40000.0)
    # Latest closed bar breaks out upward with expanding range -> BUY LONG
    rows.append((40000.0, 40250.0, 39990.0, 40220.0))
    df = _rows_to_df(rows)

    decision = evaluate_live_decision(
        df,
        strategy=STRATEGY_PRIMARY,
        stop_loss_pct=0.01,
        price_alerts_spec=">=40200:突破前高",
    )
    assert decision.action == ACTION_BUY_LONG
    assert decision.should_notify is True
    assert decision.long_protection_price == round(40220.0 * 0.99, 2)
    assert decision.short_protection_price == round(40220.0 * 1.01, 2)
    assert len(decision.triggered_price_alerts) == 1

    payload = build_discord_payload(decision)
    # Top content & embed title MUST prominently show recommended action, order price, and stop-loss price
    assert ACTION_BUY_LONG in payload["content"]
    assert "下單價格" in payload["content"]
    assert "停損價格" in payload["content"]
    embed = payload["embeds"][0]
    assert ACTION_BUY_LONG in embed["title"]
    field_names = [f["name"] for f in embed["fields"]]
    assert any("建議執行動作" in n for n in field_names)
    assert any("下單價格" in n for n in field_names)
    assert any("停損價格" in n for n in field_names)
    assert any("20MA 出場價" in n for n in field_names)
    assert any("觸發原因" in n for n in field_names)


def test_monitor_stop_loss_exit_long_notification():
    rows = _make_flat_base(30, 40000.0)
    # Bar 30: Long entry signal
    rows.append((40000.0, 40250.0, 39990.0, 40220.0))
    # Bar 31: Entered at 40250 open -> 1% stop = 39847.5; intrabar plunges to 39700 then bounces to 40100
    rows.append((40250.0, 40260.0, 39700.0, 40100.0))
    df = _rows_to_df(rows)

    decision = evaluate_live_decision(df, strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01)
    assert decision.action == ACTION_EXIT_LONG
    assert decision.should_notify is True
    assert any("交易保護價" in r for r in decision.reasons)


def test_monitor_sell_short_and_wait_decisions():
    # Sell short breakdown
    rows_short = _make_flat_base(30, 40000.0)
    rows_short.append((40000.0, 40010.0, 39750.0, 39780.0))
    dec_short = evaluate_live_decision(_rows_to_df(rows_short), strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01)
    assert dec_short.action == ACTION_SELL_SHORT
    assert dec_short.should_notify is True

    # Flat quiet market -> WAIT (should_notify=False unless price alert or notify_on_hold)
    rows_flat = _make_flat_base(32, 40000.0)
    dec_wait = evaluate_live_decision(_rows_to_df(rows_flat), strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01)
    assert dec_wait.action == ACTION_WAIT
    assert dec_wait.should_notify is False

    # Same quiet market with triggered price alert -> still WAIT but should_notify=True
    dec_alert = evaluate_live_decision(
        _rows_to_df(rows_flat),
        strategy=STRATEGY_PRIMARY,
        stop_loss_pct=0.01,
        price_alerts_spec="40000:關鍵整數價",
    )
    assert dec_alert.action == ACTION_WAIT
    assert dec_alert.should_notify is True
    assert len(dec_alert.triggered_price_alerts) == 1


def test_append_signal_log_and_deduplication(tmp_path):
    from datetime import datetime
    from monitor import append_signal_log
    from txf_strategy.data_loader import TW_TZ

    rows = _make_flat_base(30, 40000.0)
    rows.append((40000.0, 40250.0, 39990.0, 40220.0))
    dec = evaluate_live_decision(_rows_to_df(rows), strategy=STRATEGY_PRIMARY, stop_loss_pct=0.01)

    log_path = tmp_path / "signal_history.csv"
    now_tw = datetime(2026, 12, 6, 16, 0, tzinfo=TW_TZ)
    assert append_signal_log(log_path, dec, now_tw) is True
    # Identical bar + action + alerts should be deduplicated
    assert append_signal_log(log_path, dec, now_tw) is False

    logged = pd.read_csv(log_path)
    assert len(logged) == 1
    assert logged.iloc[0]["action"] == ACTION_BUY_LONG
    assert float(logged.iloc[0]["ref_price"]) == 40220.0

