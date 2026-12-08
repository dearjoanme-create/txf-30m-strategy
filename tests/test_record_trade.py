"""Unit tests for record_trade.py manual trade journal (both Discord-only & local CSV modes)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from record_trade import build_trade_record_discord_payload, record_trade_entry
from txf_strategy.data_loader import TW_TZ


def test_record_open_close_and_note_flow(tmp_path):
    log_path = tmp_path / "my_trades.csv"
    t1 = datetime(2026, 12, 7, 9, 30, tzinfo=TW_TZ)
    t2 = datetime(2026, 12, 7, 11, 30, tzinfo=TW_TZ)

    # 1. Open TMF 1 lot long at 40,700 -> auto 1% stop = 40,293.0
    rec_open = record_trade_entry(
        log_path=log_path,
        action="買進做多",
        contract_type="TMF",
        lots=1,
        order_price=40700.0,
        note="依 30分K 次策略加強版進場",
        now_tw=t1,
    )
    assert rec_open["row"]["stop_loss_price"] == "40293.0"
    payload_open = build_trade_record_discord_payload(rec_open)
    assert "下單 `40,700`" in payload_open["content"]
    assert "停損 `40,293`" in payload_open["content"]

    # 2. Close TMF 1 lot long at 41,000 without re-typing order_price -> auto matches 40,700
    # Gross = +300 pts * 10 = +3,000 TWD; default TMF fee = 50 TWD -> Net = +2,950 TWD
    rec_close = record_trade_entry(
        log_path=log_path,
        action="多單平倉",
        contract_type="TMF",
        lots=1,
        exit_price=41000.0,
        note="20MA 轉向下彎獲利出場",
        now_tw=t2,
    )
    assert rec_close["gross_pnl_pts"] == 300.0
    assert rec_close["net_pnl_twd"] == 2950.0
    assert rec_close["cum_net_pnl_twd"] == 2950.0
    assert rec_close["est_equity_twd"] == 302950.0

    # 3. Free-form journal note preserves cumulative PnL
    rec_note = record_trade_entry(
        log_path=log_path,
        action="交易筆記",
        contract_type="TMF",
        lots=1,
        note="下午盤震盪觀望，不追單",
        now_tw=t2,
    )
    assert rec_note["cum_net_pnl_twd"] == 2950.0

    df = pd.read_csv(log_path)
    assert len(df) == 3
    assert list(df["action"]) == ["買進做多", "多單平倉", "交易筆記"]


def test_discord_only_private_mode_writes_no_file():
    t1 = datetime(2026, 12, 8, 9, 30, tzinfo=TW_TZ)
    rec = record_trade_entry(
        log_path=None,
        action="空單回補",
        contract_type="TMF",
        lots=1,
        order_price=40233.0,
        exit_price=38633.0,
        note="20MA 轉向回補",
        now_tw=t1,
    )
    assert rec["discord_only"] is True
    assert rec["gross_pnl_pts"] == 1600.0
    assert rec["net_pnl_twd"] == 15950.0
    assert rec["cum_net_pnl_twd"] is None

    payload = build_trade_record_discord_payload(rec)
    assert "不寫入公開 Repo" in payload["embeds"][0]["footer"]["text"]
    assert "+15,950" in payload["content"]
