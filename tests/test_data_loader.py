"""Unit tests for TAIFEX tick parsing, 30m binning, rollover adjustment, and Yahoo parser."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from txf_strategy.data_loader import (
    TW_TZ,
    build_taifex_continuous_30m,
    filter_day_session,
    parse_taifex_daily_csv_bytes,
    parse_yahoo_wtx_30m_payload,
)


def test_taifex_csv_parsing_and_30m_session_binning():
    csv_text = (
        "成交日期,商品代號,到期月份(週別),成交時間,成交價格,成交數量(B+S),近月價格,遠月價格,開盤集合競價\n"
        "20261203,TX     ,202612     ,150001,40700,4,-,-, \n"
        "20261203,TX     ,202612     ,152959,40750,6,-,-, \n"
        "20261203,TX     ,202612/202701,151000,10,100,40700,40710, \n"
        "20261203,MTX    ,202612     ,151500,40720,10,-,-, \n"
        "20261203,TX     ,202612     ,234500,40800,2,-,-, \n"
        "20261204,TX     ,202612     ,045500,40900,8,-,-, \n"
        "20261204,TX     ,202612     ,084500,41000,10,-,-,* \n"
        "20261204,TX     ,202612     ,085950,41050,6,-,-, \n"
        "20261204,TX     ,202612     ,133500,41100,4,-,-, \n"
    )
    tx = parse_taifex_daily_csv_bytes(csv_text.encode("cp950"))
    # Spread row & MTX row must be excluded
    assert len(tx) == 7
    assert (tx["contract"] == "202612").all()

    bars, rollovers = build_taifex_continuous_30m([("2026-12-04", tx)])
    assert rollovers == []
    assert list(bars["bar_time"]) == ["15:30", "00:00", "05:00", "09:00", "13:45"]
    # First night bar: O=40700, C=40750, Vol=(4+6)/2 = 5
    assert bars.iloc[0]["open"] == 40700.0
    assert bars.iloc[0]["close"] == 40750.0
    assert bars.iloc[0]["volume"] == 5.0

    # Day session filter keeps only 09:00 and 13:45
    day_bars = filter_day_session(bars)
    assert list(day_bars["bar_time"]) == ["09:00", "13:45"]


def test_taifex_rollover_panama_back_adjustment():
    # Day 1: 202611 is dominant (night + day), 202612 trades +100 higher
    day1 = pd.DataFrame(
        [
            {"date": "20261117", "time": "085000", "contract": "202611", "price": 40000.0, "vol": 100.0},
            {"date": "20261117", "time": "133500", "contract": "202611", "price": 40050.0, "vol": 100.0},
            {"date": "20261117", "time": "133500", "contract": "202612", "price": 40150.0, "vol": 20.0},
        ]
    )
    # Day 2: 202612 becomes dominant -> rollover gap = 40150 - 40050 = +100
    day2 = pd.DataFrame(
        [
            {"date": "20261118", "time": "085000", "contract": "202612", "price": 40160.0, "vol": 200.0},
            {"date": "20261118", "time": "085000", "contract": "202611", "price": 40060.0, "vol": 30.0},
        ]
    )
    bars, rollovers = build_taifex_continuous_30m([("2026-11-17", day1), ("2026-11-18", day2)])
    assert len(rollovers) == 1
    assert rollovers[0].old_contract == "202611"
    assert rollovers[0].new_contract == "202612"
    assert np.isclose(rollovers[0].basis_gap, 100.0)

    # Prior bars adjusted upward by +100; new contract equals raw market price
    assert np.isclose(bars.iloc[0]["open"], 40000.0)
    assert np.isclose(bars.iloc[0]["adj_open"], 40100.0)
    assert np.isclose(bars.iloc[1]["adj_close"], 40150.0)
    assert np.isclose(bars.iloc[2]["adj_open"], 40160.0)
    assert np.isclose(bars.iloc[2]["open"], 40160.0)


def test_yahoo_wtx_payload_parser_drops_unclosed_bar():
    ts_closed = int(datetime(2026, 12, 4, 10, 0, tzinfo=TW_TZ).timestamp())
    ts_forming = int(datetime(2026, 12, 4, 10, 30, tzinfo=TW_TZ).timestamp())
    payload = {
        "timestamp": [ts_closed, ts_forming],
        "indicators": {
            "quote": [
                {
                    "open": [42000, 42100],
                    "high": [42150, 42200],
                    "low": [41950, 42050],
                    "close": [42100, 42180],
                    "volume": [5.0, 2.0],
                }
            ]
        },
    }
    now_tw = datetime(2026, 12, 4, 10, 12, tzinfo=TW_TZ)  # Friday during day session (open)
    df_all = parse_yahoo_wtx_30m_payload(payload, drop_unclosed=False, now_tw=now_tw)
    df_closed = parse_yahoo_wtx_30m_payload(payload, drop_unclosed=True, now_tw=now_tw)
    assert len(df_all) == 2
    assert len(df_closed) == 1
    assert df_closed.iloc[0]["bar_time"] == "10:00"


def test_yahoo_wtx_weekend_keeps_shifted_friday_night_bars():
    # Yahoo shifts Friday night bars to Sun 15:30 ~ Mon 05:00
    ts_sun = int(datetime(2026, 12, 6, 15, 30, tzinfo=TW_TZ).timestamp())
    ts_mon = int(datetime(2026, 12, 7, 5, 0, tzinfo=TW_TZ).timestamp())
    payload = {
        "timestamp": [ts_sun, ts_mon],
        "indicators": {
            "quote": [
                {
                    "open": [40700, 40539],
                    "high": [40772, 40745],
                    "low": [40526, 40534],
                    "close": [40575, 40698],
                    "volume": [2.4, 0.7],
                }
            ]
        },
    }
    sunday_now = datetime(2026, 12, 6, 16, 0, tzinfo=TW_TZ)  # Market closed on Sunday
    df_closed = parse_yahoo_wtx_30m_payload(payload, drop_unclosed=True, now_tw=sunday_now)
    assert len(df_closed) == 2
    assert df_closed.iloc[-1]["bar_time"] == "05:00"
    assert df_closed.iloc[-1]["close"] == 40698.0


def test_taifex_archive_roundtrip_preserves_rollover_adjustment(tmp_path):
    from txf_strategy.data_loader import load_taifex_archive, save_taifex_archive

    day1 = pd.DataFrame(
        [
            {"date": "20261117", "time": "085000", "contract": "202611", "price": 40000.0, "vol": 100.0},
            {"date": "20261117", "time": "133500", "contract": "202611", "price": 40050.0, "vol": 100.0},
            {"date": "20261117", "time": "133500", "contract": "202612", "price": 40150.0, "vol": 20.0},
        ]
    )
    day2 = pd.DataFrame(
        [
            {"date": "20261118", "time": "085000", "contract": "202612", "price": 40160.0, "vol": 200.0},
        ]
    )
    bars, rollovers = build_taifex_continuous_30m([("2026-11-17", day1), ("2026-11-18", day2)])

    csv_p = tmp_path / "taifex_tx_30m_history.csv"
    rv_p = tmp_path / "taifex_rollovers.json"
    save_taifex_archive(bars, rollovers, archive_csv=csv_p, rollovers_json=rv_p)
    loaded, loaded_rvs = load_taifex_archive(archive_csv=csv_p, rollovers_json=rv_p)

    assert len(loaded) == len(bars)
    assert len(loaded_rvs) == 1
    assert np.isclose(loaded.iloc[0]["adj_open"], 40100.0)
    assert np.isclose(loaded.iloc[2]["adj_open"], 40160.0)


