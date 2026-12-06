"""Data loaders for TAIFEX official TX ticks, Yahoo TW WTX& 30m, and Yahoo ^TWII 30m."""

from __future__ import annotations

import io
import json
import re
import socket
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import urllib3.util.connection as urllib3_cn

TW_TZ = timezone(timedelta(hours=8))
TAIFEX_30D_PAGE = "https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData"
YAHOO_TW_WTX_30M_URL = (
    "https://tw.stock.yahoo.com/_td-stock/api/resource/"
    "StockServices.chart;symbol=WTX%26;type=ta;period=30m"
)
YAHOO_TWII_30M_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/%5ETWII?interval=30m&range=60d"
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/html,*/*",
}


@dataclass(frozen=True)
class RolloverEvent:
    """Metadata for a TXF front-month contract rollover."""

    trading_date: str
    session: str
    old_contract: str
    new_contract: str
    old_price: float
    new_price: float
    basis_gap: float


def _force_ipv4_if_needed() -> None:
    """Prefer IPv4 to avoid sporadic IPv6 ENETUNREACH errors on cloud/CI runners."""
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def _http_get_with_retry(
    url: str,
    timeout: int = 25,
    retries: int = 4,
    session: Optional[requests.Session] = None,
) -> requests.Response:
    _force_ipv4_if_needed()
    sess = session or requests.Session()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = sess.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def discover_taifex_30d_urls(session: Optional[requests.Session] = None) -> List[str]:
    """Scrape TAIFEX 30-day futures tick download page for Daily CSV zip URLs."""
    resp = _http_get_with_retry(TAIFEX_30D_PAGE, timeout=20, session=session)
    urls = sorted(
        set(
            re.findall(
                r"https://www\.taifex\.com\.tw/file/taifex/Dailydownload/DailydownloadCSV/Daily_\d{4}_\d{2}_\d{2}\.zip",
                resp.text,
            )
        )
    )
    return urls


def _map_tick_to_30m_close_timestamp(
    dates: pd.Series,
    times: pd.Series,
    session_name: str,
) -> pd.Series:
    """Map TAIFEX tick (YYYYMMDD, HHMMSS) to bar close timestamp (Asia/Taipei).

    Bar schedule matches Yahoo TW WTX& 30m exactly:
    - Night session (15:00-05:00):
        [15:00, 15:30) -> 15:30, ..., [23:30, 24:00) -> next-day 00:00,
        [00:00, 00:30) -> 00:30, ..., [04:30, 05:00] -> 05:00
    - Day session (08:45-13:45):
        [08:45, 09:00) -> 09:00, [09:00, 09:30) -> 09:30, ...,
        [13:00, 13:30) -> 13:30, [13:30, 13:45] -> 13:45
    """
    hh = times.str.slice(0, 2).astype(int)
    mm = times.str.slice(2, 4).astype(int)
    ss = times.str.slice(4, 6).astype(int)
    total_sec = hh * 3600 + mm * 60 + ss

    base_dates = pd.to_datetime(dates, format="%Y%m%d")

    if session_name == "night":
        # Floor to 30m then add 30m; handle exact 05:00:00 belonging to 05:00 bar
        bin_close_sec = ((total_sec // 1800) + 1) * 1800
        bin_close_sec = np.where(total_sec == 5 * 3600, 5 * 3600, bin_close_sec)
    else:
        # Day session: standard 30m bins, capped at 13:45 (49500s) for [13:30, 13:45]
        bin_close_sec = ((total_sec // 1800) + 1) * 1800
        bin_close_sec = np.where(total_sec >= 13 * 3600 + 30 * 60, 13 * 3600 + 45 * 60, bin_close_sec)

    ts = base_dates + pd.to_timedelta(bin_close_sec, unit="s")
    return ts.dt.tz_localize(TW_TZ)


def _aggregate_ticks_to_30m(
    ticks: pd.DataFrame,
    trading_date: str,
    session_name: str,
    contract: str,
) -> pd.DataFrame:
    """Aggregate filtered single-contract session ticks into 30m OHLCV bars."""
    if ticks.empty:
        return pd.DataFrame()

    bar_ts = _map_tick_to_30m_close_timestamp(ticks["date"], ticks["time"], session_name)
    work = pd.DataFrame(
        {
            "timestamp": bar_ts,
            "price": ticks["price"].to_numpy(dtype=float),
            "vol": ticks["vol"].to_numpy(dtype=float),
        }
    )

    grouped = work.groupby("timestamp", sort=True)
    bars = grouped.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("vol", "sum"),
    ).reset_index()

    # TAIFEX reports buy+sell double-counted quantity
    bars["volume"] = (bars["volume"] / 2.0).round(1)
    bars["trading_date"] = trading_date
    bars["bar_time"] = bars["timestamp"].dt.strftime("%H:%M")
    bars["session"] = session_name
    bars["contract"] = contract
    return bars


def parse_taifex_daily_csv_bytes(raw_csv_bytes: bytes) -> pd.DataFrame:
    """Parse TAIFEX Daily_YYYY_MM_DD.csv bytes and extract single-month TX ticks."""
    df = pd.read_csv(
        io.BytesIO(raw_csv_bytes),
        encoding="cp950",
        usecols=[0, 1, 2, 3, 4, 5],
        names=["date", "symbol", "contract", "time", "price", "vol"],
        header=0,
        dtype=str,
        low_memory=False,
    )
    df["symbol"] = df["symbol"].str.strip()
    tx = df[df["symbol"] == "TX"].copy()
    if tx.empty:
        return tx

    tx["contract"] = tx["contract"].str.strip()
    # Keep single-month contracts only (exclude calendar spreads like 202612/202701)
    tx = tx[tx["contract"].str.match(r"^\d{6}$", na=False)].copy()
    tx["date"] = tx["date"].str.strip()
    tx["time"] = tx["time"].str.strip().str.zfill(6)
    tx["price"] = pd.to_numeric(tx["price"], errors="coerce")
    tx["vol"] = pd.to_numeric(tx["vol"], errors="coerce").fillna(0.0)
    tx = tx.dropna(subset=["price"])
    return tx


def build_taifex_continuous_30m(
    daily_tx_frames: List[Tuple[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, List[RolloverEvent]]:
    """Build full-session continuous 30m K-lines with Panama back-adjusted rollover.

    Parameters
    ----------
    daily_tx_frames:
        List of ``(trading_date_str, tx_ticks_df)`` sorted chronologically.

    Returns
    -------
    (bars_df, rollover_events)
        ``bars_df`` contains both raw OHLC (matching market/Yahoo) and
        ``adj_open/adj_high/adj_low/adj_close`` (rollover-gap-free continuous series).
    """
    all_bar_chunks: List[pd.DataFrame] = []
    rollovers: List[RolloverEvent] = []
    active_contract: Optional[str] = None
    prev_session_ticks: Optional[pd.DataFrame] = None

    for trading_date, tx in daily_tx_frames:
        if tx.empty:
            continue

        night_mask = (tx["time"] >= "150000") | (tx["time"] <= "050000")
        day_mask = (tx["time"] >= "084500") & (tx["time"] <= "134500")

        for session_name, mask in (("night", night_mask), ("day", day_mask)):
            sess_ticks = tx[mask]
            if sess_ticks.empty:
                continue

            # Eligible contracts: monotonic front-month progression (>= active_contract)
            eligible = sess_ticks
            if active_contract is not None:
                eligible_ge = sess_ticks[sess_ticks["contract"] >= active_contract]
                if not eligible_ge.empty:
                    eligible = eligible_ge

            vol_by_contract = eligible.groupby("contract")["vol"].sum()
            if vol_by_contract.empty:
                continue
            chosen_contract = str(vol_by_contract.idxmax())

            # Handle front-month contract rollover
            if active_contract is not None and chosen_contract != active_contract:
                gap = 0.0
                old_p = np.nan
                new_p = np.nan

                # Prefer contemporaneous prices from previous session's closing window
                if prev_session_ticks is not None:
                    prev_old = prev_session_ticks[prev_session_ticks["contract"] == active_contract]
                    prev_new = prev_session_ticks[prev_session_ticks["contract"] == chosen_contract]
                    if not prev_old.empty and not prev_new.empty:
                        old_p = float(prev_old["price"].iloc[-1])
                        new_p = float(prev_new["price"].iloc[-1])
                        gap = new_p - old_p

                # Fallback: contemporaneous opening prices in current session
                if np.isnan(old_p):
                    curr_old = sess_ticks[sess_ticks["contract"] == active_contract]
                    curr_new = sess_ticks[sess_ticks["contract"] == chosen_contract]
                    if not curr_old.empty and not curr_new.empty:
                        old_p = float(curr_old["price"].iloc[0])
                        new_p = float(curr_new["price"].iloc[0])
                        gap = new_p - old_p

                if np.isnan(old_p):
                    old_p = float(all_bar_chunks[-1]["close"].iloc[-1]) if all_bar_chunks else 0.0
                    new_p = float(sess_ticks[sess_ticks["contract"] == chosen_contract]["price"].iloc[0])
                    gap = new_p - old_p

                rollovers.append(
                    RolloverEvent(
                        trading_date=trading_date,
                        session=session_name,
                        old_contract=active_contract,
                        new_contract=chosen_contract,
                        old_price=round(old_p, 2),
                        new_price=round(new_p, 2),
                        basis_gap=round(gap, 2),
                    )
                )

                # Panama back-adjustment: shift all prior chunks' adj_* by basis_gap
                for chunk in all_bar_chunks:
                    for col in ("adj_open", "adj_high", "adj_low", "adj_close"):
                        chunk[col] = chunk[col] + gap

            active_contract = chosen_contract
            chosen_ticks = sess_ticks[sess_ticks["contract"] == chosen_contract]
            bars = _aggregate_ticks_to_30m(chosen_ticks, trading_date, session_name, chosen_contract)
            if not bars.empty:
                bars["adj_open"] = bars["open"]
                bars["adj_high"] = bars["high"]
                bars["adj_low"] = bars["low"]
                bars["adj_close"] = bars["close"]
                all_bar_chunks.append(bars)

            prev_session_ticks = sess_ticks

    if not all_bar_chunks:
        return pd.DataFrame(), rollovers

    out = pd.concat(all_bar_chunks, ignore_index=True)
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return out, rollovers


def load_taifex_tx_30m(
    cache_dir: str | Path = "data/raw",
    max_days: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[RolloverEvent]]:
    """Download (with local zip cache) and synthesize TAIFEX 30-day TX 30m K-lines."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    sess = requests.Session()
    urls = discover_taifex_30d_urls(session=sess)
    if max_days is not None:
        urls = urls[-max_days:]

    daily_frames: List[Tuple[str, pd.DataFrame]] = []
    for url in urls:
        fname = url.rsplit("/", 1)[-1]
        m = re.search(r"Daily_(\d{4})_(\d{2})_(\d{2})\.zip", fname)
        if not m:
            continue
        trading_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        zip_path = cache_path / fname

        if not zip_path.exists() or zip_path.stat().st_size < 1000:
            resp = _http_get_with_retry(url, timeout=30, session=sess)
            zip_path.write_bytes(resp.content)

        with zipfile.ZipFile(zip_path) as zf:
            csv_name = zf.namelist()[0]
            raw_bytes = zf.read(csv_name)

        tx = parse_taifex_daily_csv_bytes(raw_bytes)
        daily_frames.append((trading_date, tx))

    return build_taifex_continuous_30m(daily_frames)


ARCHIVE_RAW_COLUMNS = [
    "timestamp",
    "trading_date",
    "bar_time",
    "session",
    "contract",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def apply_rollover_back_adjustment(
    bars_df: pd.DataFrame,
    rollovers: List[RolloverEvent],
) -> pd.DataFrame:
    """Deterministically compute Panama back-adjusted OHLC from raw bars + rollover events.

    Every rollover event shifts all bars strictly prior to the new contract's
    first appearance by ``basis_gap`` so continuous indicators and PnL remain
    free of artificial contract-switch jumps while the latest contract matches
    actual market prices.
    """
    out = bars_df.copy()
    if out.empty:
        return out

    for col in ("open", "high", "low", "close"):
        out[f"adj_{col}"] = out[col].astype(float)

    if not rollovers:
        return out

    # Sort rollovers chronologically and apply each gap to all bars prior to rollover
    sorted_rvs = sorted(rollovers, key=lambda r: (r.trading_date, 0 if r.session == "night" else 1))
    for rv in sorted_rvs:
        # Bars before the rollover: earlier trading_date, or same trading_date with old_contract
        prior_mask = (out["trading_date"] < rv.trading_date) | (
            (out["trading_date"] == rv.trading_date) & (out["contract"].astype(str) <= str(rv.old_contract))
        )
        for col in ("adj_open", "adj_high", "adj_low", "adj_close"):
            out.loc[prior_mask, col] = out.loc[prior_mask, col] + float(rv.basis_gap)

    return out


def load_taifex_archive(
    archive_csv: str | Path = "data/taifex_tx_30m_history.csv",
    rollovers_json: str | Path = "data/taifex_rollovers.json",
) -> Tuple[pd.DataFrame, List[RolloverEvent]]:
    """Load accumulated TAIFEX 30m bars and rollover events from repo archive files."""
    csv_path = Path(archive_csv)
    rv_path = Path(rollovers_json)

    rollovers: List[RolloverEvent] = []
    if rv_path.exists():
        raw_rvs = json.loads(rv_path.read_text(encoding="utf-8"))
        rollovers = [RolloverEvent(**item) for item in raw_rvs]

    if not csv_path.exists():
        return pd.DataFrame(), rollovers

    df = pd.read_csv(csv_path, dtype={"trading_date": str, "bar_time": str, "session": str, "contract": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(TW_TZ)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    df = apply_rollover_back_adjustment(df, rollovers)
    return df, rollovers


def save_taifex_archive(
    bars_df: pd.DataFrame,
    rollovers: List[RolloverEvent],
    archive_csv: str | Path = "data/taifex_tx_30m_history.csv",
    rollovers_json: str | Path = "data/taifex_rollovers.json",
) -> None:
    """Persist raw TAIFEX 30m bars and rollover metadata to compact tracked CSV/JSON files."""
    csv_path = Path(archive_csv)
    rv_path = Path(rollovers_json)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rv_path.parent.mkdir(parents=True, exist_ok=True)

    if not bars_df.empty:
        out = bars_df[ARCHIVE_RAW_COLUMNS].copy()
        out["timestamp"] = out["timestamp"].apply(lambda t: pd.Timestamp(t).isoformat())
        out.to_csv(csv_path, index=False)

    sorted_rvs = sorted(rollovers, key=lambda r: (r.trading_date, 0 if r.session == "night" else 1))
    rv_path.write_text(
        json.dumps([asdict(r) for r in sorted_rvs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def update_taifex_archive(
    archive_csv: str | Path = "data/taifex_tx_30m_history.csv",
    rollovers_json: str | Path = "data/taifex_rollovers.json",
    cache_dir: str | Path = "data/raw",
    max_trading_days: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[RolloverEvent]]:
    """Incrementally merge newly published TAIFEX 30d tick files into the persistent archive.

    Only downloads TAIFEX daily zip files that are missing or potentially incomplete
    (latest archived trading date plus 1 prior day for rollover continuity), allowing
    daily GitHub Actions runs to accumulate 60+ trading days rapidly.
    """
    existing_df, existing_rvs = load_taifex_archive(archive_csv, rollovers_json)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    urls = discover_taifex_30d_urls(session=sess)

    # Identify which dates in TAIFEX 30d feed need fetching
    complete_dates: set[str] = set()
    if not existing_df.empty:
        # A date is complete if it has both night and day sessions and isn't the latest date
        sess_counts = existing_df.groupby("trading_date")["session"].nunique()
        last_date = str(existing_df["trading_date"].max())
        complete_dates = {
            str(d) for d, cnt in sess_counts.items() if cnt >= 2 and str(d) < last_date
        }

    url_pairs: List[Tuple[str, str]] = []
    for url in urls:
        fname = url.rsplit("/", 1)[-1]
        m = re.search(r"Daily_(\d{4})_(\d{2})_(\d{2})\.zip", fname)
        if m:
            url_pairs.append((f"{m.group(1)}-{m.group(2)}-{m.group(3)}", url))

    # Determine indices to fetch: any non-complete date, plus 1 preceding day for rollover spread
    fetch_indices: set[int] = set()
    for idx, (tdate, _) in enumerate(url_pairs):
        if tdate not in complete_dates:
            fetch_indices.add(idx)
            if idx > 0:
                fetch_indices.add(idx - 1)

    daily_frames: List[Tuple[str, pd.DataFrame]] = []
    for idx in sorted(fetch_indices):
        tdate, url = url_pairs[idx]
        fname = url.rsplit("/", 1)[-1]
        zip_path = cache_path / fname
        # Always re-download if missing or if it is the newest TAIFEX date (may gain day session)
        is_newest = idx == len(url_pairs) - 1
        if not zip_path.exists() or zip_path.stat().st_size < 1000 or is_newest:
            resp = _http_get_with_retry(url, timeout=30, session=sess)
            zip_path.write_bytes(resp.content)

        with zipfile.ZipFile(zip_path) as zf:
            raw_bytes = zf.read(zf.namelist()[0])
        tx = parse_taifex_daily_csv_bytes(raw_bytes)
        daily_frames.append((tdate, tx))

    new_df, new_rvs = build_taifex_continuous_30m(daily_frames) if daily_frames else (pd.DataFrame(), [])

    # Merge raw bars
    if existing_df.empty:
        merged = new_df[ARCHIVE_RAW_COLUMNS].copy() if not new_df.empty else pd.DataFrame()
    elif new_df.empty:
        merged = existing_df[ARCHIVE_RAW_COLUMNS].copy()
    else:
        merged = pd.concat(
            [existing_df[ARCHIVE_RAW_COLUMNS], new_df[ARCHIVE_RAW_COLUMNS]],
            ignore_index=True,
        )
        merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # Merge rollovers deduplicated by (trading_date, session, old_contract, new_contract)
    rv_map = {(r.trading_date, r.session, r.old_contract, r.new_contract): r for r in existing_rvs}
    for r in new_rvs:
        rv_map[(r.trading_date, r.session, r.old_contract, r.new_contract)] = r
    merged_rvs = sorted(rv_map.values(), key=lambda r: (r.trading_date, 0 if r.session == "night" else 1))

    # Optional rolling trading-day window cap
    if max_trading_days is not None and not merged.empty:
        unique_dates = sorted(merged["trading_date"].unique())
        if len(unique_dates) > max_trading_days:
            keep_set = set(unique_dates[-max_trading_days:])
            merged = merged[merged["trading_date"].isin(keep_set)].reset_index(drop=True)
            min_date = min(keep_set)
            merged_rvs = [r for r in merged_rvs if r.trading_date >= min_date]

    save_taifex_archive(merged, merged_rvs, archive_csv=archive_csv, rollovers_json=rollovers_json)
    adjusted = apply_rollover_back_adjustment(merged, merged_rvs)
    return adjusted, merged_rvs


def filter_day_session(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a full-session TXF DataFrame down to regular day session (08:45-13:45)."""
    if df.empty:
        return df.copy()
    if "session" in df.columns:
        return df[df["session"] == "day"].reset_index(drop=True)
    bar_time = df["timestamp"].dt.strftime("%H:%M")
    return df[(bar_time >= "09:00") & (bar_time <= "13:45")].reset_index(drop=True)


def is_txf_market_open(now_tw: datetime) -> bool:
    """Return True if TAIFEX TXF full session (day 08:45-13:45 or night 15:00-05:00) is open."""
    wd = now_tw.weekday()  # Mon=0 .. Sun=6
    hhmm = now_tw.strftime("%H:%M")
    # Day session: Mon-Fri 08:45-13:45
    if 0 <= wd <= 4 and "08:45" <= hhmm <= "13:45":
        return True
    # Night session part 1: Mon-Fri 15:00-23:59
    if 0 <= wd <= 4 and hhmm >= "15:00":
        return True
    # Night session part 2: Tue-Sat 00:00-05:00
    if 1 <= wd <= 5 and hhmm <= "05:00":
        return True
    return False


def parse_yahoo_wtx_30m_payload(
    payload: dict,
    drop_unclosed: bool = False,
    now_tw: Optional[datetime] = None,
) -> pd.DataFrame:
    """Parse Yahoo TW StockServices.chart (WTX& 30m) JSON into standardized DataFrame."""
    # Support both StockServices.chart (dict) and ApacLibraCharts (list[dict]) shapes
    chart = payload[0]["chart"] if isinstance(payload, list) else payload
    timestamps = chart.get("timestamp") or []
    quotes = (chart.get("indicators", {}).get("quote") or [{}])[0]

    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or [0.0] * len(timestamps)

    rows = []
    for i, ts_sec in enumerate(timestamps):
        if ts_sec is None:
            continue
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        v = volumes[i] if i < len(volumes) else 0.0
        if any(x is None for x in (o, h, l, c)):
            continue
        dt = datetime.fromtimestamp(int(ts_sec), TW_TZ)
        bar_time = dt.strftime("%H:%M")
        # Yahoo TW anchors night session 15:30-23:30 to (trading_date - 1)
        if bar_time >= "15:00":
            t_date = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
            sess_name = "night"
        elif bar_time <= "05:00":
            t_date = dt.strftime("%Y-%m-%d")
            sess_name = "night"
        else:
            t_date = dt.strftime("%Y-%m-%d")
            sess_name = "day"

        rows.append(
            {
                "timestamp": pd.Timestamp(dt),
                "trading_date": t_date,
                "bar_time": bar_time,
                "session": sess_name,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v or 0.0),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    if drop_unclosed:
        ref_now = now_tw or datetime.now(TW_TZ)
        # Valid 30m bar close minutes are :00, :30, or 13:45
        valid_close = df["bar_time"].apply(
            lambda bt: bt.endswith(":00") or bt.endswith(":30") or bt == "13:45"
        )
        if is_txf_market_open(ref_now):
            not_future = df["timestamp"] <= pd.Timestamp(ref_now)
            df = df[valid_close & not_future].reset_index(drop=True)
        else:
            # Market is closed (weekend / inter-session break); all valid-minute bars are closed.
            # Note: Yahoo TW shifts Friday night bars onto Sun 15:30 ~ Mon 05:00, so do not
            # filter them out by wall-clock comparison while market is closed.
            df = df[valid_close].reset_index(drop=True)

    return df


def fetch_yahoo_wtx_30m(
    drop_unclosed: bool = False,
    now_tw: Optional[datetime] = None,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch live/recent full-session 30m K-lines for WTX& from Yahoo TW."""
    resp = _http_get_with_retry(YAHOO_TW_WTX_30M_URL, timeout=15, session=session)
    return parse_yahoo_wtx_30m_payload(resp.json(), drop_unclosed=drop_unclosed, now_tw=now_tw)


def fetch_yahoo_twii_30m(session: Optional[requests.Session] = None) -> pd.DataFrame:
    """Fetch ~60 trading days of 30m K-lines for ^TWII (TAIEX spot index) from Yahoo Finance."""
    resp = _http_get_with_retry(YAHOO_TWII_30M_URL, timeout=15, session=session)
    result = resp.json()["chart"]["result"][0]
    timestamps = result.get("timestamp") or []
    quotes = result["indicators"]["quote"][0]
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or [0.0] * len(timestamps)

    rows = []
    for i, ts_sec in enumerate(timestamps):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        v = volumes[i] if i < len(volumes) else 0.0
        if any(x is None for x in (o, h, l, c)):
            continue
        dt = datetime.fromtimestamp(int(ts_sec), TW_TZ)
        rows.append(
            {
                "timestamp": pd.Timestamp(dt),
                "trading_date": dt.strftime("%Y-%m-%d"),
                "bar_time": dt.strftime("%H:%M"),
                "session": "day",
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v or 0.0),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
