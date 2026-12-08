#!/usr/bin/env python3
"""Record manual TXF/MTX/TMF trades or trade notes into logs/my_trades.csv
and optionally post a formatted trade journal card to Discord.

Designed for both CLI usage and GitHub Actions `workflow_dispatch` forms.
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

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from txf_strategy.data_loader import TW_TZ
from txf_strategy.discord_notifier import send_discord_webhook

CONTRACT_SPECS = {
    "TMF": {"name": "微台 (TMF)", "point_value": 10.0, "default_fee_per_lot": 50.0},
    "MTX": {"name": "小台 (MTX)", "point_value": 50.0, "default_fee_per_lot": 100.0},
    "TXF": {"name": "大台 (TXF)", "point_value": 200.0, "default_fee_per_lot": 300.0},
}

VALID_ACTIONS = ("買進做多", "賣出做空", "多單平倉", "空單回補", "交易筆記")

TRADE_LOG_COLUMNS = [
    "trade_id",
    "recorded_at_tw",
    "trade_time",
    "contract_type",
    "lots",
    "action",
    "order_price",
    "stop_loss_price",
    "exit_price",
    "point_value_twd",
    "gross_pnl_pts",
    "fee_tax_twd",
    "net_pnl_twd",
    "cum_net_pnl_twd",
    "note",
]


def load_trade_rows(log_path: Path) -> List[Dict[str, str]]:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return []
    with log_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _find_last_open_entry(rows: List[Dict[str, str]], target_side: str) -> Optional[Dict[str, str]]:
    """Find the most recent open entry row matching target_side ('買進做多' or '賣出做空')."""
    open_stack: List[Dict[str, str]] = []
    for r in rows:
        act = r.get("action", "")
        if act in ("買進做多", "賣出做空"):
            open_stack.append(r)
        elif act == "多單平倉":
            for i in range(len(open_stack) - 1, -1, -1):
                if open_stack[i].get("action") == "買進做多":
                    open_stack.pop(i)
                    break
        elif act == "空單回補":
            for i in range(len(open_stack) - 1, -1, -1):
                if open_stack[i].get("action") == "賣出做空":
                    open_stack.pop(i)
                    break
    for r in reversed(open_stack):
        if r.get("action") == target_side:
            return r
    return None


def record_trade_entry(
    log_path: Optional[Path],
    action: str,
    contract_type: str = "TMF",
    lots: int = 1,
    order_price: Optional[float] = None,
    stop_loss_price: Optional[float] = None,
    exit_price: Optional[float] = None,
    stop_loss_pct: float = 0.01,
    fee_tax_twd: Optional[float] = None,
    trade_time: str = "",
    note: str = "",
    initial_capital_twd: float = 300_000.0,
    now_tw: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Record a manual trade or journal note.

    When ``log_path`` is ``None`` (Discord-only private mode), no file is written
    to disk/git; stop-loss and single-trade PnL are still computed for the Discord card.
    """
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action '{action}'. Must be one of {VALID_ACTIONS}")
    ctype = contract_type.upper()
    if ctype not in CONTRACT_SPECS:
        raise ValueError(f"Unsupported contract_type '{contract_type}'. Must be one of {list(CONTRACT_SPECS)}")

    ref_now = now_tw or datetime.now(TW_TZ)
    rows = load_trade_rows(log_path) if log_path is not None else []
    next_id = len(rows) + 1 if log_path is not None else None
    prev_cum_twd = float(rows[-1]["cum_net_pnl_twd"]) if rows and rows[-1].get("cum_net_pnl_twd") else 0.0

    spec = CONTRACT_SPECS[ctype]
    pv = spec["point_value"]

    # Auto-resolve order_price / stop_loss_price from last open position when local log exists
    matched_open = None
    if log_path is not None and action in ("多單平倉", "空單回補"):
        need_side = "買進做多" if action == "多單平倉" else "賣出做空"
        matched_open = _find_last_open_entry(rows, need_side)
        if order_price is None and matched_open and matched_open.get("order_price"):
            order_price = float(matched_open["order_price"])
        if stop_loss_price is None and matched_open and matched_open.get("stop_loss_price"):
            stop_loss_price = float(matched_open["stop_loss_price"])

    # Auto-calculate default 1% stop-loss price on open entries if omitted
    if action == "買進做多" and order_price is not None and stop_loss_price is None:
        stop_loss_price = round(order_price * (1.0 - stop_loss_pct), 1)
    elif action == "賣出做空" and order_price is not None and stop_loss_price is None:
        stop_loss_price = round(order_price * (1.0 + stop_loss_pct), 1)

    gross_pts: Optional[float] = None
    fee_val: Optional[float] = None
    net_twd: Optional[float] = None
    cum_twd: Optional[float] = prev_cum_twd if log_path is not None else None

    if action in ("多單平倉", "空單回補") and order_price is not None and exit_price is not None:
        direction = 1 if action == "多單平倉" else -1
        gross_pts = round((exit_price - order_price) * direction, 2)
        fee_val = round(fee_tax_twd if fee_tax_twd is not None else spec["default_fee_per_lot"] * lots, 0)
        net_twd = round(gross_pts * pv * lots - fee_val, 0)
        if cum_twd is not None:
            cum_twd = round(prev_cum_twd + net_twd, 0)

    row_data = {
        "trade_id": "" if next_id is None else str(next_id),
        "recorded_at_tw": ref_now.isoformat(timespec="seconds"),
        "trade_time": trade_time.strip() or ref_now.strftime("%Y-%m-%d %H:%M"),
        "contract_type": ctype,
        "lots": str(lots),
        "action": action,
        "order_price": "" if order_price is None else f"{order_price:.1f}",
        "stop_loss_price": "" if stop_loss_price is None else f"{stop_loss_price:.1f}",
        "exit_price": "" if exit_price is None else f"{exit_price:.1f}",
        "point_value_twd": f"{pv:.0f}",
        "gross_pnl_pts": "" if gross_pts is None else f"{gross_pts:+.1f}",
        "fee_tax_twd": "" if fee_val is None else f"{fee_val:.0f}",
        "net_pnl_twd": "" if net_twd is None else f"{net_twd:+.0f}",
        "cum_net_pnl_twd": "" if cum_twd is None else f"{cum_twd:.0f}",
        "note": note.strip(),
    }

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_path.exists() or log_path.stat().st_size == 0
        with log_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRADE_LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row_data)

    return {
        "row": row_data,
        "contract_name": spec["name"],
        "gross_pnl_pts": gross_pts,
        "net_pnl_twd": net_twd,
        "cum_net_pnl_twd": cum_twd,
        "est_equity_twd": None if cum_twd is None else round(initial_capital_twd + cum_twd, 0),
        "initial_capital_twd": initial_capital_twd,
        "discord_only": log_path is None,
    }


def build_trade_record_discord_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """Build a crisp Discord embed card summarizing the manual trade / note."""
    row = record["row"]
    action = row["action"]
    contract_name = record["contract_name"]
    lots = row["lots"]
    order_p = row["order_price"]
    stop_p = row["stop_loss_price"]
    exit_p = row["exit_price"]
    note = row["note"] or "（無備註）"
    cum_twd = record["cum_net_pnl_twd"]
    est_eq = record["est_equity_twd"]
    discord_only = bool(record.get("discord_only", False))

    style_map = {
        "買進做多": ("🟢", 0x2ECC71),
        "賣出做空": ("🔴", 0xE74C3C),
        "多單平倉": ("✅", 0x3498DB),
        "空單回補": ("✅", 0x3498DB),
        "交易筆記": ("📝", 0x9B59B6),
    }
    emoji, color = style_map.get(action, ("📘", 0x3498DB))

    ticket_lines = [
        f"📌 **{contract_name} × `{lots}` 口** ｜ `{row['trade_time']}`",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    if order_p:
        ticket_lines.append(f"💰 **下單價格**：`{float(order_p):,.1f}`")
    if stop_p:
        ticket_lines.append(f"🛑 **停損價格**：`{float(stop_p):,.1f}`")
    if exit_p:
        ticket_lines.append(f"🏁 **平倉價格**：`{float(exit_p):,.1f}`")
    if record["net_pnl_twd"] is not None:
        pnl_twd = record["net_pnl_twd"]
        pnl_pts = record["gross_pnl_pts"]
        pnl_emoji = "📈" if pnl_twd >= 0 else "📉"
        ticket_lines.append(
            f"{pnl_emoji} **本筆淨損益**：`{pnl_twd:+,.0f}` 元（`{pnl_pts:+.1f}` 點，已扣費稅 `{row['fee_tax_twd']}` 元）"
        )
    if cum_twd is not None and est_eq is not None:
        ticket_lines.append(f"💼 **累積淨損益**：`{cum_twd:+,.0f}` 元（30萬估計權益 `{est_eq:,.0f}` 元）")
    ticket_lines.append("━━━━━━━━━━━━━━━━━━━━")

    fields = [{"name": "📝 交易備註 / 訊息紀錄", "value": note, "inline": False}]

    tag = f"#{row['trade_id']} " if row.get("trade_id") else ""
    price_line = []
    if order_p:
        price_line.append(f"下單 `{float(order_p):,.0f}`")
    if stop_p:
        price_line.append(f"停損 `{float(stop_p):,.0f}`")
    if exit_p:
        price_line.append(f"平倉 `{float(exit_p):,.0f}`")
    if record["net_pnl_twd"] is not None:
        price_line.append(f"淨損益 `{record['net_pnl_twd']:+,.0f}` 元")

    top_line = f"{emoji} **【實單紀錄 {tag}{action}】{contract_name} {lots}口**"
    if price_line:
        top_line += " ｜ " + " / ".join(price_line)

    footer_text = (
        "僅推播至私密 Discord 頻道，不寫入公開 Repo"
        if discord_only
        else "已保存至本機 logs/my_trades.csv"
    )

    return {
        "username": "TXF 實單交易紀錄簿",
        "content": top_line,
        "embeds": [
            {
                "title": f"{emoji} 實單紀錄 {tag}：{action}",
                "description": "\n".join(ticket_lines),
                "color": color,
                "fields": fields,
                "footer": {"text": footer_text},
            }
        ],
    }


def _opt_float(val: str) -> Optional[float]:
    if not val or not val.strip():
        return None
    return float(val.strip().replace(",", ""))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="手動輸入台指期實單交易紀錄與筆記，僅推播至私密 Discord（或選擇寫入本機 CSV）")
    parser.add_argument("--action", required=True, choices=list(VALID_ACTIONS), help="動作類型")
    parser.add_argument("--contract-type", default="TMF", choices=list(CONTRACT_SPECS.keys()), help="商品 (TMF/MTX/TXF)")
    parser.add_argument("--lots", type=int, default=1, help="口數 (預設 1)")
    parser.add_argument("--order-price", default="", help="下單進場價")
    parser.add_argument("--stop-loss-price", default="", help="停損價（開倉時留空自動以 1%% 計算）")
    parser.add_argument("--exit-price", default="", help="平倉成交價（平倉時填寫）")
    parser.add_argument("--stop-loss-pct", type=float, default=float(os.getenv("STOP_LOSS_PCT", "0.01")), help="預設停損比例")
    parser.add_argument("--fee-tax-twd", default="", help="來回手續費＋期交稅 (台幣，留空採預設值)")
    parser.add_argument("--trade-time", default="", help="成交時間 (例如 2026-12-07 09:30，留空自動帶入目前台灣時間)")
    parser.add_argument("--note", default="", help="交易備註或訊息紀錄")
    parser.add_argument("--log-file", default="logs/my_trades.csv", help="本機實單紀錄 CSV 路徑")
    parser.add_argument("--no-file", action="store_true", help="僅推播 Discord，不寫入 CSV 檔案（公開 Repo 必開）")
    parser.add_argument("--notify-discord", action="store_true", help="同步推播交易紀錄卡片到私密 Discord")
    parser.add_argument("--dry-run", action="store_true", help="印出結果與 Discord JSON，不實際發送 Webhook")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    log_path = None if args.no_file else Path(args.log_file)
    record = record_trade_entry(
        log_path=log_path,
        action=args.action,
        contract_type=args.contract_type,
        lots=args.lots,
        order_price=_opt_float(args.order_price),
        stop_loss_price=_opt_float(args.stop_loss_price),
        exit_price=_opt_float(args.exit_price),
        stop_loss_pct=args.stop_loss_pct,
        fee_tax_twd=_opt_float(args.fee_tax_twd),
        trade_time=args.trade_time,
        note=args.note,
    )
    payload = build_trade_record_discord_payload(record)
    if args.no_file:
        print("Prepared private Discord-only trade record (not written to repository).")
    else:
        print(f"Recorded trade #{record['row']['trade_id']} to {args.log_file}.")

    if args.dry_run:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.notify_discord:
        webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
        if not webhook_url:
            print("ERROR: DISCORD_WEBHOOK_URL not set.", file=sys.stderr)
            return 1
        send_discord_webhook(webhook_url, payload)
        print("Trade record card sent to private Discord channel.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
