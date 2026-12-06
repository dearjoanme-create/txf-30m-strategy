"""Discord webhook embed builder, PRICE_ALERTS parser, and sender."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

ACTION_BUY_LONG = "買進做多"
ACTION_SELL_SHORT = "賣出做空"
ACTION_EXIT_LONG = "多單平倉"
ACTION_COVER_SHORT = "空單回補"
ACTION_WAIT = "空手觀望"

ACTION_STYLE = {
    ACTION_BUY_LONG: {"emoji": "🟢", "en": "BUY / LONG", "color": 0x2ECC71},
    ACTION_SELL_SHORT: {"emoji": "🔴", "en": "SELL / SHORT", "color": 0xE74C3C},
    ACTION_EXIT_LONG: {"emoji": "🟡", "en": "EXIT LONG", "color": 0xF39C12},
    ACTION_COVER_SHORT: {"emoji": "🟡", "en": "COVER SHORT", "color": 0xF39C12},
    ACTION_WAIT: {"emoji": "⚪", "en": "HOLD / WAIT", "color": 0x95A5A6},
}


@dataclass(frozen=True)
class PriceAlertRule:
    """Custom price alert rule parsed from PRICE_ALERTS env var."""

    operator: str  # ">=", "<=", "touch"
    price: float
    label: str
    raw: str


@dataclass(frozen=True)
class MonitorDecision:
    """Actionable signal evaluation produced by monitor.py for the latest closed bar."""

    action: str  # One of ACTION_*
    action_detail: str
    should_notify: bool
    bar_timestamp: pd.Timestamp
    session_label: str
    strategy_name: str
    ref_price: float
    stop_loss_pct: float
    long_protection_price: float
    short_protection_price: float
    active_protection_price: Optional[float]
    ma20_exit_price: Optional[float]
    ma5: Optional[float]
    ma60: Optional[float]
    atr: Optional[float]
    ma20_slope: Optional[float]
    atr_slope: Optional[float]
    position_before: int  # -1, 0, +1
    position_after_expected: int  # -1, 0, +1
    entry_cost_price: Optional[float]
    reasons: List[str]
    secondary_summary: str
    triggered_price_alerts: List[str]


def parse_price_alerts(spec: str) -> List[PriceAlertRule]:
    """Parse PRICE_ALERTS string into structured rules.

    Supported formats (comma or semicolon separated):
    - ``>=41500`` or ``>=41500:突破壓力``
    - ``<=40000`` or ``<=40000:跌破支撐``
    - ``above:41500`` / ``below:40000``
    - ``41000`` or ``41000:整數關卡`` (touch/cross alert)
    """
    if not spec or not spec.strip():
        return []

    rules: List[PriceAlertRule] = []
    tokens = [tok.strip() for tok in re.split(r"[,;\n]+", spec) if tok.strip()]
    for raw in tokens:
        token = raw
        label = ""
        op = "touch"

        # Handle above:PRICE or below:PRICE
        m_word = re.match(r"^(above|below)\s*:\s*([0-9]+(?:\.[0-9]+)?)(?:\s*:\s*(.*))?$", token, re.IGNORECASE)
        if m_word:
            op = ">=" if m_word.group(1).lower() == "above" else "<="
            price = float(m_word.group(2))
            label = (m_word.group(3) or "").strip()
            rules.append(PriceAlertRule(operator=op, price=price, label=label, raw=raw))
            continue

        # Handle optional :label suffix
        if ":" in token:
            expr_part, label_part = token.split(":", 1)
            token = expr_part.strip()
            label = label_part.strip()

        m_cmp = re.match(r"^(>=|<=|>|<)?\s*([0-9]+(?:\.[0-9]+)?)$", token)
        if not m_cmp:
            continue

        sym = m_cmp.group(1) or ""
        price = float(m_cmp.group(2))
        if sym in (">=", ">"):
            op = ">="
        elif sym in ("<=", "<"):
            op = "<="
        else:
            op = "touch"

        rules.append(PriceAlertRule(operator=op, price=price, label=label, raw=raw))

    return rules


def check_price_alerts(
    rules: List[PriceAlertRule],
    bar_high: float,
    bar_low: float,
    bar_close: float,
    prev_close: Optional[float] = None,
) -> List[str]:
    """Evaluate which custom price alert rules triggered on the latest closed bar."""
    hits: List[str] = []
    for rule in rules:
        triggered = False
        desc = ""
        if rule.operator == ">=":
            if bar_high >= rule.price or bar_close >= rule.price:
                triggered = True
                desc = f"價格突破/觸及 >= {rule.price:,.0f} (高點 {bar_high:,.0f} / 收盤 {bar_close:,.0f})"
        elif rule.operator == "<=":
            if bar_low <= rule.price or bar_close <= rule.price:
                triggered = True
                desc = f"價格跌破/觸及 <= {rule.price:,.0f} (低點 {bar_low:,.0f} / 收盤 {bar_close:,.0f})"
        else:
            crossed_up = prev_close is not None and prev_close < rule.price <= bar_close
            crossed_down = prev_close is not None and prev_close > rule.price >= bar_close
            touched = bar_low <= rule.price <= bar_high
            if touched or crossed_up or crossed_down:
                triggered = True
                desc = f"價格觸及目標價 {rule.price:,.0f} (區間 {bar_low:,.0f}~{bar_high:,.0f})"

        if triggered:
            if rule.label:
                desc = f"{rule.label}：{desc}"
            hits.append(desc)
    return hits


def _fmt_num(val: Optional[float], decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:,.{decimals}f}"


def build_discord_payload(decision: MonitorDecision) -> Dict[str, Any]:
    """Build a crisp, mobile-friendly Discord order-ticket Embed payload."""
    style = ACTION_STYLE.get(decision.action, ACTION_STYLE[ACTION_WAIT])
    emoji = style["emoji"]
    en_label = style["en"]
    color = style["color"]
    if decision.action == ACTION_WAIT and decision.triggered_price_alerts:
        color = 0x3498DB

    pct_str = f"{decision.stop_loss_pct * 100:.1f}%"
    ts_str = decision.bar_timestamp.strftime("%Y-%m-%d %H:%M")
    ma20_str = _fmt_num(decision.ma20_exit_price, 0)
    long_dist = round(decision.ref_price - decision.long_protection_price, 0)
    short_dist = round(decision.short_protection_price - decision.ref_price, 0)

    # 1. Single-line push notification preview (content) + crisp order-ticket block (description)
    if decision.action == ACTION_BUY_LONG:
        top_content = (
            f"{emoji} **【{decision.action}】下單 `{decision.ref_price:,.0f}` ｜ "
            f"停損 `{decision.long_protection_price:,.0f}` (-{long_dist:,.0f}點)**"
        )
        ticket_lines = [
            f"📌 **{decision.action_detail}**",
            "━━━━━━━━━━━━━━━━━━━━",
            f"💰 **下單價格**：`{decision.ref_price:,.0f}`",
            f"🛑 **停損價格**：`{decision.long_protection_price:,.0f}`（`-{pct_str}`，距離 `-{long_dist:,.0f}` 點）",
            f"📏 **20MA 出場**：`{ma20_str}`（20MA 下彎或收盤跌破即平倉）",
            "━━━━━━━━━━━━━━━━━━━━",
        ]
    elif decision.action == ACTION_SELL_SHORT:
        top_content = (
            f"{emoji} **【{decision.action}】下單 `{decision.ref_price:,.0f}` ｜ "
            f"停損 `{decision.short_protection_price:,.0f}` (+{short_dist:,.0f}點)**"
        )
        ticket_lines = [
            f"📌 **{decision.action_detail}**",
            "━━━━━━━━━━━━━━━━━━━━",
            f"💰 **下單價格**：`{decision.ref_price:,.0f}`",
            f"🛑 **停損價格**：`{decision.short_protection_price:,.0f}`（`+{pct_str}`，距離 `+{short_dist:,.0f}` 點）",
            f"📏 **20MA 出場**：`{ma20_str}`（20MA 上彎或收盤站回即回補）",
            "━━━━━━━━━━━━━━━━━━━━",
        ]
    elif decision.action in (ACTION_EXIT_LONG, ACTION_COVER_SHORT):
        stop_txt = (
            f"`{decision.active_protection_price:,.0f}`"
            if decision.active_protection_price is not None
            else f"多 `{decision.long_protection_price:,.0f}` / 空 `{decision.short_protection_price:,.0f}`"
        )
        top_content = (
            f"{emoji} **【{decision.action}】平倉價 `{decision.ref_price:,.0f}` ｜ 原停損 {stop_txt}**"
        )
        cost_line = ""
        if decision.entry_cost_price is not None:
            pnl_est = (decision.ref_price - decision.entry_cost_price) * (
                decision.position_before or decision.position_after_expected
            )
            cost_line = f"📦 **原進場成本**：`{decision.entry_cost_price:,.0f}`（估計 `{pnl_est:+.0f}` 點）"
        ticket_lines = [
            f"📌 **{decision.action_detail}**",
            "━━━━━━━━━━━━━━━━━━━━",
            f"💰 **平倉下單價格**：`{decision.ref_price:,.0f}`",
            f"🛑 **原停損價格**：{stop_txt}",
            f"📏 **20MA 出場價**：`{ma20_str}`",
        ]
        if cost_line:
            ticket_lines.append(cost_line)
        ticket_lines.append("━━━━━━━━━━━━━━━━━━━━")
    else:
        if decision.active_protection_price is not None and decision.entry_cost_price is not None:
            pnl_est = (decision.ref_price - decision.entry_cost_price) * (
                decision.position_before or decision.position_after_expected
            )
            top_content = (
                f"{emoji} **【{decision.action}】最新價 `{decision.ref_price:,.0f}` ｜ "
                f"現行停損 `{decision.active_protection_price:,.0f}`**"
            )
            ticket_lines = [
                f"📌 **{decision.action_detail}**",
                "━━━━━━━━━━━━━━━━━━━━",
                f"💰 **最新市價**：`{decision.ref_price:,.0f}`（持倉浮動 `{pnl_est:+.0f}` 點）",
                f"🛑 **現行停損價格**：`{decision.active_protection_price:,.0f}`（`±{pct_str}`）",
                f"📏 **20MA 出場價**：`{ma20_str}`",
                "━━━━━━━━━━━━━━━━━━━━",
            ]
        else:
            top_content = (
                f"{emoji} **【{decision.action}】最新價 `{decision.ref_price:,.0f}` ｜ "
                f"停損參考 多 `{decision.long_protection_price:,.0f}` / 空 `{decision.short_protection_price:,.0f}`**"
            )
            ticket_lines = [
                "📌 **目前無進出場訊號，暫不下單**",
                "━━━━━━━━━━━━━━━━━━━━",
                f"💰 **參考下單價格（最新市價）**：`{decision.ref_price:,.0f}`",
                f"🛑 **做多停損價格 (`-{pct_str}`)**：`{decision.long_protection_price:,.0f}`（`-{long_dist:,.0f}` 點）",
                f"🛑 **做空停損價格 (`+{pct_str}`)**：`{decision.short_protection_price:,.0f}`（`+{short_dist:,.0f}` 點）",
                f"📏 **20MA 出場參考**：`{ma20_str}`",
                "━━━━━━━━━━━━━━━━━━━━",
            ]

    # 2. Clean trigger reasons checklist
    reasons_lines = [f"• {r}" for r in decision.reasons]
    if decision.triggered_price_alerts:
        reasons_lines.extend([f"• 🔔 {a}" for a in decision.triggered_price_alerts])
    reasons_val = "\n".join(reasons_lines) if reasons_lines else "• 無特殊觸發事件"

    # 3. Compact indicator overview
    ma20_slope_str = (
        f"{decision.ma20_slope:+.1f}"
        if (decision.ma20_slope is not None and not pd.isna(decision.ma20_slope))
        else "N/A"
    )
    atr_slope_str = (
        f"{decision.atr_slope:+.1f}"
        if (decision.atr_slope is not None and not pd.isna(decision.atr_slope))
        else "N/A"
    )
    indicators_val = (
        f"MA5 `{_fmt_num(decision.ma5, 0)}` ｜ MA20 `{_fmt_num(decision.ma20_exit_price, 0)}` (`{ma20_slope_str}`) ｜ MA60 `{_fmt_num(decision.ma60, 0)}`\n"
        f"ATR(14) `{_fmt_num(decision.atr, 1)}` (`{atr_slope_str}`) ｜ {decision.secondary_summary}"
    )

    fields = [
        {"name": "✅ 判斷依據", "value": reasons_val, "inline": False},
        {"name": "📊 均線與波動速覽", "value": indicators_val, "inline": False},
    ]

    embed = {
        "title": f"{emoji} 建議動作：{decision.action} ({en_label})",
        "description": "\n".join(ticket_lines),
        "color": color,
        "fields": fields,
        "footer": {
            "text": f"台指期近一 (WTX&) 30分K｜{decision.session_label}｜收盤 {ts_str} (UTC+8)"
        },
    }

    return {
        "username": "TXF 30m 策略通知",
        "content": top_content,
        "embeds": [embed],
    }


def send_discord_webhook(webhook_url: str, payload: Dict[str, Any], timeout: int = 15) -> requests.Response:
    """POST embed payload to Discord webhook URL."""
    if not webhook_url or not webhook_url.strip():
        raise ValueError("DISCORD_WEBHOOK_URL is empty")
    resp = requests.post(webhook_url.strip(), json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp
