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
    """Build a Discord webhook JSON payload with recommended action, order price, and stop-loss price prominently on top."""
    style = ACTION_STYLE.get(decision.action, ACTION_STYLE[ACTION_WAIT])
    emoji = style["emoji"]
    en_label = style["en"]
    color = style["color"]
    if decision.action == ACTION_WAIT and decision.triggered_price_alerts:
        color = 0x3498DB  # Blue highlight for price alert while flat

    pct_str = f"{decision.stop_loss_pct * 100:.1f}%"
    ts_str = decision.bar_timestamp.strftime("%Y-%m-%d %H:%M (UTC+8)")

    long_dist = round(decision.ref_price - decision.long_protection_price, 1)
    short_dist = round(decision.short_protection_price - decision.ref_price, 1)

    # Action-specific top banner & order/stop-loss formatting
    if decision.action == ACTION_BUY_LONG:
        order_banner = f"下單價格：`{decision.ref_price:,.0f}`（買進做多）"
        stop_banner = f"停損價格：`{decision.long_protection_price:,.0f}`（-{pct_str}，-{long_dist:,.0f} 點）"
        order_field_val = f"**{decision.ref_price:,.0f}**（次棒開盤買進做多參考價）"
        stop_field_val = (
            f"**{decision.long_protection_price:,.0f}**（-{pct_str}，距離 `-{long_dist:,.0f}` 點）\n"
            f"空單參考 (+{pct_str})：`{decision.short_protection_price:,.0f}`"
        )
    elif decision.action == ACTION_SELL_SHORT:
        order_banner = f"下單價格：`{decision.ref_price:,.0f}`（賣出做空）"
        stop_banner = f"停損價格：`{decision.short_protection_price:,.0f}`（+{pct_str}，+{short_dist:,.0f} 點）"
        order_field_val = f"**{decision.ref_price:,.0f}**（次棒開盤賣出做空參考價）"
        stop_field_val = (
            f"**{decision.short_protection_price:,.0f}**（+{pct_str}，距離 `+{short_dist:,.0f}` 點）\n"
            f"多單參考 (-{pct_str})：`{decision.long_protection_price:,.0f}`"
        )
    elif decision.action in (ACTION_EXIT_LONG, ACTION_COVER_SHORT):
        order_banner = f"平倉下單價格：`{decision.ref_price:,.0f}`（{decision.action}）"
        if decision.active_protection_price is not None:
            stop_banner = f"原停損價格：`{decision.active_protection_price:,.0f}`"
            stop_field_val = (
                f"**原停損價：`{decision.active_protection_price:,.0f}`**\n"
                f"多單 (-{pct_str})：`{decision.long_protection_price:,.0f}` ｜ 空單 (+{pct_str})：`{decision.short_protection_price:,.0f}`"
            )
        else:
            stop_banner = f"停損參考（±{pct_str}）：多 `{decision.long_protection_price:,.0f}` / 空 `{decision.short_protection_price:,.0f}`"
            stop_field_val = (
                f"做多停損 (-{pct_str})：`{decision.long_protection_price:,.0f}`\n"
                f"做空停損 (+{pct_str})：`{decision.short_protection_price:,.0f}`"
            )
        order_field_val = f"**{decision.ref_price:,.0f}**（次棒開盤{decision.action}參考價）"
    else:
        if decision.active_protection_price is not None and decision.entry_cost_price is not None:
            order_banner = f"最新市價：`{decision.ref_price:,.0f}`（無新訊號，續抱成本 `{decision.entry_cost_price:,.0f}`）"
            stop_banner = f"現行停損價格：`{decision.active_protection_price:,.0f}`（±{pct_str}）"
            order_field_val = f"**{decision.ref_price:,.0f}**（暫無新單，僅供市價參考）"
            stop_field_val = (
                f"**現行停損價：`{decision.active_protection_price:,.0f}`**\n"
                f"新多單 (-{pct_str})：`{decision.long_protection_price:,.0f}` ｜ 新空單 (+{pct_str})：`{decision.short_protection_price:,.0f}`"
            )
        else:
            order_banner = f"參考下單價格：`{decision.ref_price:,.0f}`（暫不進場）"
            stop_banner = f"預設停損價格（±{pct_str}）：多 `{decision.long_protection_price:,.0f}` / 空 `{decision.short_protection_price:,.0f}`"
            order_field_val = f"**{decision.ref_price:,.0f}**（空手觀望，暫不下單）"
            stop_field_val = (
                f"做多停損 (-{pct_str})：**`{decision.long_protection_price:,.0f}`**（`-{long_dist:,.0f}` 點）\n"
                f"做空停損 (+{pct_str})：**`{decision.short_protection_price:,.0f}`**（`+{short_dist:,.0f}` 點）"
            )

    if decision.entry_cost_price is not None:
        pnl_est = (decision.ref_price - decision.entry_cost_price) * (
            decision.position_before or decision.position_after_expected
        )
        order_field_val += f"\n持倉成本：`{decision.entry_cost_price:,.1f}`（估計浮動 `{pnl_est:+.1f}` 點）"

    top_content = (
        f"**【TXF 30分K 策略通知】建議執行動作：{emoji} {decision.action} ({en_label})**\n"
        f"> 💰 {order_banner}\n"
        f"> 🛑 {stop_banner} ｜ 📏 20MA 出場價：`{_fmt_num(decision.ma20_exit_price, 1)}`"
    )

    ma20_slope_str = (
        f"{decision.ma20_slope:+.2f}"
        if (decision.ma20_slope is not None and not pd.isna(decision.ma20_slope))
        else "N/A"
    )
    ma20_dist_str = (
        f"{decision.ref_price - decision.ma20_exit_price:+.1f} 點"
        if (decision.ma20_exit_price is not None and not pd.isna(decision.ma20_exit_price))
        else "N/A"
    )
    ma20_exit_val = (
        f"**{_fmt_num(decision.ma20_exit_price, 1)}**（斜率 `{ma20_slope_str}`，乖離 `{ma20_dist_str}`）\n"
        "出場規則：20MA 轉向或收盤跌破/站回 20MA"
    )

    atr_slope_str = (
        f"{decision.atr_slope:+.2f}"
        if (decision.atr_slope is not None and not pd.isna(decision.atr_slope))
        else "N/A"
    )
    indicators_val = (
        f"MA5：`{_fmt_num(decision.ma5, 1)}` ｜ MA20：`{_fmt_num(decision.ma20_exit_price, 1)}` ｜ MA60：`{_fmt_num(decision.ma60, 1)}`\n"
        f"ATR(14)：`{_fmt_num(decision.atr, 2)}`（變化 `{atr_slope_str}`）"
    )

    reasons_lines = [f"• {r}" for r in decision.reasons]
    if decision.triggered_price_alerts:
        reasons_lines.extend([f"• 🔔 {a}" for a in decision.triggered_price_alerts])
    reasons_val = "\n".join(reasons_lines) if reasons_lines else "• 無特殊觸發事件"

    fields = [
        {"name": "🎯 建議執行動作", "value": f"**{emoji} {decision.action}**（{decision.action_detail}）", "inline": False},
        {"name": "💰 下單價格（參考進場價）", "value": order_field_val, "inline": True},
        {"name": f"🛑 停損價格（{pct_str} 交易保護價）", "value": stop_field_val, "inline": True},
        {"name": "📏 20MA 出場價", "value": ma20_exit_val, "inline": False},
        {"name": "📊 均線與 ATR(14)", "value": indicators_val, "inline": False},
        {"name": "✅ 觸發原因", "value": reasons_val, "inline": False},
        {"name": "🔎 次策略參考 (5/20/60MA)", "value": decision.secondary_summary, "inline": False},
    ]

    embed = {
        "title": f"{emoji} 建議執行動作：{decision.action} ({en_label})",
        "description": (
            f"標的：**台指期近一 (WTX& / TXF) 30分K** ｜ 時段：**{decision.session_label}**\n"
            f"K棒收盤時間：`{ts_str}` ｜ 模式：`{decision.strategy_name}`"
        ),
        "color": color,
        "fields": fields,
        "footer": {
            "text": "TXF 30m 5/20/60MA + ATR 趨勢監控系統｜嚴格收盤確認・次棒執行｜僅供策略研究參考"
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
