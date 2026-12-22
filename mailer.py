"""Markdown-to-HTML email formatter (with conditional table highlights & PDF optimization)
and Gmail SMTP SSL sender.
"""

from __future__ import annotations

import logging
import os
import re
import smtplib
import time
from datetime import date
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from typing import Optional

import markdown
from lxml import html as lxml_html

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
SMTP_TIMEOUT_SEC = 30

PRIME_DE_MAX = 100.0
PRIME_FORWARD_PE_MAX = 15.0
WARN_DE_MIN = 120.0


def _merge_inline_style(element: lxml_html.HtmlElement, extra_style: str) -> None:
    """Append/merge inline CSS declarations onto an lxml HTML element."""
    existing = (element.get("style") or "").strip().rstrip(";")
    addition = extra_style.strip().rstrip(";")
    merged = f"{existing};{addition};" if existing else f"{addition};"
    element.set("style", merged)


def _parse_numeric_cell(text: str) -> Optional[float]:
    """Extract float from formatted numeric cells like '46.18%', '12.03x', '$90.23'."""
    cleaned = text.strip().replace(",", "")
    if not cleaned or cleaned.upper() == "N/A":
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _style_ticker_cell_with_new_badge(cell: lxml_html.HtmlElement) -> None:
    """Convert `[NEW]` marker inside a ticker cell into a styled inline badge."""
    raw_text = "".join(cell.itertext()).strip()
    _merge_inline_style(cell, "white-space:nowrap;font-weight:600")
    if "[NEW]" not in raw_text:
        return

    ticker_only = raw_text.replace("[NEW]", "").strip()
    for child in list(cell):
        cell.remove(child)
    cell.text = ticker_only
    badge = lxml_html.Element("span")
    badge.set(
        "style",
        (
            "display:inline-block;margin-left:5px;padding:1px 5px;font-size:10px;"
            "font-weight:700;color:#ffffff;background-color:#2563eb;"
            "border-radius:3px;vertical-align:middle;line-height:1.3;"
        ),
    )
    badge.text = "NEW"
    cell.append(badge)


def _parse_forward_per_cell(text: str) -> Optional[float]:
    """Parse Forward PER from either merged '12.0x / 8.1x' or single '12.0x' cell."""
    left_part = text.split("/")[0].strip() if "/" in text else text.strip()
    return _parse_numeric_cell(left_part)


NOWRAP_HEADER_KEYWORDS = (
    "티커",
    "현재가",
    "포착가",
    "200주선",
    "이격도",
    "52주",
    "ROE",
    "부채비율",
    "D/E",
    "PER",
    "배당",
    "FCF",
    "실적발표일",
    "포착일",
    "수익률",
    "SPY",
    "Alpha",
    "상태",
)


def _style_table_element(table: lxml_html.HtmlElement) -> None:
    """Apply email-safe inline styles, conditional highlights, and PDF landscape rules to a table."""
    _merge_inline_style(
        table,
        (
            "width:100%;border-collapse:collapse;font-size:11.5px;"
            "line-height:1.4;border:1px solid #d0d7de;page-break-inside:auto"
        ),
    )

    headers: list[str] = []
    for th in table.xpath(".//thead//th"):
        headers.append("".join(th.itertext()).strip())
        _merge_inline_style(
            th,
            (
                "background-color:#1e3a5f;color:#ffffff;font-weight:600;"
                "padding:6px 8px;border:1px solid #1e3a5f;text-align:left;white-space:nowrap"
            ),
        )

    ticker_idx = next((i for i, h in enumerate(headers) if "티커" in h), None)
    name_idx = next((i for i, h in enumerate(headers) if "기업명" in h), None)
    de_idx = next((i for i, h in enumerate(headers) if "부채비율" in h or "D/E" in h), None)
    fpe_idx = next(
        (i for i, h in enumerate(headers) if "Fwd / TTM PER" in h or "Forward PER" in h),
        None,
    )
    nowrap_indices = {
        i
        for i, h in enumerate(headers)
        if any(keyword in h for keyword in NOWRAP_HEADER_KEYWORDS)
    }
    is_stock_summary_table = (de_idx is not None and fpe_idx is not None)

    for tr in table.xpath(".//tr"):
        _merge_inline_style(tr, "page-break-inside:avoid;break-inside:avoid")

    body_rows = table.xpath(".//tbody/tr")
    for row_num, tr in enumerate(body_rows):
        cells = tr.xpath("./td")
        if not cells:
            continue

        de_val = (
            _parse_numeric_cell("".join(cells[de_idx].itertext()))
            if (de_idx is not None and de_idx < len(cells))
            else None
        )
        fpe_val = (
            _parse_forward_per_cell("".join(cells[fpe_idx].itertext()))
            if (fpe_idx is not None and fpe_idx < len(cells))
            else None
        )

        is_prime_value = (
            is_stock_summary_table
            and de_val is not None
            and de_val <= PRIME_DE_MAX
            and fpe_val is not None
            and 0 < fpe_val <= PRIME_FORWARD_PE_MAX
        )
        is_high_de = (
            is_stock_summary_table
            and de_val is not None
            and de_val > WARN_DE_MIN
        )

        if is_prime_value:
            row_bg = "#eef8f0"
        else:
            row_bg = "#f8fafc" if row_num % 2 == 1 else "#ffffff"

        for col_idx, td in enumerate(cells):
            _merge_inline_style(
                td,
                f"padding:6px 8px;border:1px solid #d0d7de;color:#1f2328;vertical-align:middle;background-color:{row_bg}",
            )

            if col_idx == ticker_idx:
                _style_ticker_cell_with_new_badge(td)
            elif col_idx == name_idx:
                full_name = "".join(td.itertext()).strip()
                td.set("title", full_name)
                _merge_inline_style(
                    td,
                    "max-width:160px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis",
                )
            elif col_idx in nowrap_indices:
                _merge_inline_style(td, "white-space:nowrap")

            if col_idx == de_idx and is_high_de:
                _merge_inline_style(td, "color:#c0392b;font-weight:700")

    # Wrap table in horizontal-scroll container + compact legend for stock tables
    parent = table.getparent()
    if parent is not None:
        wrapper = lxml_html.Element("div")
        wrapper.set("style", "overflow-x:auto;margin:14px 0;")
        idx_in_parent = parent.index(table)
        parent.remove(table)
        wrapper.append(table)

        if is_stock_summary_table:
            legend = lxml_html.Element("p")
            legend.set(
                "style",
                "margin:6px 0 0 0;font-size:11px;color:#64748b;line-height:1.4;",
            )
            legend.text = (
                "※ 표기 안내: 연한 초록색 행 = 부채비율 100% 이하 & Forward PER 15배 이하 핵심 저평가 우량주 · "
                "붉은색 부채비율 = 120% 초과 주의 · NEW 배지 = 이번 주 신규 진입 종목"
            )
            wrapper.append(legend)

        parent.insert(idx_in_parent, wrapper)


def _style_html_fragment(raw_html: str) -> str:
    """Parse Markdown-rendered HTML fragment with lxml and apply email/PDF-safe inline CSS."""
    if not raw_html.strip():
        return ""

    container = lxml_html.fragment_fromstring(raw_html, create_parent="div")

    for h1 in container.xpath(".//h1"):
        _merge_inline_style(
            h1,
            "font-size:21px;color:#0f2942;margin:0 0 16px 0;padding-bottom:10px;border-bottom:2px solid #1e3a5f",
        )
    for h2 in container.xpath(".//h2"):
        _merge_inline_style(
            h2,
            (
                "font-size:16px;color:#1e3a5f;margin:26px 0 12px 0;padding:7px 0 7px 12px;"
                "border-left:4px solid #2563eb;background-color:#f4f7fb;page-break-after:avoid;break-after:avoid"
            ),
        )
    for h3 in container.xpath(".//h3"):
        _merge_inline_style(
            h3,
            (
                "font-size:14.5px;color:#0f2942;margin:18px 0 8px 0;padding-bottom:4px;"
                "border-bottom:1px solid #e5e7eb;page-break-after:avoid;break-after:avoid"
            ),
        )
    for bq in container.xpath(".//blockquote"):
        _merge_inline_style(
            bq,
            "margin:14px 0;padding:10px 14px;border-left:4px solid #f59e0b;background-color:#fffbeb;color:#78350f",
        )
    for hr in container.xpath(".//hr"):
        _merge_inline_style(hr, "border:none;border-top:1px solid #e5e7eb;margin:20px 0")

    for table in list(container.xpath(".//table")):
        _style_table_element(table)

    inner_parts: list[str] = []
    if container.text:
        inner_parts.append(container.text)
    for child in container:
        inner_parts.append(lxml_html.tostring(child, encoding="unicode", method="html"))
    return "".join(inner_parts)


def markdown_to_html_email(report_markdown: str, run_date: date) -> str:
    """Convert Markdown report into a styled, print/PDF-friendly HTML email document."""
    raw_html = markdown.markdown(
        report_markdown,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    styled_body = _style_html_fragment(raw_html)

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    body {{
      margin: 0;
      padding: 20px;
      background-color: #f3f4f6;
      font-family: 'Apple SD Gothic Neo', 'Malgun Gothic', 'Segoe UI', Arial, sans-serif;
      color: #1f2328;
      line-height: 1.65;
    }}
    .container {{
      max-width: 960px;
      margin: 0 auto;
      background-color: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    }}
    .header {{
      background: linear-gradient(135deg, #0f2942 0%, #1e3a5f 100%);
      color: #ffffff;
      padding: 22px 28px;
    }}
    .header-title {{
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.2px;
    }}
    .header-sub {{
      margin: 6px 0 0 0;
      font-size: 13px;
      color: #cbd5e1;
    }}
    .content {{
      padding: 24px 28px 28px 28px;
      font-size: 14px;
    }}
    .content ul, .content ol {{
      padding-left: 20px;
      margin: 8px 0 14px 0;
    }}
    .content li {{
      margin-bottom: 6px;
    }}
    .content code {{
      background-color: #f1f5f9;
      padding: 2px 5px;
      border-radius: 4px;
      font-family: Consolas, monospace;
      font-size: 12px;
    }}
    tr {{
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    thead {{
      display: table-header-group;
    }}
    .footer {{
      padding: 14px 28px;
      background-color: #f8fafc;
      border-top: 1px solid #e5e7eb;
      font-size: 12px;
      color: #64748b;
      text-align: center;
    }}
    @page {{
      size: landscape;
      margin: 10mm;
    }}
    @media print {{
      body {{
        background-color: #ffffff;
        padding: 0;
      }}
      .container {{
        max-width: 100%;
        border: none;
        border-radius: 0;
        box-shadow: none;
      }}
      table {{
        page-break-inside: auto;
      }}
      tr {{
        page-break-inside: avoid;
        break-inside: avoid;
      }}
      thead {{
        display: table-header-group;
      }}
      h2, h3 {{
        page-break-after: avoid;
        break-after: avoid;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <p class="header-title">S&amp;P 500 주간 스크리닝 &amp; 심층 리포트</p>
      <p class="header-sub">조건: 주봉 200이동평균선 하회 &middot; ROE 20% 이상 &middot; 부채비율 150% 이하 &middot; 리츠 제외 &middot; 기준일: {run_date.isoformat()} (KST)</p>
    </div>
    <div class="content">
      {styled_body}
    </div>
    <div class="footer">
      자동 발송 리포트 (GitHub Actions + Gemini API) &middot; 본 리포트는 정량 데이터 및 공개 뉴스 기반 정보 제공 목적이며, 투자 판단의 최종 책임은 투자자 본인에게 있습니다.
    </div>
  </div>
</body>
</html>
"""


def build_email_subject(run_date: date, passed_count: int, is_monthly: bool) -> str:
    """Create a descriptive Korean email subject line."""
    monthly_tag = " [월간 추적 포함]" if is_monthly else ""
    if passed_count == 0:
        return f"[S&P 500 주간 리포트] {run_date.isoformat()} | 조건 충족 종목 없음{monthly_tag}"
    return f"[S&P 500 주간 리포트] {run_date.isoformat()} | 조건 충족 {passed_count}종목{monthly_tag}"


def send_report_email(
    report_markdown: str,
    run_date: date,
    passed_count: int,
    is_monthly: bool = False,
    max_retries: int = 2,
) -> None:
    """Send the Markdown report as a styled HTML email via Gmail SMTP SSL."""
    gmail_user = os.getenv("GMAIL_USER", "").strip()
    gmail_password = os.getenv("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
    receiver_raw = os.getenv("RECEIVER_EMAIL", "").strip()

    missing = [
        name
        for name, val in [
            ("GMAIL_USER", gmail_user),
            ("GMAIL_APP_PASSWORD", gmail_password),
            ("RECEIVER_EMAIL", receiver_raw),
        ]
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required Gmail environment variables: {', '.join(missing)}")

    recipients = [addr.strip() for addr in receiver_raw.split(",") if addr.strip()]
    if not recipients:
        raise ValueError("RECEIVER_EMAIL contains no valid email addresses.")

    subject = build_email_subject(run_date, passed_count, is_monthly)
    html_content = markdown_to_html_email(report_markdown, run_date)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = str(Header(subject, "utf-8"))
    msg["From"] = formataddr((str(Header("S&P 500 주간 리포트", "utf-8")), gmail_user))
    msg["To"] = ", ".join(recipients)

    msg.attach(MIMEText(report_markdown, "plain", "utf-8"))
    msg.attach(MIMEText(html_content, "html", "utf-8"))

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Sending report email to %s via %s:%d (attempt %d/%d)...",
                ", ".join(recipients),
                SMTP_HOST,
                SMTP_PORT,
                attempt,
                max_retries,
            )
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT_SEC) as server:
                server.login(gmail_user, gmail_password)
                server.sendmail(gmail_user, recipients, msg.as_string())
            logger.info("Email sent successfully.")
            return
        except Exception as exc:
            last_error = exc
            logger.warning("SMTP send attempt %d/%d failed: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(3 * attempt)

    raise RuntimeError(f"Failed to send email via Gmail SMTP: {last_error}") from last_error
