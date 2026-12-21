"""Markdown-to-HTML email formatter and Gmail SMTP SSL sender."""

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

import markdown

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
SMTP_TIMEOUT_SEC = 30


def _add_inline_style(html: str, tag: str, extra_style: str) -> str:
    """Attach or merge inline CSS onto all opening occurrences of an HTML tag."""
    pattern = re.compile(rf"<{tag}(\s[^>]*)?>", re.IGNORECASE)

    def _replacer(match: re.Match[str]) -> str:
        attrs = match.group(1) or ""
        style_match = re.search(r'style="([^"]*)"', attrs, re.IGNORECASE)
        if style_match:
            existing = style_match.group(1).rstrip(";")
            merged = f"{extra_style};{existing};" if existing else f"{extra_style};"
            new_attrs = attrs[: style_match.start()] + f'style="{merged}"' + attrs[style_match.end() :]
            return f"<{tag}{new_attrs}>"
        return f'<{tag}{attrs} style="{extra_style}">'

    return pattern.sub(_replacer, html)


def _inject_inline_styles(html_body: str) -> str:
    """Apply inline CSS to key HTML elements for consistent rendering across email clients."""
    styled = html_body
    styled = re.sub(
        r"<table(\s[^>]*)?>",
        (
            '<div style="overflow-x:auto;margin:16px 0;">'
            '<table style="width:100%;border-collapse:collapse;font-size:13px;'
            'line-height:1.5;border:1px solid #d0d7de;">'
        ),
        styled,
        flags=re.IGNORECASE,
    )
    styled = re.sub(r"</table>", "</table></div>", styled, flags=re.IGNORECASE)

    styled = _add_inline_style(
        styled,
        "th",
        (
            "background-color:#1e3a5f;color:#ffffff;font-weight:600;"
            "padding:10px 8px;border:1px solid #1e3a5f;text-align:left;white-space:nowrap"
        ),
    )
    styled = _add_inline_style(
        styled,
        "td",
        "padding:8px;border:1px solid #d0d7de;color:#1f2328;vertical-align:top",
    )
    styled = _add_inline_style(
        styled,
        "h1",
        "font-size:22px;color:#0f2942;margin:0 0 16px 0;padding-bottom:10px;border-bottom:2px solid #1e3a5f",
    )
    styled = _add_inline_style(
        styled,
        "h2",
        "font-size:17px;color:#1e3a5f;margin:28px 0 12px 0;padding:6px 0 6px 12px;border-left:4px solid #2563eb;background-color:#f4f7fb",
    )
    styled = _add_inline_style(
        styled,
        "h3",
        "font-size:15px;color:#0f2942;margin:20px 0 8px 0;padding-bottom:4px;border-bottom:1px solid #e5e7eb",
    )
    styled = _add_inline_style(
        styled,
        "blockquote",
        "margin:14px 0;padding:10px 14px;border-left:4px solid #f59e0b;background-color:#fffbeb;color:#78350f",
    )
    styled = re.sub(
        r"<hr\s*/?>",
        '<hr style="border:none;border-top:1px solid #e5e7eb;margin:20px 0;" />',
        styled,
        flags=re.IGNORECASE,
    )
    return styled


def markdown_to_html_email(report_markdown: str, run_date: date) -> str:
    """Convert Markdown report into a clean, styled HTML email document."""
    raw_html = markdown.markdown(
        report_markdown,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    styled_body = _inject_inline_styles(raw_html)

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
      max-width: 860px;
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
    .content tr:nth-child(even) td {{
      background-color: #f8fafc;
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
    .footer {{
      padding: 14px 28px;
      background-color: #f8fafc;
      border-top: 1px solid #e5e7eb;
      font-size: 12px;
      color: #64748b;
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <p class="header-title">S&amp;P 500 주간 스크리닝 &amp; 심층 리포트</p>
      <p class="header-sub">조건: 주봉 200이동평균선 하회 + ROE 20% 이상 &middot; 기준일: {run_date.isoformat()} (KST)</p>
    </div>
    <div class="content">
      {styled_body}
    </div>
    <div class="footer">
      자동 발송 리포트 (GitHub Actions + Gemini API) &middot; 투자 판단의 최종 책임은 투자자 본인에게 있습니다.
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
