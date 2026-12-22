"""Gemini API-powered weekly investment report generator with Google Search grounding.

Uses the `google-genai` SDK (`gemini-2.5-flash` with automatic fallback to `gemini-3.5-flash`
and `gemini-3.5-flash-lite`) plus Google Search grounding to generate a conclusion-first
Korean equity research report.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from datetime import date
from typing import Any, Optional

import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"
FALLBACK_GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)

DIAGNOSIS_LABELS = (
    "일시적 조정 가능성 높음",
    "구조적 리스크 주의",
    "관망 필요",
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _fmt_price(value: Any) -> str:
    return "N/A" if _is_missing(value) else f"${float(value):,.2f}"


def _fmt_pct(value: Any, signed: bool = False) -> str:
    if _is_missing(value):
        return "N/A"
    num = float(value)
    return f"{num:+.2f}%" if signed else f"{num:.2f}%"


def _fmt_num(value: Any, suffix: str = "") -> str:
    if _is_missing(value):
        return "N/A"
    return f"{float(value):,.2f}{suffix}"


def _fmt_per_pair(forward_pe: Any, trailing_pe: Any) -> str:
    """Format Forward PER and Trailing PER into a single compact column (e.g., '12.0x / 8.1x')."""
    fwd = "N/A" if _is_missing(forward_pe) else f"{float(forward_pe):.1f}x"
    ttm = "N/A" if _is_missing(trailing_pe) else f"{float(trailing_pe):.1f}x"
    return f"{fwd} / {ttm}"


def _build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a standard GitHub-Flavored Markdown table without external dependencies."""
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = ["| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *body_lines])


def _format_stock_rows(df: pd.DataFrame, include_new_tag: bool = True) -> str:
    """Shared formatter for passed-stock and new-entry Markdown tables."""
    headers = [
        "티커",
        "기업명",
        "섹터",
        "현재가",
        "200주선",
        "200주선 이격도",
        "52주 고점 대비",
        "ROE",
        "부채비율(D/E)",
        "Fwd / TTM PER",
        "배당수익률",
        "FCF",
        "실적발표일",
    ]
    rows: list[list[str]] = []
    for _, row in df.iterrows():
        ticker = str(row.get("ticker", "N/A")).strip()
        is_new = bool(row.get("is_new", False))
        ticker_cell = f"{ticker} [NEW]" if (include_new_tag and is_new) else ticker

        fcf_status = str(row.get("fcf_status", "N/A")).strip() or "N/A"
        earnings_date = str(row.get("next_earnings_date", "N/A")).strip() or "N/A"

        rows.append(
            [
                ticker_cell,
                str(row.get("name", "N/A")),
                str(row.get("sector", "N/A")),
                _fmt_price(row.get("current_price")),
                _fmt_price(row.get("sma_200")),
                _fmt_pct(row.get("disparity_pct"), signed=True),
                _fmt_pct(row.get("drawdown_52w_pct"), signed=True),
                _fmt_pct(row.get("roe_pct")),
                _fmt_num(row.get("debt_to_equity"), suffix="%"),
                _fmt_per_pair(row.get("forward_pe"), row.get("trailing_pe")),
                _fmt_pct(row.get("dividend_yield_pct")),
                fcf_status,
                earnings_date,
            ]
        )
    return _build_markdown_table(headers, rows)


def should_render_new_table(passed_df: pd.DataFrame) -> bool:
    """Render a separate Section 2 NEW table only when 1..9 stocks are new and not identical to all."""
    if passed_df.empty or "is_new" not in passed_df.columns:
        return False
    total_count = len(passed_df)
    new_count = int(passed_df["is_new"].fillna(False).astype(bool).sum())
    return 1 <= new_count < 10 and new_count < total_count


def format_new_entries_notice(new_count: int, summary_section_num: int) -> str:
    """Concise redirect notice when NEW entries match all stocks or number 10+."""
    return (
        f"이번 주 총 {new_count}개 종목이 신규 진입했습니다. "
        f"상세 수치는 하단 [{summary_section_num}. 전체 조건 충족 종목 요약 표]의 [NEW] 배지를 참고하세요."
    )


def format_passed_table(passed_df: pd.DataFrame) -> str:
    """Format full screening results DataFrame into a Korean Markdown table."""
    if passed_df.empty:
        return "_이번 주 조건 충족 종목 없음_"
    return _format_stock_rows(passed_df, include_new_tag=True)


def format_new_entries_table(passed_df: pd.DataFrame) -> str:
    """Format only newly detected (`is_new == True`) stocks into a Korean Markdown table."""
    if passed_df.empty or "is_new" not in passed_df.columns:
        return "이번 주 신규 진입 종목이 없습니다."
    new_df = passed_df[passed_df["is_new"] == True]  # noqa: E712
    if new_df.empty:
        return "이번 주 신규 진입 종목이 없습니다."
    return _format_stock_rows(new_df, include_new_tag=True)


def format_monthly_tracking_table(tracking_df: Optional[pd.DataFrame]) -> str:
    """Format monthly performance tracking DataFrame into a Markdown table."""
    if tracking_df is None or tracking_df.empty:
        return "_현재 추적 중인 과거 포착 종목('유지' 상태)이 없습니다._"

    headers = [
        "티커",
        "최초 포착일",
        "포착가",
        "현재가",
        "누적 수익률",
        "동기간 SPY",
        "초과수익률(Alpha)",
        "200주선 대비",
        "최신 ROE",
        "상태 변경",
        "변경 사유",
    ]
    rows: list[list[str]] = []
    for _, row in tracking_df.iterrows():
        prev_s = str(row.get("prev_status", "유지"))
        new_s = str(row.get("new_status", "유지"))
        status_display = f"{prev_s} → **{new_s}**" if prev_s != new_s else new_s
        rows.append(
            [
                str(row.get("ticker", "N/A")),
                str(row.get("first_detected_date", "N/A")),
                _fmt_price(row.get("initial_price")),
                _fmt_price(row.get("current_price")),
                _fmt_pct(row.get("cum_return_pct"), signed=True),
                _fmt_pct(row.get("spy_return_pct"), signed=True),
                _fmt_pct(row.get("alpha_pct"), signed=True),
                _fmt_pct(row.get("sma_200_pos_pct"), signed=True),
                _fmt_pct(row.get("latest_roe_pct")),
                status_display,
                str(row.get("status_reason", "")),
            ]
        )
    return _build_markdown_table(headers, rows)


def select_briefing_candidates(passed_df: pd.DataFrame, max_count: int = 5) -> pd.DataFrame:
    """Select up to 5 top briefing candidates prioritizing healthy balance sheets & positive FCF.

    Priority tiers:
        1. D/E <= 100% AND FCF == '흑자' AND is_new == True (ordered by deepest 200W SMA gap)
        2. D/E <= 100% AND FCF == '흑자' (ordered by deepest 200W SMA gap)
        3. Remaining passed stocks (ordered by is_new desc, deepest 200W SMA gap)
    """
    if passed_df.empty:
        return passed_df.copy()

    df = passed_df.copy()
    de_series = pd.to_numeric(df.get("debt_to_equity"), errors="coerce")
    fcf_series = df.get("fcf_status", pd.Series(["N/A"] * len(df), index=df.index)).astype(str)
    new_series = df.get("is_new", pd.Series([False] * len(df), index=df.index)).fillna(False).astype(bool)

    is_prime = (de_series <= 100.0) & (fcf_series == "흑자")
    df["_tier"] = 2
    df.loc[is_prime & (~new_series), "_tier"] = 1
    df.loc[is_prime & new_series, "_tier"] = 0
    df["_new_rank"] = (~new_series).astype(int)

    selected = (
        df.sort_values(by=["_tier", "_new_rank", "disparity_pct"], ascending=[True, True, True])
        .head(max_count)
        .drop(columns=["_tier", "_new_rank"])
        .reset_index(drop=True)
    )
    return selected


def _strip_trailing_disclaimer(markdown_text: str) -> str:
    """Remove redundant disclaimer lines at the bottom of the body (footer shows it once)."""
    lines = markdown_text.rstrip().splitlines()
    disclaimer_keywords = (
        "투자 판단의 최종 책임",
        "투자 판단의 책임",
        "정보 제공 목적",
        "투자 권유가 아니며",
        "면책 조항",
    )
    while lines:
        tail = lines[-1].strip()
        if not tail or tail in ("---", "***", "___"):
            lines.pop()
            continue
        if any(kw in tail for kw in disclaimer_keywords):
            lines.pop()
            continue
        break
    return "\n".join(lines).rstrip()


def _build_zero_match_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    is_monthly: bool,
    monthly_table: str,
) -> str:
    """Create a deterministic conclusion-first report when 0 stocks satisfy all criteria."""
    summary_section_num = 5 if is_monthly else 4
    sections = [
        f"# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})",
        "",
        "## 1. 이번 주 요약 & 최우선 체크 포인트",
        f"- **기준일:** {run_date.isoformat()} (KST)",
        f"- **조사 대상:** S&P 500 총 {total_tickers}개 종목 (리츠 제외 · 1차 200주선 하회 {stage1_count}개)",
        "- **최종 조건 충족 종목 수:** **0개** (주봉 200이동평균선 하회 + ROE 20% 이상 + 부채비율 150% 이하 + 리츠 제외)",
        "- **최우선 체크 포인트:** 이번 주에는 강화된 재무 건전성 기준을 충족하는 신규 저평가 우량주가 포착되지 않았습니다.",
        "",
        "## 2. 이번 주 신규 진입(NEW) 종목",
        "이번 주 신규 진입 종목이 없습니다.",
        "",
        "## 3. 핵심 종목 심층 브리핑",
        "조건 충족 종목이 없어 심층 브리핑을 생략합니다.",
    ]
    if is_monthly:
        sections.extend(
            [
                "",
                "## 4. 과거 포착 종목 월간 추적 리포트",
                monthly_table,
            ]
        )
    sections.extend(
        [
            "",
            f"## {summary_section_num}. 전체 조건 충족 종목 요약 표",
            "이번 주 조건 충족 종목 없음.",
        ]
    )
    return "\n".join(sections)


def _build_fallback_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_df: pd.DataFrame,
    new_table: str,
    passed_table: str,
    is_monthly: bool,
    monthly_table: str,
    error_reason: str,
) -> str:
    """Fallback Markdown report if Gemini API call fails after all retries."""
    summary_section_num = 5 if is_monthly else 4
    new_count = (
        int(passed_df["is_new"].fillna(False).astype(bool).sum())
        if ("is_new" in passed_df.columns and not passed_df.empty)
        else 0
    )
    if new_count == 0:
        new_section_body = "이번 주 신규 진입 종목이 없습니다."
    elif should_render_new_table(passed_df):
        new_section_body = new_table
    else:
        new_section_body = format_new_entries_notice(new_count, summary_section_num)

    sections = [
        f"# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})",
        "",
        f"> **안내:** Gemini API 리포트 생성 중 일시적 오류가 발생하여 원본 스크리닝 데이터 요약본으로 대체 발송되었습니다. (`{error_reason}`)",
        "",
        "## 1. 이번 주 요약 & 최우선 체크 포인트",
        f"- **기준일:** {run_date.isoformat()} (KST)",
        f"- **조사 대상:** S&P 500 총 {total_tickers}개 종목 (리츠 제외 · 1차 200주선 하회 {stage1_count}개)",
        f"- **최종 조건 충족 종목 수:** **{len(passed_df)}개** (신규 진입: {new_count}개)",
        "",
        "## 2. 이번 주 신규 진입(NEW) 종목",
        new_section_body,
    ]
    if is_monthly:
        sections.extend(
            [
                "",
                "## 4. 과거 포착 종목 월간 추적 리포트",
                monthly_table,
            ]
        )
    sections.extend(
        [
            "",
            f"## {summary_section_num}. 전체 조건 충족 종목 요약 표",
            passed_table,
        ]
    )
    return "\n".join(sections)


def _fetch_recent_news_context(tickers: list[str], max_per_ticker: int = 3) -> str:
    """Fetch recent news headlines from Yahoo Finance for priority briefing tickers.

    Provides real recent earnings/guidance/news context alongside Google Search grounding
    (and guarantees factual news context even if free-tier API keys hit Search grounding 429).
    """
    if not tickers:
        return ""

    blocks: list[str] = []
    for ticker in tickers:
        try:
            raw_news = yf.Ticker(ticker).news or []
            headlines: list[str] = []
            for item in raw_news:
                if not isinstance(item, dict):
                    continue
                content = item.get("content") if isinstance(item.get("content"), dict) else item
                title = str(content.get("title") or item.get("title") or "").strip()
                pub_date = str(content.get("pubDate") or "")[:10]
                if title:
                    entry = f"- [{pub_date}] {title}" if pub_date else f"- {title}"
                    headlines.append(entry)
                if len(headlines) >= max_per_ticker:
                    break
            if headlines:
                blocks.append(f"**{ticker} 최근 뉴스:**\n" + "\n".join(headlines))
        except Exception as exc:
            logger.debug("Yahoo news lookup failed for %s: %s", ticker, exc)

    if not blocks:
        return ""
    return "\n### [보조 참고 데이터] 핵심 종목 최근 뉴스 헤드라인 (Yahoo Finance)\n" + "\n\n".join(blocks) + "\n"


def _build_prompt(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_df: pd.DataFrame,
    briefing_df: pd.DataFrame,
    passed_table: str,
    new_table: str,
    is_monthly: bool,
    monthly_table: str,
    news_context: str = "",
) -> str:
    """Construct the conclusion-first Korean equity research prompt with Search grounding instructions."""
    passed_count = len(passed_df)
    new_count = (
        int(passed_df["is_new"].fillna(False).astype(bool).sum())
        if ("is_new" in passed_df.columns and not passed_df.empty)
        else 0
    )
    briefing_tickers = briefing_df["ticker"].astype(str).tolist() if not briefing_df.empty else []
    briefing_hint = ", ".join(briefing_tickers) if briefing_tickers else "없음"

    summary_section_num = 5 if is_monthly else 4
    render_new_tbl = should_render_new_table(passed_df)

    monthly_input = ""
    monthly_instruction = ""
    if is_monthly:
        monthly_input = f"""
### [입력 데이터 3] 과거 포착 종목 월간 추적 데이터 (매월 첫째 주)
{monthly_table}
"""
        monthly_instruction = """
4. `## 4. 과거 포착 종목 월간 추적 리포트`
   - 섹션 제목 바로 아래에 반드시 `[[MONTHLY_TABLE]]` 토큰을 단독 줄로 배치하세요 (원본 표가 자동 삽입됩니다).
   - 표 아래에 전체 평균 누적 수익률과 SPY 대비 초과수익률(Alpha) 흐름을 요약하고, 이번 달 상태가 변경된 종목(`졸업` 또는 `퇴출`)의 사유와 시사점, `유지` 종목 중 주목할 종목을 정리하세요.
"""

    if new_count == 0:
        new_section_rule = "- 이번 주 신규 진입 종목이 없으므로 `이번 주 신규 진입 종목이 없습니다.` 한 줄만 간결하게 기재하세요."
    elif render_new_tbl:
        new_section_rule = (
            "- 섹션 제목 바로 아래에 반드시 `[[NEW_TABLE]]` 토큰을 단독 줄로 배치하고, "
            "그 아래에 신규 진입 종목들의 섹터 분포와 공통 특징을 2~3줄로 간결하게 요약하세요."
        )
    else:
        notice_line = format_new_entries_notice(new_count, summary_section_num)
        new_section_rule = (
            f"- 신규 진입 종목이 {new_count}개로 하단 전체 요약 표와 중복되므로 **별도 표나 `[[NEW_TABLE]]` 토큰을 절대 출력하지 마세요.**\n"
            f"   - 대신 섹션 첫 줄에 반드시 다음 안내 문구를 그대로 기재하세요: `{notice_line}`\n"
            "   - 안내 문구 아래에 신규 진입 종목들의 섹터별 분포 및 핵심 공통 배경을 2~3줄로 요약하세요."
        )

    new_data_block = (
        f"\n### [입력 데이터 2] 이번 주 신규 진입(NEW) 종목\n{new_table}\n"
        if render_new_tbl
        else f"\n### [입력 데이터 2] 이번 주 신규 진입(NEW) 현황\n- 이번 주 신규 진입: 총 {new_count}개 (상세 내역은 입력 데이터 1의 `[NEW]` 종목 참조)\n"
    )

    zero_note = ""
    if passed_count == 0:
        zero_note = (
            "\n※ 주의: 이번 주 신규 조건 충족 종목은 0개입니다. 섹션 1~3에서는 "
            "'이번 주 조건 충족 종목 없음'을 명확히 안내하고, 섹션 4의 월간 추적 리포트 분석에 집중하세요.\n"
        )

    return f"""당신은 글로벌 대형 증권사의 미국 주식 전담 보수적 시니어 퀀트·리서치 애널리스트입니다.
아래 S&P 500 전수조사 데이터(조건: 주봉 200이동평균선 하회 AND ROE 20% 이상 AND 부채비율 150% 이하 AND 리츠 섹터 제외)와 **Google 검색 결과 및 최신 뉴스**를 종합하여 한국어 주간 리서치 리포트를 Markdown 형식으로 작성하세요.

### [실행 메타 정보]
- 기준일: {run_date.isoformat()} (KST)
- S&P 500 조사 대상: 총 {total_tickers}개 (리츠 섹터 및 부채비율 150% 초과/결측 종목 사전 제외)
- 1차 통과(현재가 < 200주선): {stage1_count}개
- 최종 조건 충족 종목 수: {passed_count}개 (이번 주 신규 진입 `NEW`: {new_count}개)
- 심층 브리핑 우선 선정 핵심 우량주(부채비율 100% 이하 · FCF 흑자 우선, 최대 5개): {briefing_hint}
{zero_note}
### [입력 데이터 1] 전체 조건 충족 종목 (200주선 괴리폭 큰 순)
{passed_table}
{new_data_block}{news_context}{monthly_input}

### [작성 원칙 — 반드시 준수]
- **Google 검색 그라운딩 및 최신 뉴스 활용:** 핵심 종목 심층 브리핑 작성 시 단순히 표의 수치만 추측하지 말고, Google 검색 및 제공된 최신 뉴스를 바탕으로 **최근 분기 실적, 가이던스 수정, 규제·소송 이슈, 경쟁 구도, 업황 변화 등 실제 최신 이슈**를 근거로 하락 원인을 서술하세요.
- **낙관 편향 방지 및 보수적 진단 변별 원칙 (필수):**
  - 재무 건전성(저부채·FCF 흑자)이 우수하더라도, 최근 분기 매출 성장률 둔화, 가이던스 하향, 경쟁 심화, 업황 불확실성이 확인되면 **기계적으로 `[일시적 조정 가능성 높음]`을 부여하지 마세요.**
  - 보수적인 시니어 퀀트 애널리스트 관점에서 5개 종목 간의 리스크 수준을 명확히 변별하여 `[일시적 조정 가능성 높음]`, `[관망 필요]`, `[구조적 리스크 주의]`를 객관적으로 구분해 판정하세요. (특별한 사유가 없는 한 5개 종목 모두를 동일한 등급으로 몰아서 판정하지 마세요.)
  - 각 종목 브리핑마다 투자 시 가장 주의해야 할 치명적인 리스크 요인 1가지를 **`핵심 리스크 (1줄)`** 항목으로 반드시 짚어주세요.
- **수치 정확성:** 정량 지표(현재가, 200주선 이격도, ROE, 부채비율, Fwd / TTM PER, 배당수익률, FCF, 실적발표일)는 반드시 제공된 표의 수치를 정확히 인용하세요. 입력 데이터에 없는 종목 티커를 지어내지 마세요.
- **문체 및 품질 제약:**
  - 격식 있는 한국어 금융 리서치 보고서 문체(`~합니다`, `~입니다`)를 일관되게 유지하세요.
  - 불필요한 한영 혼용(예: "밸류에이션 레벨에서 트레이딩", "모멘텀 슬로우다운")이나 번역투, 오타 없이 자연스럽고 명료한 한국어로 작성하세요. (티커·Forward PER·TTM PER·ROE·FCF 같은 표준 금융 용어만 허용)
  - **문서 맨 끝에 투자 유의 문구/면책 조항을 작성하지 마세요.** (이메일 하단 푸터에 1회만 자동 삽입됩니다.)

### [출력 구조 — 결론 우선(두괄식) 순서 엄수]
문서 제목은 `# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})`로 시작하고, 아래 섹션 순서와 제목을 정확히 따르세요:

1. `## 1. 이번 주 요약 & 최우선 체크 포인트`
   - 기준일, 조건 충족 종목 수(신규 진입 수 포함), 주요 섹터 분포 및 시장 전반의 공통 하락 배경을 3~4줄로 핵심 요약하세요.
   - 바로 아래에 **최우선 체크 포인트**를 배치하세요:
     - **관심 1순위 종목 (1개):** 부채비율이 낮고 잉여현금흐름이 견조하며 리스크 대비 반등 기대치가 가장 높은 종목과 근거
     - **경계 / 관망 종목 (1개):** 필터를 통과했더라도 실적 가시성 저하, 구조적 경쟁 심화, 또는 상대적으로 높은 부채비율(100~150%) 등으로 보수적 접근이 필요한 종목과 근거

2. `## 2. 이번 주 신규 진입(NEW) 종목`
   {new_section_rule}

3. `## 3. 핵심 종목 심층 브리핑`
   - 위에서 제시된 우선 선정 핵심 우량주({briefing_hint}) 최대 5개에 대해 종목별로 아래 형식을 정확히 지켜 작성하세요:
     - 소제목 형식: `### TICKER (기업명)` (예: `### LULU (lululemon athletica inc.)`)
     - **최신 이슈 및 하락 원인:** 실제 최근 분기 실적, 가이던스, 소송, 경쟁·업황 이슈 중심 분석
     - **재무 건전성 및 현금흐름:** ROE, 부채비율(D/E), FCF(잉여현금흐름) 흑자 여부를 종합한 수익성의 질 평가
     - **밸류에이션 및 일정:** Fwd / TTM PER, 배당수익률, 52주 고점 대비 낙폭, 다음 실적발표일 기준 투자 포인트
     - **핵심 리스크 (1줄):** 투자 시 가장 주의해야 할 치명적인 리스크 요인 1가지를 구체적으로 1줄 요약
     - **1줄 진단:** 반드시 `[일시적 조정 가능성 높음]`, `[관망 필요]`, `[구조적 리스크 주의]` 중 **정확히 하나를 대괄호 포함하여 맨 앞에 표기**한 뒤 보수적 관점의 1줄 근거 작성 (5개 종목의 리스크 강도에 따라 등급을 객관적으로 구분할 것)
{monthly_instruction}
{summary_section_num}. `## {summary_section_num}. 전체 조건 충족 종목 요약 표`
   - 섹션 제목 바로 아래에 반드시 `[[PASSED_TABLE]]` 토큰을 단독 줄로 배치하세요 (정확한 원본 표가 자동 삽입되므로 표를 직접 옮겨 적지 마세요).
"""


def extract_diagnoses(report_markdown: str, tickers: list[str]) -> dict[str, str]:
    """Parse per-ticker 1-line diagnosis tags from Gemini's Section 3 output."""
    diagnoses: dict[str, str] = {}
    if not report_markdown or not tickers:
        return diagnoses

    label_pattern = "|".join(re.escape(label) for label in DIAGNOSIS_LABELS)
    diag_regex = re.compile(rf"\[({label_pattern})\]")

    blocks = re.split(r"(?m)^###\s+", report_markdown)
    for block in blocks[1:]:
        first_line = block.splitlines()[0] if block.splitlines() else ""
        matched_ticker: Optional[str] = None
        for ticker in tickers:
            if re.search(rf"(?<![A-Za-z0-9\-]){re.escape(ticker)}(?![A-Za-z0-9\-])", first_line):
                matched_ticker = ticker
                break
        if matched_ticker is None:
            continue

        match = diag_regex.search(block)
        if match:
            diagnoses[matched_ticker] = match.group(1)

    return diagnoses


def _inject_tables(
    text: str,
    passed_table: str,
    new_table: str,
    render_new_tbl: bool,
    new_notice: str,
    is_monthly: bool,
    monthly_table: str,
) -> str:
    """Deterministically replace table placeholder tokens with exact calculated Markdown tables."""
    text = re.sub(
        r"`?(?:\[\[PASSED_TABLE\]\]|\{\{?PASSED_TABLE\}\}?)`?",
        lambda _: passed_table,
        text,
    )
    new_replacement = new_table if render_new_tbl else new_notice
    text = re.sub(
        r"`?(?:\[\[NEW_TABLE\]\]|\{\{?NEW_TABLE\}\}?)`?",
        lambda _: new_replacement,
        text,
    )
    if is_monthly:
        text = re.sub(
            r"`?(?:\[\[MONTHLY_TABLE\]\]|\{\{?MONTHLY_TABLE\}\}?)`?",
            lambda _: monthly_table,
            text,
        )
    return text


def generate_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_df: pd.DataFrame,
    is_monthly: bool = False,
    monthly_df: Optional[pd.DataFrame] = None,
    max_retries: int = 2,
) -> tuple[str, dict[str, str]]:
    """Generate the weekly Markdown report via Gemini API with Google Search grounding.

    Returns:
        (report_markdown, diagnoses_by_ticker)
    """
    passed_table = format_passed_table(passed_df)
    new_table = format_new_entries_table(passed_df)
    monthly_table = format_monthly_tracking_table(monthly_df) if is_monthly else ""
    passed_tickers = passed_df["ticker"].astype(str).tolist() if not passed_df.empty else []

    if passed_df.empty and (not is_monthly or monthly_df is None or monthly_df.empty):
        logger.info("0 stocks passed criteria; generating deterministic zero-match report.")
        report = _build_zero_match_report(
            run_date=run_date,
            total_tickers=total_tickers,
            stage1_count=stage1_count,
            is_monthly=is_monthly,
            monthly_table=monthly_table,
        )
        return report, {}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.error("GEMINI_API_KEY is missing; falling back to raw data report.")
        fallback = _build_fallback_report(
            run_date=run_date,
            total_tickers=total_tickers,
            stage1_count=stage1_count,
            passed_df=passed_df,
            new_table=new_table,
            passed_table=passed_table,
            is_monthly=is_monthly,
            monthly_table=monthly_table,
            error_reason="GEMINI_API_KEY 미설정",
        )
        return fallback, {}

    briefing_df = select_briefing_candidates(passed_df, max_count=5)
    briefing_tickers = briefing_df["ticker"].astype(str).tolist() if not briefing_df.empty else []
    news_context = _fetch_recent_news_context(briefing_tickers)
    prompt = _build_prompt(
        run_date=run_date,
        total_tickers=total_tickers,
        stage1_count=stage1_count,
        passed_df=passed_df,
        briefing_df=briefing_df,
        passed_table=passed_table,
        new_table=new_table,
        is_monthly=is_monthly,
        monthly_table=monthly_table,
        news_context=news_context,
    )

    configured_model = os.getenv("GEMINI_MODEL", "").strip()
    candidate_models: list[str] = []
    if configured_model:
        candidate_models.append(configured_model)
    for model_name in FALLBACK_GEMINI_MODELS:
        if model_name not in candidate_models:
            candidate_models.append(model_name)

    render_new_tbl = should_render_new_table(passed_df)
    new_count = (
        int(passed_df["is_new"].fillna(False).astype(bool).sum())
        if ("is_new" in passed_df.columns and not passed_df.empty)
        else 0
    )
    summary_section_num = 5 if is_monthly else 4
    new_notice = (
        "이번 주 신규 진입 종목이 없습니다."
        if new_count == 0
        else format_new_entries_notice(new_count, summary_section_num)
    )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )
    last_error: Optional[Exception] = None

    for model_name in candidate_models:
        use_search_grounding = True
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                logger.info(
                    "Calling Gemini API (%s, google_search=%s) attempt %d/%d...",
                    model_name,
                    use_search_grounding,
                    attempt,
                    max_retries,
                )
                config_kwargs: dict[str, Any] = {"temperature": 0.3}
                if use_search_grounding:
                    config_kwargs["tools"] = [{"google_search": {}}]

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Gemini API returned an empty response.")

                text = _inject_tables(
                    text=text,
                    passed_table=passed_table,
                    new_table=new_table,
                    render_new_tbl=render_new_tbl,
                    new_notice=new_notice,
                    is_monthly=is_monthly,
                    monthly_table=monthly_table,
                )
                label_pattern = "|".join(re.escape(label) for label in DIAGNOSIS_LABELS)
                text = re.sub(rf"\[\[({label_pattern})\]\]", r"[\1]", text)
                text = _strip_trailing_disclaimer(text)

                diagnoses = extract_diagnoses(text, passed_tickers)
                logger.info(
                    "Gemini report generated successfully via %s (grounding=%s, %d chars, %d diagnoses extracted).",
                    model_name,
                    use_search_grounding,
                    len(text),
                    len(diagnoses),
                )
                return text, diagnoses

            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    logger.warning(
                        "Model %s is unavailable (404 NOT_FOUND); trying next fallback model.",
                        model_name,
                    )
                    break

                if use_search_grounding and (
                    "429" in err_str
                    or "RESOURCE_EXHAUSTED" in err_str
                    or "INVALID_ARGUMENT" in err_str
                    or ("400" in err_str and "search" in err_str.lower())
                ):
                    logger.warning(
                        "Google Search grounding unavailable/quota-limited on %s (%s); "
                        "retrying without google_search tool using Yahoo Finance news context.",
                        model_name,
                        err_str[:160],
                    )
                    use_search_grounding = False
                    attempt = 0  # Give non-search mode full retry budget on this model
                    continue

                wait_sec = 2**attempt
                logger.warning(
                    "Gemini API (%s, google_search=%s) call failed on attempt %d/%d: %s",
                    model_name,
                    use_search_grounding,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(wait_sec)

    logger.error("All Gemini API retries exhausted; using fallback report.")
    fallback = _build_fallback_report(
        run_date=run_date,
        total_tickers=total_tickers,
        stage1_count=stage1_count,
        passed_df=passed_df,
        new_table=new_table,
        passed_table=passed_table,
        is_monthly=is_monthly,
        monthly_table=monthly_table,
        error_reason=str(last_error),
    )
    return fallback, {}
