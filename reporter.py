"""Gemini API-powered weekly investment report generator.

Uses the `google-genai` SDK (`gemini-2.5-flash`) to turn S&P 500 screening results
and optional monthly tracking data into a structured Korean Markdown report.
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
    if pd.isna(value):
        return True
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


def _build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a standard GitHub-Flavored Markdown table without external dependencies."""
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = ["| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *body_lines])


def format_passed_table(passed_df: pd.DataFrame) -> str:
    """Format screening results DataFrame into a clean Korean Markdown table."""
    if passed_df.empty:
        return "_이번 주 조건 충족 종목 없음_"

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
        "Forward PER",
        "배당수익률",
    ]
    rows: list[list[str]] = []
    for _, row in passed_df.iterrows():
        rows.append(
            [
                str(row.get("ticker", "N/A")),
                str(row.get("name", "N/A")),
                str(row.get("sector", "N/A")),
                _fmt_price(row.get("current_price")),
                _fmt_price(row.get("sma_200")),
                _fmt_pct(row.get("disparity_pct"), signed=True),
                _fmt_pct(row.get("drawdown_52w_pct"), signed=True),
                _fmt_pct(row.get("roe_pct")),
                _fmt_num(row.get("debt_to_equity"), suffix="%"),
                _fmt_num(row.get("forward_pe"), suffix="x"),
                _fmt_pct(row.get("dividend_yield_pct")),
            ]
        )
    return _build_markdown_table(headers, rows)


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


def _build_zero_match_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    is_monthly: bool,
    monthly_table: str,
) -> str:
    """Create a deterministic report when 0 stocks satisfy both criteria."""
    sections = [
        f"# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})",
        "",
        "## 1. 이번 주 요약",
        f"- **기준일:** {run_date.isoformat()} (KST)",
        f"- **조사 대상:** S&P 500 총 {total_tickers}개 종목 (1차 200주선 하회: {stage1_count}개)",
        "- **조건 충족 종목 수:** **0개** (주봉 200이동평균선 하회 + ROE 20% 이상)",
        "- **요약:** 이번 주 조건 충족 종목이 없습니다. 고ROE 우량주들이 전반적으로 200주선 상단에서 견조한 흐름을 유지하고 있어 신규 저평가 매수 후보가 포착되지 않았습니다.",
        "",
        "## 2. 전수조사 통과 전체 종목 요약 표",
        "이번 주 조건 충족 종목 없음.",
        "",
        "## 3. 핵심 종목 심층 브리핑",
        "해당 종목이 없어 심층 브리핑을 생략합니다.",
        "",
        "## 4. 최우선 체크 포인트",
        "- **관심 1순위 종목:** 없음 (신규 포착 종목 부재)",
        "- **가치 함정 경계 종목:** 없음",
    ]
    if is_monthly:
        sections.extend(
            [
                "",
                "## 5. 과거 포착 종목 월간 추적 리포트",
                monthly_table,
            ]
        )
    return "\n".join(sections)


def _build_fallback_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_df: pd.DataFrame,
    passed_table: str,
    is_monthly: bool,
    monthly_table: str,
    error_reason: str,
) -> str:
    """Fallback Markdown report if Gemini API call fails after retries."""
    sections = [
        f"# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})",
        "",
        f"> **안내:** Gemini API 리포트 생성 중 일시적 오류가 발생하여 원본 스크리닝 데이터 요약본으로 대체 발송되었습니다. (`{error_reason}`)",
        "",
        "## 1. 이번 주 요약",
        f"- **기준일:** {run_date.isoformat()} (KST)",
        f"- **조사 대상:** S&P 500 총 {total_tickers}개 종목 (1차 200주선 하회: {stage1_count}개)",
        f"- **최종 조건 충족 종목 수:** **{len(passed_df)}개**",
        "",
        "## 2. 전수조사 통과 전체 종목 요약 표 (200주선 괴리폭 큰 순)",
        passed_table,
    ]
    if is_monthly:
        sections.extend(
            [
                "",
                "## 5. 과거 포착 종목 월간 추적 리포트",
                monthly_table,
            ]
        )
    return "\n".join(sections)


def _build_prompt(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_count: int,
    passed_table: str,
    is_monthly: bool,
    monthly_table: str,
) -> str:
    """Construct the structured Korean analysis prompt for Gemini."""
    monthly_input = ""
    monthly_instruction = ""
    if is_monthly:
        monthly_input = f"""
### [입력 데이터 2] 과거 포착 종목 월간 추적 데이터 (매월 첫째 주)
{monthly_table}
"""
        monthly_instruction = """
5. `## 5. 과거 포착 종목 월간 추적 리포트`
   - 섹션 제목 바로 아래에 반드시 `[[MONTHLY_TABLE]]` 토큰을 단독 줄로 그대로 배치하세요 (정확한 원본 표가 자동 삽입되므로 표를 직접 다시 옮겨 적지 마세요).
   - 표 아래에 전체 평균 누적 수익률 및 SPY 대비 초과수익률(Alpha) 흐름을 요약하고, 이번 달 상태가 변경된 종목(`졸업` 또는 `퇴출`)의 사유와 시사점, `유지` 종목 중 주목할 만한 종목을 짚어주세요.
"""

    zero_note = ""
    if passed_count == 0:
        zero_note = (
            "\n※ 주의: 이번 주 신규 조건 충족 종목은 0개입니다. 섹션 1~4에서는 "
            "'이번 주 조건 충족 종목 없음'을 명확히 안내하고, 섹션 5의 월간 추적 리포트 분석에 집중하세요.\n"
        )

    return f"""당신은 미국 주식 펀더멘털 및 기술적 분석에 정통한 시니어 퀀트·가치투자 애널리스트입니다.
아래 S&P 500 전수조사 데이터(조건: 주봉 200이동평균선 하회 AND ROE 20% 이상)를 바탕으로 한국어 주간 심층 리포트를 Markdown 형식으로 작성하세요.

### [실행 메타 정보]
- 기준일: {run_date.isoformat()} (KST)
- 전체 조사 종목 수: {total_tickers}개
- 1차 통과(현재가 < 200주선): {stage1_count}개
- 최종 통과(ROE >= 20%): {passed_count}개
- 정렬 기준: 200주선 대비 하락 괴리폭이 큰 순 (이격도 내림차순: 가장 크게 눌린 종목이 최상단)
{zero_note}
### [입력 데이터 1] 이번 주 전수조사 통과 전체 종목
{passed_table}
{monthly_input}

### [작성 지침 — 반드시 아래 구조와 규칙을 준수하세요]
- 문서 제목은 `# S&P 500 주간 스크리닝 리포트 ({run_date.isoformat()})`로 시작하세요.
- 입력 데이터에 없는 수치를 지어내지 말고, 정량 지표는 반드시 제공된 표의 수치를 정확히 인용하세요.
- 부채비율(D/E)이 과도하게 높거나(예: 200% 이상) 자사주 매입/자본잠식 영향으로 ROE가 인위적으로 부풀려졌을 가능성(ROE 착시)을 날카롭게 점검하세요.
- 아래 섹션 번호와 제목을 정확히 사용하세요:

1. `## 1. 이번 주 요약`
   - 기준일, 조건 충족 종목 수, 주로 포착된 섹터 분포 및 거시·업종 차원의 공통 하락 배경을 3~5줄로 핵심 요약하세요.

2. `## 2. 전수조사 통과 전체 종목 요약 표`
   - 섹션 제목 바로 아래에 반드시 `[[PASSED_TABLE]]` 토큰을 단독 줄로 그대로 배치하세요 (정확한 원본 표가 자동 삽입되므로 41개 등의 긴 표를 직접 다시 옮겨 적지 마세요).

3. `## 3. 핵심 종목 심층 브리핑`
   - 통과 종목 중 주목도가 높은 **최대 5개** 종목을 선정해 종목별로 아래 형식에 맞춰 분석하세요:
     - 소제목 형식: `### TICKER (기업명)` (예: `### NKE (NIKE, Inc.)`)
     - **하락 원인 및 배경:** 최근 주가가 200주선 아래로 내려온 핵심 요인
     - **고부채 / ROE 착시 점검:** D/E 비율과 자본구조 관점에서 높은 ROE의 질(Quality) 평가
     - **밸류에이션 점검:** Forward PER, 52주 고점 대비 낙폭, 배당수익률 기준 가격 매력도
     - **1줄 진단:** 반드시 `[일시적 조정 가능성 높음]`, `[구조적 리스크 주의]`, `[관망 필요]` 중 **정확히 하나를 대괄호 포함하여 맨 앞에 표기**한 뒤 1줄 근거 작성 (예: `[일시적 조정 가능성 높음] 브랜드 해자는 견고하나 단기 재고 조정 구간`)

4. `## 4. 최우선 체크 포인트`
   - **관심 1순위 종목 (1개):** 리스크 대비 반등 기대치가 가장 높은 종목과 이유
   - **가치 함정 경계 종목 (1개):** 높은 ROE에도 불구하고 추격 매수를 주의해야 할 종목과 이유
{monthly_instruction}

마지막에 짧은 투자 유의 문구(본 리포트는 정량 데이터 기반 정보 제공 목적이며 투자 판단의 책임은 본인에게 있음)를 한 줄 추가하세요.
"""


def extract_diagnoses(report_markdown: str, tickers: list[str]) -> dict[str, str]:
    """Parse per-ticker 1-line diagnosis tags from Gemini's Section 3 output."""
    diagnoses: dict[str, str] = {}
    if not report_markdown or not tickers:
        return diagnoses

    label_pattern = "|".join(re.escape(label) for label in DIAGNOSIS_LABELS)
    diag_regex = re.compile(rf"\[({label_pattern})\]")

    # Split by level-3 headings (### TICKER ...) to associate diagnoses cleanly per ticker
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


def generate_report(
    run_date: date,
    total_tickers: int,
    stage1_count: int,
    passed_df: pd.DataFrame,
    is_monthly: bool = False,
    monthly_df: Optional[pd.DataFrame] = None,
    max_retries: int = 3,
) -> tuple[str, dict[str, str]]:
    """Generate the weekly Markdown report via Gemini API and extract 1-line diagnoses.

    Returns:
        (report_markdown, diagnoses_by_ticker)
    """
    passed_table = format_passed_table(passed_df)
    monthly_table = format_monthly_tracking_table(monthly_df) if is_monthly else ""
    passed_tickers = passed_df["ticker"].astype(str).tolist() if not passed_df.empty else []

    # Fast deterministic path when 0 stocks passed AND there is no active monthly table to analyze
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
            passed_table=passed_table,
            is_monthly=is_monthly,
            monthly_table=monthly_table,
            error_reason="GEMINI_API_KEY 미설정",
        )
        return fallback, {}

    prompt = _build_prompt(
        run_date=run_date,
        total_tickers=total_tickers,
        stage1_count=stage1_count,
        passed_count=len(passed_df),
        passed_table=passed_table,
        is_monthly=is_monthly,
        monthly_table=monthly_table,
    )

    configured_model = os.getenv("GEMINI_MODEL", "").strip()
    candidate_models: list[str] = []
    if configured_model:
        candidate_models.append(configured_model)
    for model_name in FALLBACK_GEMINI_MODELS:
        if model_name not in candidate_models:
            candidate_models.append(model_name)

    client = genai.Client(api_key=api_key)
    last_error: Optional[Exception] = None

    for model_name in candidate_models:
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Calling Gemini API (%s) attempt %d/%d...",
                    model_name,
                    attempt,
                    max_retries,
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                    ),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Gemini API returned an empty response.")

                # Deterministically inject exact calculated tables so LLM never introduces transcription typos
                text = re.sub(
                    r"`?(?:\[\[PASSED_TABLE\]\]|\{\{?PASSED_TABLE\}\}?)`?",
                    lambda _: passed_table,
                    text,
                )
                if is_monthly:
                    text = re.sub(
                        r"`?(?:\[\[MONTHLY_TABLE\]\]|\{\{?MONTHLY_TABLE\}\}?)`?",
                        lambda _: monthly_table,
                        text,
                    )

                diagnoses = extract_diagnoses(text, passed_tickers)
                logger.info(
                    "Gemini report generated successfully via %s (%d chars, %d diagnoses extracted).",
                    model_name,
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

                wait_sec = 2**attempt
                logger.warning(
                    "Gemini API (%s) call failed on attempt %d/%d: %s",
                    model_name,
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
        passed_table=passed_table,
        is_monthly=is_monthly,
        monthly_table=monthly_table,
        error_reason=str(last_error),
    )
    return fallback, {}
