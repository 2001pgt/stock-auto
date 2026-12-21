"""S&P 500 2-stage weekly stock screener.

Stage 1: Bulk download 5y weekly OHLC data (excluding Real Estate) and filter
         stocks trading below their 200-week SMA.
Stage 2: Query yfinance `.info` only for Stage 1 candidates and filter for:
         - Non-Real Estate sector (double-checked against Yahoo sector)
         - ROE >= 20%
         - 0 <= Debt-to-Equity <= 150% (eliminates high-leverage / negative-equity ROE distortion)
         Then enrich passed stocks with Trailing PER, FCF status, and next earnings date.
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Optional

import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

SMA_WINDOW = 200
ROE_THRESHOLD = 0.20
MAX_DEBT_TO_EQUITY = 150.0  # Yahoo Finance reports D/E as percentage (150.0 == 150% == 1.5x)
MAX_REASONABLE_DIV_YIELD_PCT = 25.0
EXCLUDED_SECTORS = {"Real Estate"}
DOWNLOAD_CHUNK_SIZE = 100
INFO_REQUEST_DELAY_SEC = 0.25

PASSED_COLUMNS = [
    "ticker",
    "name",
    "sector",
    "current_price",
    "sma_200",
    "disparity_pct",
    "drawdown_52w_pct",
    "roe_pct",
    "debt_to_equity",
    "forward_pe",
    "trailing_pe",
    "dividend_yield_pct",
    "fcf_status",
    "free_cashflow",
    "next_earnings_date",
    "is_new",
]


@dataclass
class ScreeningResult:
    """Container for full screening results and reusable market snapshots."""

    passed_df: pd.DataFrame
    total_tickers: int
    excluded_reit_count: int
    stage1_count: int
    skipped_count: int
    weekly_snapshot: dict[str, dict[str, float]] = field(default_factory=dict)
    roe_cache: dict[str, Optional[float]] = field(default_factory=dict)


def _to_finite_float(value: Any) -> Optional[float]:
    """Convert value to a finite float, or return None if missing/invalid."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _to_positive_float(value: Any) -> Optional[float]:
    """Convert value to a strictly positive finite float, else None."""
    num = _to_finite_float(value)
    if num is None or num <= 0:
        return None
    return num


def fetch_sp500_tickers(
    max_retries: int = 3,
    timeout: int = 15,
) -> dict[str, dict[str, str]]:
    """Fetch current S&P 500 constituents from Wikipedia.

    Replaces '.' with '-' in ticker symbols to match Yahoo Finance format
    (e.g., BRK.B -> BRK-B).
    """
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                WIKI_SP500_URL,
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            tables = pd.read_html(io.StringIO(response.text), flavor="lxml")
            if not tables:
                raise ValueError("Wikipedia page returned no HTML tables.")

            constituents_df = None
            for table in tables:
                if "Symbol" in table.columns:
                    constituents_df = table
                    break

            if constituents_df is None:
                raise ValueError("Could not find 'Symbol' column in Wikipedia S&P 500 table.")

            ticker_meta: dict[str, dict[str, str]] = {}
            for _, row in constituents_df.iterrows():
                raw_symbol = str(row.get("Symbol", "")).strip()
                if not raw_symbol or raw_symbol.lower() == "nan":
                    continue
                yf_ticker = raw_symbol.replace(".", "-")
                name = str(row.get("Security", yf_ticker)).strip()
                sector = str(row.get("GICS Sector", "N/A")).strip()
                ticker_meta[yf_ticker] = {
                    "name": name if name and name.lower() != "nan" else yf_ticker,
                    "sector": sector if sector and sector.lower() != "nan" else "N/A",
                }

            if not ticker_meta:
                raise ValueError("Parsed 0 tickers from Wikipedia S&P 500 table.")

            logger.info("Fetched %d S&P 500 tickers from Wikipedia.", len(ticker_meta))
            return ticker_meta

        except Exception as exc:
            last_error = exc
            wait_sec = 2**attempt
            logger.warning(
                "Wikipedia S&P 500 fetch attempt %d/%d failed: %s",
                attempt,
                max_retries,
                exc,
            )
            if attempt < max_retries:
                time.sleep(wait_sec)

    raise RuntimeError(f"Failed to fetch S&P 500 tickers from Wikipedia: {last_error}") from last_error


def _extract_ticker_series(
    df: pd.DataFrame,
    ticker: str,
    field_name: str,
) -> Optional[pd.Series]:
    """Safely extract a single price field series for a ticker from yf.download output."""
    if df is None or df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0)
        level1 = df.columns.get_level_values(1)

        if ticker in level0:
            sub = df[ticker]
            if isinstance(sub, pd.DataFrame) and field_name in sub.columns:
                series = sub[field_name]
                return series.iloc[:, 0] if isinstance(series, pd.DataFrame) else series
        if field_name in level0 and ticker in level1:
            series = df[field_name][ticker]
            return series.iloc[:, 0] if isinstance(series, pd.DataFrame) else series
        return None

    if field_name in df.columns:
        series = df[field_name]
        return series.iloc[:, 0] if isinstance(series, pd.DataFrame) else series
    return None


def _download_weekly_chunk(
    tickers: list[str],
    max_retries: int = 2,
) -> Optional[pd.DataFrame]:
    """Download 5-year weekly adjusted OHLC data for a batch of tickers."""
    for attempt in range(1, max_retries + 1):
        try:
            data = yf.download(
                tickers=tickers,
                period="5y",
                interval="1wk",
                auto_adjust=True,
                threads=True,
                group_by="ticker",
                progress=False,
            )
            if data is not None and not data.empty:
                return data
            logger.warning(
                "Empty weekly download for chunk of %d tickers (attempt %d/%d).",
                len(tickers),
                attempt,
                max_retries,
            )
        except Exception as exc:
            logger.warning(
                "Weekly download failed for chunk (attempt %d/%d): %s",
                attempt,
                max_retries,
                exc,
            )
        if attempt < max_retries:
            time.sleep(2 * attempt)
    return None


def _fetch_ticker_info(ticker: str, max_retries: int = 2) -> Optional[tuple[yf.Ticker, dict[str, Any]]]:
    """Fetch Yahoo Finance Ticker object and `.info` dict with retry and exception isolation."""
    for attempt in range(1, max_retries + 1):
        try:
            ticker_obj = yf.Ticker(ticker)
            info = ticker_obj.info
            if isinstance(info, dict) and info:
                return ticker_obj, info
        except Exception as exc:
            logger.warning(
                "Failed to fetch .info for %s (attempt %d/%d): %s",
                ticker,
                attempt,
                max_retries,
                exc,
            )
        if attempt < max_retries:
            time.sleep(1.5 * attempt)
    return None


def _extract_dividend_yield_pct(
    info: dict[str, Any],
    current_price: float,
) -> Optional[float]:
    """Normalize Yahoo Finance dividend yield into percentage points with anomaly validation."""
    candidates: list[float] = []

    div_rate = _to_finite_float(info.get("dividendRate"))
    if div_rate is not None and div_rate >= 0 and current_price > 0:
        candidates.append((div_rate / current_price) * 100.0)

    trailing_yield = _to_finite_float(info.get("trailingAnnualDividendYield"))
    if trailing_yield is not None and trailing_yield >= 0:
        pct = trailing_yield * 100.0 if trailing_yield <= 1.0 else trailing_yield
        candidates.append(pct)

    raw_yield = _to_finite_float(info.get("dividendYield"))
    if raw_yield is not None and raw_yield >= 0:
        # yfinance >= 0.2.54 frequently returns dividendYield already as percentage points.
        pct = raw_yield if raw_yield > 0.25 else raw_yield * 100.0
        candidates.append(pct)

    for pct in candidates:
        if 0.0 <= pct <= MAX_REASONABLE_DIV_YIELD_PCT:
            return round(pct, 2)

    return None


def _classify_fcf_status(free_cashflow: Optional[float]) -> str:
    """Classify Free Cash Flow into Korean status label."""
    if free_cashflow is None:
        return "N/A"
    if free_cashflow > 0:
        return "흑자"
    if free_cashflow < 0:
        return "적자"
    return "보합"


def _coerce_to_date(value: Any) -> Optional[date]:
    """Convert date/datetime/Timestamp/ISO string into a `datetime.date`."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return pd.Timestamp(value).date()
        except Exception:
            return None
    return None


def _fetch_next_earnings_date(
    ticker_obj: Optional[yf.Ticker],
    info: dict[str, Any],
) -> str:
    """Extract upcoming earnings date (YYYY-MM-DD) from `ticker.calendar` with `.info` fallback."""
    found_dates: list[date] = []

    if ticker_obj is not None:
        try:
            cal = ticker_obj.calendar
            if isinstance(cal, dict):
                raw_dates = cal.get("Earnings Date")
                if isinstance(raw_dates, (list, tuple, pd.Series, pd.Index)):
                    for item in raw_dates:
                        d = _coerce_to_date(item)
                        if d is not None:
                            found_dates.append(d)
                else:
                    d = _coerce_to_date(raw_dates)
                    if d is not None:
                        found_dates.append(d)
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                if "Earnings Date" in cal.index:
                    for item in cal.loc["Earnings Date"].tolist():
                        d = _coerce_to_date(item)
                        if d is not None:
                            found_dates.append(d)
                elif "Earnings Date" in cal.columns:
                    for item in cal["Earnings Date"].tolist():
                        d = _coerce_to_date(item)
                        if d is not None:
                            found_dates.append(d)
        except Exception as exc:
            logger.debug("ticker.calendar lookup failed: %s", exc)

    if not found_dates:
        for key in ("earningsTimestampStart", "earningsTimestamp"):
            ts = _to_finite_float(info.get(key))
            if ts is not None and ts > 0:
                try:
                    found_dates.append(datetime.fromtimestamp(ts, tz=timezone.utc).date())
                    break
                except (OSError, OverflowError, ValueError):
                    continue

    if not found_dates:
        return "N/A"

    today_utc = datetime.now(timezone.utc).date()
    upcoming = sorted(d for d in found_dates if d >= today_utc)
    chosen = upcoming[0] if upcoming else sorted(found_dates)[-1]
    return chosen.isoformat()


def run_screening(limit: Optional[int] = None) -> ScreeningResult:
    """Execute full 2-stage S&P 500 screening pipeline with strict quality filters.

    Filters applied:
        1. Exclude Real Estate (REIT) sector
        2. Current price < 200-week SMA
        3. ROE >= 20%
        4. 0 <= Debt-to-Equity <= 150% (excludes missing / negative-equity / high-leverage distortions)

    Returns:
        ScreeningResult sorted by largest downward gap from 200-week SMA (disparity_pct ascending).
    """
    ticker_meta = fetch_sp500_tickers()
    total_constituents = len(ticker_meta)

    # Pre-filter Real Estate constituents from Wikipedia metadata to avoid unnecessary API calls
    filtered_tickers: list[str] = []
    excluded_reit_count = 0
    for sym, meta in ticker_meta.items():
        if meta.get("sector", "").strip() in EXCLUDED_SECTORS:
            excluded_reit_count += 1
            continue
        filtered_tickers.append(sym)

    if limit is not None and limit > 0:
        filtered_tickers = filtered_tickers[:limit]
        logger.info("Limiting screening universe to first %d non-REIT tickers.", len(filtered_tickers))

    logger.info(
        "Universe prepared: %d total S&P 500 constituents (%d Real Estate excluded -> %d screened).",
        total_constituents,
        excluded_reit_count,
        len(filtered_tickers),
    )

    weekly_snapshot: dict[str, dict[str, float]] = {}
    stage1_candidates: list[dict[str, Any]] = []
    skipped_count = 0

    logger.info(
        "Stage 1: Downloading 5y weekly prices for %d tickers in chunks of %d...",
        len(filtered_tickers),
        DOWNLOAD_CHUNK_SIZE,
    )

    for start_idx in range(0, len(filtered_tickers), DOWNLOAD_CHUNK_SIZE):
        chunk = filtered_tickers[start_idx : start_idx + DOWNLOAD_CHUNK_SIZE]
        chunk_df = _download_weekly_chunk(chunk)
        if chunk_df is None:
            logger.warning(
                "Skipping chunk [%d:%d] due to repeated download failures.",
                start_idx,
                start_idx + len(chunk),
            )
            skipped_count += len(chunk)
            continue

        for ticker in chunk:
            try:
                close_series = _extract_ticker_series(chunk_df, ticker, "Close")
                if close_series is None:
                    skipped_count += 1
                    continue

                closes = close_series.dropna()
                if len(closes) < SMA_WINDOW:
                    logger.debug(
                        "Skipping %s: insufficient weekly history (%d < %d).",
                        ticker,
                        len(closes),
                        SMA_WINDOW,
                    )
                    skipped_count += 1
                    continue

                current_price = _to_finite_float(closes.iloc[-1])
                sma_200 = _to_finite_float(closes.rolling(window=SMA_WINDOW).mean().iloc[-1])
                if current_price is None or sma_200 is None or sma_200 <= 0:
                    skipped_count += 1
                    continue

                disparity_pct = ((current_price - sma_200) / sma_200) * 100.0
                weekly_snapshot[ticker] = {
                    "current_price": current_price,
                    "sma_200": sma_200,
                    "disparity_pct": disparity_pct,
                }

                if current_price < sma_200:
                    high_series = _extract_ticker_series(chunk_df, ticker, "High")
                    high_52w: Optional[float] = None
                    if high_series is not None:
                        valid_highs = high_series.dropna().tail(52)
                        if not valid_highs.empty:
                            high_52w = _to_finite_float(valid_highs.max())
                    if high_52w is None:
                        high_52w = _to_finite_float(closes.tail(52).max())

                    stage1_candidates.append(
                        {
                            "ticker": ticker,
                            "current_price": current_price,
                            "sma_200": sma_200,
                            "disparity_pct": disparity_pct,
                            "weekly_high_52w": high_52w,
                        }
                    )
            except Exception as exc:
                logger.warning("Stage 1 error for %s (skipped): %s", ticker, exc)
                skipped_count += 1

    stage1_count = len(stage1_candidates)
    logger.info(
        "Stage 1 complete: %d/%d non-REIT stocks below 200-week SMA (skipped: %d).",
        stage1_count,
        len(filtered_tickers),
        skipped_count,
    )

    passed_rows: list[dict[str, Any]] = []
    roe_cache: dict[str, Optional[float]] = {}
    excluded_high_de_count = 0

    logger.info(
        "Stage 2: Filtering ROE >= 20%%, 0 <= D/E <= %.0f%%, and non-REIT for %d candidates...",
        MAX_DEBT_TO_EQUITY,
        stage1_count,
    )
    for idx, candidate in enumerate(stage1_candidates, start=1):
        ticker = candidate["ticker"]
        try:
            fetched = _fetch_ticker_info(ticker)
            if fetched is None:
                logger.warning("Skipping %s in Stage 2: .info unavailable.", ticker)
                skipped_count += 1
                continue

            ticker_obj, info = fetched
            meta = ticker_meta.get(ticker, {})
            sector = str(info.get("sector") or meta.get("sector", "N/A")).strip()

            # Double-check Real Estate exclusion against Yahoo Finance sector
            if sector in EXCLUDED_SECTORS:
                excluded_reit_count += 1
                continue

            roe_raw = _to_finite_float(info.get("returnOnEquity"))
            roe_cache[ticker] = roe_raw
            if roe_raw is None or roe_raw < ROE_THRESHOLD:
                continue

            # Exclude missing, negative-equity, or high-leverage (D/E > 150%) stocks
            debt_to_equity = _to_finite_float(info.get("debtToEquity"))
            if (
                debt_to_equity is None
                or debt_to_equity < 0.0
                or debt_to_equity > MAX_DEBT_TO_EQUITY
            ):
                excluded_high_de_count += 1
                continue

            current_price = candidate["current_price"]
            sma_200 = candidate["sma_200"]
            disparity_pct = candidate["disparity_pct"]

            info_high_52w = _to_positive_float(info.get("fiftyTwoWeekHigh"))
            high_52w = info_high_52w if info_high_52w is not None else candidate["weekly_high_52w"]
            drawdown_52w_pct: Optional[float] = None
            if high_52w is not None and high_52w > 0:
                drawdown_52w_pct = round(((current_price - high_52w) / high_52w) * 100.0, 2)

            forward_pe = _to_positive_float(info.get("forwardPE"))
            trailing_pe = _to_positive_float(info.get("trailingPE"))
            dividend_yield_pct = _extract_dividend_yield_pct(info, current_price)
            free_cashflow = _to_finite_float(info.get("freeCashflow"))
            fcf_status = _classify_fcf_status(free_cashflow)
            next_earnings_date = _fetch_next_earnings_date(ticker_obj, info)

            name = str(info.get("shortName") or info.get("longName") or meta.get("name", ticker)).strip()

            passed_rows.append(
                {
                    "ticker": ticker,
                    "name": name,
                    "sector": sector,
                    "current_price": round(current_price, 2),
                    "sma_200": round(sma_200, 2),
                    "disparity_pct": round(disparity_pct, 2),
                    "drawdown_52w_pct": drawdown_52w_pct,
                    "roe_pct": round(roe_raw * 100.0, 2),
                    "debt_to_equity": round(debt_to_equity, 2),
                    "forward_pe": round(forward_pe, 2) if forward_pe is not None else None,
                    "trailing_pe": round(trailing_pe, 2) if trailing_pe is not None else None,
                    "dividend_yield_pct": dividend_yield_pct,
                    "fcf_status": fcf_status,
                    "free_cashflow": free_cashflow,
                    "next_earnings_date": next_earnings_date,
                    "is_new": False,
                }
            )
        except Exception as exc:
            logger.warning("Stage 2 error for %s (skipped): %s", ticker, exc)
            skipped_count += 1
        finally:
            if idx < stage1_count:
                time.sleep(INFO_REQUEST_DELAY_SEC)

    if passed_rows:
        passed_df = pd.DataFrame(passed_rows, columns=PASSED_COLUMNS)
        # Option A: Largest downward gap from 200-week SMA first (e.g. -67.2% -> -18.0% -> -3.1%)
        passed_df = passed_df.sort_values(
            by="disparity_pct",
            ascending=True,
            na_position="last",
        ).reset_index(drop=True)
    else:
        passed_df = pd.DataFrame(columns=PASSED_COLUMNS)

    logger.info(
        "Stage 2 complete: %d stocks passed all criteria (excluded high/invalid D/E: %d, Real Estate: %d).",
        len(passed_df),
        excluded_high_de_count,
        excluded_reit_count,
    )
    return ScreeningResult(
        passed_df=passed_df,
        total_tickers=total_constituents if limit is None else len(filtered_tickers),
        excluded_reit_count=excluded_reit_count,
        stage1_count=stage1_count,
        skipped_count=skipped_count,
        weekly_snapshot=weekly_snapshot,
        roe_cache=roe_cache,
    )
