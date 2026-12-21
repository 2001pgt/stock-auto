"""S&P 500 2-stage weekly stock screener.

Stage 1: Bulk download 5y weekly OHLC data and filter stocks trading below their 200-week SMA.
Stage 2: Query yfinance `.info` only for Stage 1 candidates and filter for ROE >= 20%.
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass, field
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
    "dividend_yield_pct",
]


@dataclass
class ScreeningResult:
    """Container for full screening results and reusable market snapshots."""

    passed_df: pd.DataFrame
    total_tickers: int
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


def _fetch_ticker_info(ticker: str, max_retries: int = 2) -> Optional[dict[str, Any]]:
    """Fetch Yahoo Finance `.info` dictionary with retry and exception isolation."""
    for attempt in range(1, max_retries + 1):
        try:
            info = yf.Ticker(ticker).info
            if isinstance(info, dict) and info:
                return info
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
    """Normalize Yahoo Finance dividend yield into percentage points (e.g., 2.45 for 2.45%)."""
    div_rate = _to_finite_float(info.get("dividendRate"))
    if div_rate is not None and div_rate >= 0 and current_price > 0:
        return round((div_rate / current_price) * 100.0, 2)

    trailing_yield = _to_finite_float(info.get("trailingAnnualDividendYield"))
    if trailing_yield is not None and trailing_yield >= 0:
        pct = trailing_yield * 100.0 if trailing_yield <= 1.0 else trailing_yield
        return round(pct, 2)

    raw_yield = _to_finite_float(info.get("dividendYield"))
    if raw_yield is not None and raw_yield >= 0:
        # yfinance >= 0.2.54 frequently returns dividendYield already as a percentage (e.g. 2.45).
        pct = raw_yield if raw_yield > 0.25 else raw_yield * 100.0
        return round(pct, 2)

    return None


def run_screening(limit: Optional[int] = None) -> ScreeningResult:
    """Execute full 2-stage S&P 500 screening pipeline.

    Args:
        limit: Optional cap on number of tickers to process (useful for fast smoke tests).

    Returns:
        ScreeningResult containing final filtered DataFrame sorted by largest downward
        gap from 200-week SMA (Option A: disparity_pct ascending), plus reusable snapshots.
    """
    ticker_meta = fetch_sp500_tickers()
    tickers = list(ticker_meta.keys())
    if limit is not None and limit > 0:
        tickers = tickers[:limit]
        logger.info("Limiting screening universe to first %d tickers.", len(tickers))

    total_tickers = len(tickers)
    weekly_snapshot: dict[str, dict[str, float]] = {}
    stage1_candidates: list[dict[str, Any]] = []
    skipped_count = 0

    logger.info(
        "Stage 1: Downloading 5y weekly prices for %d tickers in chunks of %d...",
        total_tickers,
        DOWNLOAD_CHUNK_SIZE,
    )

    for start_idx in range(0, total_tickers, DOWNLOAD_CHUNK_SIZE):
        chunk = tickers[start_idx : start_idx + DOWNLOAD_CHUNK_SIZE]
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
        "Stage 1 complete: %d/%d stocks below 200-week SMA (skipped: %d).",
        stage1_count,
        total_tickers,
        skipped_count,
    )

    passed_rows: list[dict[str, Any]] = []
    roe_cache: dict[str, Optional[float]] = {}

    logger.info("Stage 2: Checking ROE >= 20%% and fundamentals for %d candidates...", stage1_count)
    for idx, candidate in enumerate(stage1_candidates, start=1):
        ticker = candidate["ticker"]
        try:
            info = _fetch_ticker_info(ticker)
            if info is None:
                logger.warning("Skipping %s in Stage 2: .info unavailable.", ticker)
                skipped_count += 1
                continue

            roe_raw = _to_finite_float(info.get("returnOnEquity"))
            roe_cache[ticker] = roe_raw

            if roe_raw is None or roe_raw < ROE_THRESHOLD:
                continue

            current_price = candidate["current_price"]
            sma_200 = candidate["sma_200"]
            disparity_pct = candidate["disparity_pct"]

            info_high_52w = _to_finite_float(info.get("fiftyTwoWeekHigh"))
            high_52w = (
                info_high_52w
                if (info_high_52w is not None and info_high_52w > 0)
                else candidate["weekly_high_52w"]
            )
            drawdown_52w_pct: Optional[float] = None
            if high_52w is not None and high_52w > 0:
                drawdown_52w_pct = round(((current_price - high_52w) / high_52w) * 100.0, 2)

            debt_to_equity = _to_finite_float(info.get("debtToEquity"))
            forward_pe = _to_finite_float(info.get("forwardPE"))
            dividend_yield_pct = _extract_dividend_yield_pct(info, current_price)

            meta = ticker_meta.get(ticker, {})
            name = info.get("shortName") or info.get("longName") or meta.get("name", ticker)
            sector = info.get("sector") or meta.get("sector", "N/A")

            passed_rows.append(
                {
                    "ticker": ticker,
                    "name": str(name).strip(),
                    "sector": str(sector).strip(),
                    "current_price": round(current_price, 2),
                    "sma_200": round(sma_200, 2),
                    "disparity_pct": round(disparity_pct, 2),
                    "drawdown_52w_pct": drawdown_52w_pct,
                    "roe_pct": round(roe_raw * 100.0, 2),
                    "debt_to_equity": round(debt_to_equity, 2) if debt_to_equity is not None else None,
                    "forward_pe": round(forward_pe, 2) if forward_pe is not None else None,
                    "dividend_yield_pct": dividend_yield_pct,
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
        # Option A: Largest downward gap from 200-week SMA first (e.g. -32.5% -> -18.0% -> -3.1%)
        passed_df = passed_df.sort_values(
            by="disparity_pct",
            ascending=True,
            na_position="last",
        ).reset_index(drop=True)
    else:
        passed_df = pd.DataFrame(columns=PASSED_COLUMNS)

    logger.info("Stage 2 complete: %d stocks passed all criteria.", len(passed_df))
    return ScreeningResult(
        passed_df=passed_df,
        total_tickers=total_tickers,
        stage1_count=stage1_count,
        skipped_count=skipped_count,
        weekly_snapshot=weekly_snapshot,
        roe_cache=roe_cache,
    )
