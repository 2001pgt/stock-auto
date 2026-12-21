"""Historical detection logger and monthly performance tracker.

Manages `data/history.csv`, prevents duplicate active ('유지') entries,
calculates cumulative return and SPY-relative Alpha during the first week
of each month (1st-7th KST), and automatically updates stock statuses.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

HISTORY_COLUMNS = [
    "ticker",
    "first_detected_date",
    "initial_price",
    "initial_diagnosis",
    "status",
]

TRACKING_REPORT_COLUMNS = [
    "ticker",
    "first_detected_date",
    "initial_price",
    "current_price",
    "cum_return_pct",
    "spy_return_pct",
    "alpha_pct",
    "sma_200_pos_pct",
    "latest_roe_pct",
    "prev_status",
    "new_status",
    "status_reason",
    "initial_diagnosis",
]

STATUS_HOLD = "유지"
STATUS_GRADUATED = "졸업"
STATUS_EXITED = "퇴출"

GRADUATION_SMA_MULTIPLIER = 1.05  # +5% above 200-week SMA
EXIT_ROE_THRESHOLD = 0.15  # ROE below 15%
SMA_WINDOW = 200


def _to_finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def is_monthly_tracking_day(run_date: date, force: bool = False) -> bool:
    """Return True if run_date falls within the 1st-7th of the month (or forced)."""
    return force or (1 <= run_date.day <= 7)


def load_history(csv_path: Path) -> pd.DataFrame:
    """Load `data/history.csv`, creating an empty DataFrame if missing or empty."""
    if not csv_path.exists():
        logger.info("History file not found at %s; initializing empty history.", csv_path)
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    try:
        df = pd.read_csv(csv_path, dtype={"ticker": str, "first_detected_date": str, "initial_diagnosis": str, "status": str})
    except pd.errors.EmptyDataError:
        logger.warning("History file %s is empty; initializing empty history.", csv_path)
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    for col in HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col != "initial_price" else float("nan")

    df = df[HISTORY_COLUMNS].copy()
    if not df.empty:
        df["ticker"] = df["ticker"].astype(str).str.strip()
        df["first_detected_date"] = df["first_detected_date"].astype(str).str.strip()
        df["initial_price"] = pd.to_numeric(df["initial_price"], errors="coerce")
        df["initial_diagnosis"] = df["initial_diagnosis"].fillna("").astype(str).str.strip()
        df["status"] = df["status"].fillna(STATUS_HOLD).astype(str).str.strip()

    return df


def save_history(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist history DataFrame to CSV cleanly in UTF-8."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df[HISTORY_COLUMNS].copy()
    ordered.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("Saved %d records to %s.", len(ordered), csv_path)


def _extract_close_series(df: pd.DataFrame, symbol: str) -> Optional[pd.Series]:
    """Extract a 1-D Close price series from yf.download output."""
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close_part = df["Close"]
            if isinstance(close_part, pd.DataFrame):
                if symbol in close_part.columns:
                    return close_part[symbol].dropna()
                return close_part.iloc[:, 0].dropna()
            return close_part.dropna()
        if symbol in df.columns.get_level_values(0):
            sub = df[symbol]
            if isinstance(sub, pd.DataFrame) and "Close" in sub.columns:
                return sub["Close"].dropna()
        return None
    if "Close" in df.columns:
        series = df["Close"]
        if isinstance(series, pd.DataFrame):
            return series.iloc[:, 0].dropna()
        return series.dropna()
    return None


def _fetch_spy_close_history(earliest_date: date) -> Optional[pd.Series]:
    """Download SPY daily adjusted closes starting slightly before earliest_date."""
    start_str = (earliest_date - timedelta(days=7)).isoformat()
    for attempt in range(1, 4):
        try:
            spy_df = yf.download(
                tickers="SPY",
                start=start_str,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            closes = _extract_close_series(spy_df, "SPY")
            if closes is not None and not closes.empty:
                # Strip timezone info for safe date comparison
                if getattr(closes.index, "tz", None) is not None:
                    closes.index = closes.index.tz_localize(None)
                return closes.sort_index()
        except Exception as exc:
            logger.warning("SPY download attempt %d/3 failed: %s", attempt, exc)
        if attempt < 3:
            time.sleep(2 * attempt)
    return None


def _compute_spy_return(
    spy_closes: Optional[pd.Series],
    start_date_str: str,
) -> Optional[float]:
    """Compute SPY cumulative return (%) from start_date_str to latest trading day."""
    if spy_closes is None or spy_closes.empty:
        return None
    try:
        target_ts = pd.Timestamp(start_date_str)
    except Exception:
        return None

    on_or_after = spy_closes[spy_closes.index >= target_ts]
    if not on_or_after.empty:
        start_price = _to_finite_float(on_or_after.iloc[0])
    else:
        before = spy_closes[spy_closes.index < target_ts]
        if before.empty:
            return None
        start_price = _to_finite_float(before.iloc[-1])

    end_price = _to_finite_float(spy_closes.iloc[-1])
    if start_price is None or end_price is None or start_price <= 0:
        return None

    return round(((end_price - start_price) / start_price) * 100.0, 2)


def _fetch_single_weekly_snapshot(ticker: str) -> Optional[dict[str, float]]:
    """Fallback weekly price + 200W SMA lookup for tickers outside current S&P 500 snapshot."""
    try:
        df = yf.download(
            tickers=ticker,
            period="5y",
            interval="1wk",
            auto_adjust=True,
            progress=False,
        )
        closes = _extract_close_series(df, ticker)
        if closes is None or closes.empty:
            return None
        current_price = _to_finite_float(closes.iloc[-1])
        if current_price is None:
            return None

        result: dict[str, float] = {"current_price": current_price}
        if len(closes) >= SMA_WINDOW:
            sma_200 = _to_finite_float(closes.rolling(window=SMA_WINDOW).mean().iloc[-1])
            if sma_200 is not None and sma_200 > 0:
                result["sma_200"] = sma_200
                result["disparity_pct"] = ((current_price - sma_200) / sma_200) * 100.0
        return result
    except Exception as exc:
        logger.warning("Fallback weekly fetch failed for tracked ticker %s: %s", ticker, exc)
        return None


def _fetch_latest_roe(ticker: str, roe_cache: dict[str, Optional[float]]) -> Optional[float]:
    """Fetch latest ROE from cache or Yahoo Finance `.info`."""
    if ticker in roe_cache:
        return roe_cache[ticker]

    for attempt in range(1, 3):
        try:
            info = yf.Ticker(ticker).info
            if isinstance(info, dict):
                roe = _to_finite_float(info.get("returnOnEquity"))
                roe_cache[ticker] = roe
                return roe
        except Exception as exc:
            logger.warning("ROE lookup failed for %s (attempt %d/2): %s", ticker, attempt, exc)
        if attempt < 2:
            time.sleep(1.5)

    roe_cache[ticker] = None
    return None


def determine_next_status(
    current_price: Optional[float],
    sma_200: Optional[float],
    latest_roe: Optional[float],
) -> tuple[str, str]:
    """Evaluate monthly status transition rule.

    Rules:
        - 퇴출: latest ROE < 15% (fundamental breakdown checked first)
        - 졸업: current_price >= 200W SMA * 1.05 (+5% above 200-week SMA)
        - 유지: otherwise (also preserves '유지' if data lookup temporarily failed)
    """
    if latest_roe is not None and latest_roe < EXIT_ROE_THRESHOLD:
        return STATUS_EXITED, f"ROE 15% 미만 하락 ({latest_roe * 100:.1f}%)"

    if (
        current_price is not None
        and sma_200 is not None
        and sma_200 > 0
        and current_price >= sma_200 * GRADUATION_SMA_MULTIPLIER
    ):
        pos_pct = ((current_price - sma_200) / sma_200) * 100.0
        return STATUS_GRADUATED, f"200주선 대비 +{pos_pct:.1f}% 돌파 안착"

    return STATUS_HOLD, "추적 유지"


def evaluate_monthly_tracking(
    history_df: pd.DataFrame,
    weekly_snapshot: dict[str, dict[str, float]],
    roe_cache: Optional[dict[str, Optional[float]]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all active ('유지') stocks in history.csv for the monthly report.

    Returns:
        (updated_history_df, tracking_report_df)
    """
    updated_history = history_df.copy()
    if updated_history.empty:
        return updated_history, pd.DataFrame(columns=TRACKING_REPORT_COLUMNS)

    active_mask = updated_history["status"] == STATUS_HOLD
    active_indices = updated_history.index[active_mask].tolist()
    if not active_indices:
        logger.info("No active ('유지') stocks in history.csv for monthly tracking.")
        return updated_history, pd.DataFrame(columns=TRACKING_REPORT_COLUMNS)

    logger.info("Running monthly tracking for %d active ('유지') stocks...", len(active_indices))

    parsed_dates: list[date] = []
    for idx in active_indices:
        raw_date = str(updated_history.at[idx, "first_detected_date"]).strip()
        try:
            parsed_dates.append(date.fromisoformat(raw_date))
        except ValueError:
            logger.warning("Invalid first_detected_date '%s' at row %s.", raw_date, idx)

    spy_closes = _fetch_spy_close_history(min(parsed_dates)) if parsed_dates else None
    local_roe_cache = dict(roe_cache) if roe_cache is not None else {}

    report_rows: list[dict[str, Any]] = []
    for pos, idx in enumerate(active_indices, start=1):
        ticker = str(updated_history.at[idx, "ticker"]).strip()
        detected_date_str = str(updated_history.at[idx, "first_detected_date"]).strip()
        initial_price = _to_finite_float(updated_history.at[idx, "initial_price"])
        initial_diagnosis = str(updated_history.at[idx, "initial_diagnosis"]).strip()

        snap = weekly_snapshot.get(ticker)
        if snap is None:
            snap = _fetch_single_weekly_snapshot(ticker)

        current_price = snap.get("current_price") if snap else None
        sma_200 = snap.get("sma_200") if snap else None
        latest_roe = _fetch_latest_roe(ticker, local_roe_cache)

        cum_return_pct: Optional[float] = None
        if current_price is not None and initial_price is not None and initial_price > 0:
            cum_return_pct = round(((current_price - initial_price) / initial_price) * 100.0, 2)

        spy_return_pct = _compute_spy_return(spy_closes, detected_date_str)
        alpha_pct: Optional[float] = None
        if cum_return_pct is not None and spy_return_pct is not None:
            alpha_pct = round(cum_return_pct - spy_return_pct, 2)

        sma_200_pos_pct: Optional[float] = None
        if current_price is not None and sma_200 is not None and sma_200 > 0:
            sma_200_pos_pct = round(((current_price - sma_200) / sma_200) * 100.0, 2)

        new_status, status_reason = determine_next_status(
            current_price=current_price,
            sma_200=sma_200,
            latest_roe=latest_roe,
        )
        updated_history.at[idx, "status"] = new_status

        report_rows.append(
            {
                "ticker": ticker,
                "first_detected_date": detected_date_str,
                "initial_price": round(initial_price, 2) if initial_price is not None else None,
                "current_price": round(current_price, 2) if current_price is not None else None,
                "cum_return_pct": cum_return_pct,
                "spy_return_pct": spy_return_pct,
                "alpha_pct": alpha_pct,
                "sma_200_pos_pct": sma_200_pos_pct,
                "latest_roe_pct": round(latest_roe * 100.0, 2) if latest_roe is not None else None,
                "prev_status": STATUS_HOLD,
                "new_status": new_status,
                "status_reason": status_reason,
                "initial_diagnosis": initial_diagnosis,
            }
        )

        if pos < len(active_indices):
            time.sleep(0.25)

    tracking_df = pd.DataFrame(report_rows, columns=TRACKING_REPORT_COLUMNS)
    logger.info(
        "Monthly tracking complete: %d evaluated (졸업: %d, 퇴출: %d, 유지: %d).",
        len(tracking_df),
        int((tracking_df["new_status"] == STATUS_GRADUATED).sum()),
        int((tracking_df["new_status"] == STATUS_EXITED).sum()),
        int((tracking_df["new_status"] == STATUS_HOLD).sum()),
    )
    return updated_history, tracking_df


def tag_new_detections(
    passed_df: pd.DataFrame,
    history_df: pd.DataFrame,
) -> pd.DataFrame:
    """Flag stocks in `passed_df` that are not currently active ('유지') in `history_df`."""
    tagged = passed_df.copy()
    if tagged.empty:
        tagged["is_new"] = pd.Series(dtype=bool)
        return tagged

    active_tickers = set(
        history_df.loc[history_df["status"] == STATUS_HOLD, "ticker"]
        .astype(str)
        .str.strip()
        .tolist()
    )
    tagged["is_new"] = ~tagged["ticker"].astype(str).str.strip().isin(active_tickers)
    new_count = int(tagged["is_new"].sum())
    logger.info("Tagged %d/%d passed stocks as NEW entries this week.", new_count, len(tagged))
    return tagged


def append_new_detections(
    history_df: pd.DataFrame,
    passed_df: pd.DataFrame,
    detected_date: date,
    diagnoses: Optional[dict[str, str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Append newly detected stocks that are not already actively tracked ('유지')."""
    updated = history_df.copy()
    if passed_df.empty:
        return updated, []

    active_tickers = set(
        updated.loc[updated["status"] == STATUS_HOLD, "ticker"].astype(str).str.strip().tolist()
    )
    diagnosis_map = diagnoses or {}
    new_rows: list[dict[str, Any]] = []
    added_tickers: list[str] = []

    for _, row in passed_df.iterrows():
        ticker = str(row["ticker"]).strip()
        if ticker in active_tickers:
            logger.debug("Skipping %s: already actively tracked ('유지').", ticker)
            continue

        initial_price = _to_finite_float(row.get("current_price"))
        diagnosis = diagnosis_map.get(ticker, "관망 필요 (상세 브리핑 외)")
        new_rows.append(
            {
                "ticker": ticker,
                "first_detected_date": detected_date.isoformat(),
                "initial_price": round(initial_price, 2) if initial_price is not None else None,
                "initial_diagnosis": diagnosis,
                "status": STATUS_HOLD,
            }
        )
        active_tickers.add(ticker)
        added_tickers.append(ticker)

    if new_rows:
        new_df = pd.DataFrame(new_rows, columns=HISTORY_COLUMNS)
        updated = new_df if updated.empty else pd.concat([updated, new_df], ignore_index=True)
        logger.info("Added %d new stocks to history: %s", len(added_tickers), ", ".join(added_tickers))
    else:
        logger.info("No new stocks to append (all passed tickers already active).")

    return updated, added_tickers
