"""Main pipeline orchestrator for the S&P 500 Weekly Screener & Report system."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import mailer
import reporter
import screener
import tracker

KST = ZoneInfo("Asia/Seoul")
DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent / "data" / "history.csv"


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reduce noisy third-party HTTP/yfinance debug logs
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S&P 500 주봉 200이동평균선 하회 + ROE 20% 이상 주간 스크리너 & 리포트 발송기",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="이메일 발송 및 data/history.csv 저장 없이 스크리닝과 리포트 생성만 검증합니다.",
    )
    parser.add_argument(
        "--skip-email",
        action="store_true",
        help="data/history.csv는 갱신하되 이메일 발송은 생략합니다.",
    )
    parser.add_argument(
        "--force-monthly",
        action="store_true",
        help="실행 날짜와 관계없이 매월 첫째 주 월간 추적 리포트를 강제 실행합니다.",
    )
    parser.add_argument(
        "--history-path",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help=f"과거 포착 기록 CSV 경로 (기본값: {DEFAULT_HISTORY_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="생성된 Markdown 리포트를 로컬 파일로 저장할 경로 (선택사항).",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="변환된 HTML 이메일 본문을 로컬 파일로 저장할 경로 (선택사항).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="로컬 빠른 테스트용으로 조사할 S&P 500 티커 수 상한을 지정합니다.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="상세 DEBUG 로그를 출력합니다.",
    )
    return parser.parse_args()


def validate_email_env() -> None:
    required = ["GMAIL_USER", "GMAIL_APP_PASSWORD", "RECEIVER_EMAIL"]
    missing = [key for key in required if not os.getenv(key, "").strip()]
    if missing:
        raise EnvironmentError(
            f"이메일 발송에 필요한 환경변수가 누락되었습니다: {', '.join(missing)}. "
            ".env 파일 또는 GitHub Secrets를 확인하세요."
        )


def main() -> int:
    load_dotenv()
    args = parse_args()
    configure_logging(verbose=args.verbose)
    logger = logging.getLogger("main")

    run_date: date = datetime.now(KST).date()
    is_monthly = tracker.is_monthly_tracking_day(run_date, force=args.force_monthly)
    should_send_email = not args.dry_run and not args.skip_email

    logger.info(
        "=== S&P 500 Weekly Screener started | Date(KST): %s | Monthly: %s | Dry-run: %s ===",
        run_date.isoformat(),
        is_monthly,
        args.dry_run,
    )

    if should_send_email:
        validate_email_env()

    # 1. Screen S&P 500 (2-stage filter: non-REIT, 200W SMA -> ROE >= 20% & 0 <= D/E <= 150%)
    screening = screener.run_screening(limit=args.limit)

    # 2. Load history & evaluate monthly tracking BEFORE adding today's brand-new stocks
    history_df = tracker.load_history(args.history_path)
    monthly_df = None
    if is_monthly:
        history_df, monthly_df = tracker.evaluate_monthly_tracking(
            history_df=history_df,
            weekly_snapshot=screening.weekly_snapshot,
            roe_cache=screening.roe_cache,
        )

    # 3. Tag newly detected (NEW) stocks against existing active ('유지') history
    tagged_passed_df = tracker.tag_new_detections(
        passed_df=screening.passed_df,
        history_df=history_df,
    )

    # 4. Generate Gemini Korean Markdown report (with Google Search grounding) & parse diagnoses
    report_md, diagnoses = reporter.generate_report(
        run_date=run_date,
        total_tickers=screening.total_tickers,
        stage1_count=screening.stage1_count,
        passed_df=tagged_passed_df,
        is_monthly=is_monthly,
        monthly_df=monthly_df,
    )

    # 5. Append newly detected stocks to history (deduplicating active '유지' stocks)
    history_df, added_tickers = tracker.append_new_detections(
        history_df=history_df,
        passed_df=tagged_passed_df,
        detected_date=run_date,
        diagnoses=diagnoses,
    )

    # Optional local preview outputs
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        logger.info("Saved Markdown report preview to %s", args.output)

    if args.output_html is not None:
        args.output_html.parent.mkdir(parents=True, exist_ok=True)
        html_preview = mailer.markdown_to_html_email(report_md, run_date)
        args.output_html.write_text(html_preview, encoding="utf-8")
        logger.info("Saved HTML email preview to %s", args.output_html)

    # 5. Persist updated history.csv & send Gmail report
    if args.dry_run:
        logger.info(
            "Dry-run mode active: skipped saving %s (%d newly detected: %s) and skipped email.",
            args.history_path,
            len(added_tickers),
            ", ".join(added_tickers) if added_tickers else "none",
        )
    else:
        tracker.save_history(history_df, args.history_path)
        if should_send_email:
            mailer.send_report_email(
                report_markdown=report_md,
                run_date=run_date,
                passed_count=len(screening.passed_df),
                is_monthly=is_monthly,
            )
        else:
            logger.info("--skip-email specified: skipped sending Gmail.")

    logger.info(
        "=== Pipeline finished | Screened: %d | Stage1: %d | Passed: %d | New history: %d ===",
        screening.total_tickers,
        screening.stage1_count,
        len(screening.passed_df),
        len(added_tickers),
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.getLogger("main").exception("Fatal error in pipeline: %s", exc)
        sys.exit(1)
