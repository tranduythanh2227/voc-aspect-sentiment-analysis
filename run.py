"""Single root CLI entrypoint for the VoC & ABSA analytics pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from voc_absa.analyzer import VoCAnalyzer, VoCPipeline
from voc_absa.base import VoCAnalysisError
from voc_absa.cleaner import ReviewCleaner
from voc_absa.config import PipelineConfig
from voc_absa.labeler import ABSAEvaluator, HybridABSALabeler
from voc_absa.loader import PostgresLoader
from voc_absa.scraper import RawSnapshotLoader, TikiReviewScraper
from voc_absa.visualizer import VoCVisualizer

_STAGE_CHOICES: tuple[str, ...] = (
    "extract",
    "clean",
    "validate",
    "label",
    "load",
    "analyze",
    "visualize",
    "all",
)


def _configure_logging(log_path: Path, level_name: str) -> None:
    """Configure UTF-8 file logging without noisy stdout dumps."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for pipeline execution.

    Args:
        argv: Optional list of command-line tokens.

    Returns:
        Parsed argparse.Namespace.
    """
    parser = argparse.ArgumentParser(description="VoC & ABSA Vietnamese E-commerce Pipeline CLI")
    parser.add_argument(
        "--stage",
        choices=_STAGE_CHOICES,
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--from-raw",
        dest="from_raw",
        type=str,
        default=None,
        metavar="YYYY-MM-DD|all",
        help="Replay offline from data/raw/YYYY-MM-DD or all snapshots without API calls.",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip PostgreSQL DDL/UPSERT and etl_run_logs insertion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the requested pipeline stage and return process exit code.

    Args:
        argv: Optional list of command-line tokens.

    Returns:
        0 on success, 1 on any handled VoCAnalysisError.
    """
    args = parse_args(argv)
    logger = logging.getLogger("run")
    try:
        config = PipelineConfig.from_yaml(args.config, root_dir=PROJECT_ROOT)
        _configure_logging(config.pipeline_log, config.log_level)
        logger.info(
            "Starting stage=%s | from_raw=%s | skip_db=%s",
            args.stage,
            args.from_raw,
            args.skip_db,
        )

        scraper = TikiReviewScraper(
            base_url=config.base_url,
            raw_dir=config.raw_dir,
            page_size=config.page_size,
            max_reviews_per_sku=config.max_reviews_per_sku,
            timeout_sec=config.timeout_sec,
            max_retries=config.max_retries,
            backoff_factor=config.backoff_factor,
            rate_limit_sec=config.rate_limit_sec,
            user_agent=config.user_agent,
        )
        snapshot_loader = RawSnapshotLoader(raw_dir=config.raw_dir, parser=scraper)
        cleaner = ReviewCleaner.from_teencode_file(
            teencode_path=config.teencode_file,
            required_columns=config.required_columns,
            core_non_null_columns=config.core_non_null_columns,
            min_char_len=config.min_char_len,
        )
        labeler = HybridABSALabeler(
            aspects=config.aspects,
            sentiments=config.sentiments,
            random_seed=config.random_seed,
            max_features=config.tfidf_max_features,
        )
        evaluator = ABSAEvaluator(
            aspects=config.aspects,
            sentiments=config.sentiments,
            n_splits=config.n_splits,
            macro_f1_gate=config.macro_f1_gate,
            random_seed=config.random_seed,
            max_features=config.tfidf_max_features,
        )
        need_db = (not args.skip_db) and args.stage in ("load", "all")
        db_loader = PostgresLoader() if need_db else None
        analyzer = VoCAnalyzer(aspects=config.aspects)
        visualizer = VoCVisualizer(
            charts_dir=config.charts_dir,
            images_dir=config.images_dir,
            dpi=300,
        )

        pipeline = VoCPipeline(
            config=config,
            scraper=scraper,
            snapshot_loader=snapshot_loader,
            cleaner=cleaner,
            labeler=labeler,
            evaluator=evaluator,
            analyzer=analyzer,
            visualizer=visualizer,
            db_loader=db_loader,
        )
        result = pipeline.run(
            stage=args.stage,
            from_raw=args.from_raw,
            skip_db=args.skip_db,
        )
        for completed_stage in result.get("stages", []):
            sys.stdout.write(f"[done] {completed_stage}\n")
        logger.info("Completed stage=%s successfully.", args.stage)
        return 0
    except VoCAnalysisError as exc:
        logger.error("Pipeline error: %s", exc)
        sys.stderr.write(f"[error] {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
