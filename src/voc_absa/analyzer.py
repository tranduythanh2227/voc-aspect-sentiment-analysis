"""VoC KPI aggregation (anti-double-counting), run manifest emission, and pipeline orchestrator."""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from voc_absa.base import DataValidationError, VoCAnalysisError
from voc_absa.cleaner import CleaningReport, ReviewCleaner
from voc_absa.config import PipelineConfig
from voc_absa.labeler import ABSAEvaluator, HybridABSALabeler
from voc_absa.loader import PostgresLoader
from voc_absa.scraper import RawSnapshotLoader, TikiReviewScraper
from voc_absa.visualizer import VoCVisualizer

logger = logging.getLogger(__name__)


class VoCAnalyzer:
    """Computes grain-safe VoC KPIs matching sql/analytics_views.sql exactly."""

    def __init__(self, aspects: tuple[str, ...]) -> None:
        """Initialize the analyzer with fixed aspect taxonomy.

        Args:
            aspects: Ordered tuple of canonical aspect keys.
        """
        self.aspects = aspects

    def analyze(
        self,
        fact_reviews_df: pd.DataFrame,
        fact_aspects_df: pd.DataFrame,
        catalog_df: pd.DataFrame,
        cleaning_report: CleaningReport,
        validation_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute reconciled KPIs across reviews, aspects, brands, and months.

        Input Grains:
            fact_reviews_df : 1 row / review_id
            fact_aspects_df : 1 row / (review_id, aspect_key)
            catalog_df      : 1 row / product_id

        Anti-Double-Counting:
            Rating Gap and Hidden Complaint metrics are aggregated at review_id
            grain via explicit flags before averaging ratings.

        Args:
            fact_reviews_df: Cleaned review-grain DataFrame.
            fact_aspects_df: Aspect-sentiment DataFrame at (review_id, aspect_key) grain.
            catalog_df: Product dimension DataFrame.
            cleaning_report: Audit summary from ReviewCleaner.
            validation_report: Optional ABSA 5-fold CV validation report dictionary.

        Returns:
            Reconciled summary dictionary safe for JSON serialization.

        Raises:
            DataValidationError: On empty fact tables or grain uniqueness violations.
        """
        if fact_reviews_df.empty:
            raise DataValidationError("fact_reviews_df is empty; cannot compute VoC KPIs.")
        if fact_reviews_df["review_id"].duplicated().any():
            raise DataValidationError("Grain violation: duplicate review_id in fact_reviews_df.")
        if not fact_aspects_df.empty and fact_aspects_df.duplicated(
            subset=["review_id", "aspect_key"]
        ).any():
            raise DataValidationError(
                "Grain violation: duplicate (review_id, aspect_key) in fact_aspects_df."
            )

        reviews = fact_reviews_df.copy()
        reviews["review_id"] = reviews["review_id"].astype(str)
        reviews["product_id"] = reviews["product_id"].astype(str)
        reviews["rating"] = pd.to_numeric(reviews["rating"], errors="raise").astype(int)

        aspects = fact_aspects_df.copy()
        aspects["review_id"] = aspects["review_id"].astype(str)

        cat = catalog_df.copy()
        cat["product_id"] = cat["product_id"].astype(str)
        if "brand" not in reviews.columns or "price_tier" not in reviews.columns:
            enrich_cols = [
                c for c in ["product_id", "brand", "price_tier", "product_name"] if c in cat.columns
            ]
            reviews = reviews.merge(
                cat[enrich_cols],
                on="product_id",
                how="left",
                validate="many_to_one",
            )

        total_valid_reviews = len(reviews)
        avg_rating = round(float(reviews["rating"].mean()), 2)
        min_date = str(reviews["review_date"].min())
        max_date = str(reviews["review_date"].max())

        # Determine boundary partial-month cutoff matching sql/analytics_views.sql.
        max_dt = pd.Timestamp(max_date)
        latest_month_start = max_dt.replace(day=1)
        is_max_month_end = max_dt == (max_dt + pd.offsets.MonthEnd(0))

        # Per-review sentiment rollup for Rating Distribution & Hidden Complaints.
        neg_by_review = (
            aspects.loc[aspects["sentiment_label"] == "Negative"]
            .groupby("review_id")["aspect_key"]
            .apply(lambda s: sorted(set(s)))
            .to_dict()
        )
        reviews["negative_aspect_count"] = reviews["review_id"].map(
            lambda rid: len(neg_by_review.get(rid, []))
        )
        reviews["has_negative_aspect"] = reviews["negative_aspect_count"] > 0
        reviews["is_hidden_complaint"] = (reviews["rating"] >= 4) & reviews["has_negative_aspect"]

        negative_review_count = int(reviews["has_negative_aspect"].sum())
        negative_review_rate_pct = round(
            (negative_review_count / total_valid_reviews) * 100.0, 2
        )
        high_rating_reviews = int((reviews["rating"] >= 4).sum())
        hidden_complaint_count = int(reviews["is_hidden_complaint"].sum())
        hidden_complaint_rate_of_high_pct = (
            round((hidden_complaint_count / high_rating_reviews) * 100.0, 2)
            if high_rating_reviews > 0
            else 0.0
        )

        rating_distribution = {
            str(star): int((reviews["rating"] == star).sum()) for star in range(1, 6)
        }

        # Aspect-level summary using explicit review-grain flags (zero fan-out).
        aspect_summary: list[dict[str, Any]] = []
        for aspect_key in self.aspects:
            sub = aspects.loc[aspects["aspect_key"] == aspect_key]
            mentioned_ids = set(sub["review_id"].tolist())
            pos_ids = set(sub.loc[sub["sentiment_label"] == "Positive", "review_id"].tolist())
            neu_ids = set(sub.loc[sub["sentiment_label"] == "Neutral", "review_id"].tolist())
            neg_ids = set(sub.loc[sub["sentiment_label"] == "Negative", "review_id"].tolist())

            mention_cnt = len(mentioned_ids)
            pos_cnt = len(pos_ids)
            neu_cnt = len(neu_ids)
            neg_cnt = len(neg_ids)

            mention_rate = round((mention_cnt / total_valid_reviews) * 100.0, 2)
            pos_rate = round((pos_cnt / mention_cnt) * 100.0, 2) if mention_cnt > 0 else 0.0
            neu_rate = round((neu_cnt / mention_cnt) * 100.0, 2) if mention_cnt > 0 else 0.0
            neg_rate = round((neg_cnt / mention_cnt) * 100.0, 2) if mention_cnt > 0 else 0.0
            nss = round(((pos_cnt - neg_cnt) / mention_cnt) * 100.0, 2) if mention_cnt > 0 else 0.0

            neg_mask = reviews["review_id"].isin(neg_ids)
            avg_with = float(reviews.loc[neg_mask, "rating"].mean()) if neg_mask.any() else 0.0
            avg_without = (
                float(reviews.loc[~neg_mask, "rating"].mean()) if (~neg_mask).any() else 0.0
            )
            gap = (avg_with - avg_without) if (neg_mask.any() and (~neg_mask).any()) else 0.0

            aspect_summary.append(
                {
                    "aspect_key": aspect_key,
                    "mention_count": mention_cnt,
                    "positive_count": pos_cnt,
                    "neutral_count": neu_cnt,
                    "negative_review_count": neg_cnt,
                    "mention_rate_pct": mention_rate,
                    "positive_rate_pct": pos_rate,
                    "neutral_rate_pct": neu_rate,
                    "negative_rate_pct": neg_rate,
                    "nss": nss,
                    "avg_rating_with_complaint": round(avg_with, 2),
                    "avg_rating_without_complaint": round(avg_without, 2),
                    "rating_gap": round(gap, 2),
                }
            )

        specific_aspects = [a for a in aspect_summary if a["aspect_key"] != "Other"]
        top_pain_point = max(
            specific_aspects,
            key=lambda a: (a["negative_review_count"], a["negative_rate_pct"]),
            default=aspect_summary[0],
        )
        worst_gap_aspect = min(
            specific_aspects,
            key=lambda a: a["rating_gap"],
            default=aspect_summary[0],
        )

        # Join review metadata onto aspect rows (strict many_to_one).
        aspect_enriched = aspects.merge(
            reviews[["review_id", "brand", "review_date"]],
            on="review_id",
            how="inner",
            validate="many_to_one",
        )
        aspect_enriched["year_month"] = aspect_enriched["review_date"].str.slice(0, 7)

        # Brand x Aspect NSS
        brand_aspect_nss: list[dict[str, Any]] = []
        for (brand, aspect_key), grp in aspect_enriched.groupby(["brand", "aspect_key"]):
            m_cnt = len(grp)
            p_cnt = int((grp["sentiment_label"] == "Positive").sum())
            u_cnt = int((grp["sentiment_label"] == "Neutral").sum())
            n_cnt = int((grp["sentiment_label"] == "Negative").sum())
            brand_aspect_nss.append(
                {
                    "brand": str(brand),
                    "aspect_key": str(aspect_key),
                    "mention_count": m_cnt,
                    "positive_count": p_cnt,
                    "neutral_count": u_cnt,
                    "negative_count": n_cnt,
                    "negative_rate_pct": round((n_cnt / m_cnt) * 100.0, 2) if m_cnt else 0.0,
                    "nss": round(((p_cnt - n_cnt) / m_cnt) * 100.0, 2) if m_cnt else 0.0,
                }
            )

        # Monthly Aspect Trends with partial boundary month flag
        monthly_trends: list[dict[str, Any]] = []
        for (ym, aspect_key), grp in aspect_enriched.groupby(["year_month", "aspect_key"]):
            ym_start = pd.Timestamp(f"{ym}-01")
            is_complete = bool((ym_start < latest_month_start) or is_max_month_end)
            m_cnt = len(grp)
            p_cnt = int((grp["sentiment_label"] == "Positive").sum())
            n_cnt = int((grp["sentiment_label"] == "Negative").sum())
            monthly_trends.append(
                {
                    "year_month": str(ym),
                    "is_complete_month": is_complete,
                    "aspect_key": str(aspect_key),
                    "mention_count": m_cnt,
                    "positive_count": p_cnt,
                    "negative_count": n_cnt,
                    "negative_rate_pct": round((n_cnt / m_cnt) * 100.0, 2) if m_cnt else 0.0,
                    "nss": round(((p_cnt - n_cnt) / m_cnt) * 100.0, 2) if m_cnt else 0.0,
                }
            )

        # Overall brand summary (at review grain!)
        brand_summary: list[dict[str, Any]] = []
        for brand, grp in reviews.groupby("brand"):
            cnt = len(grp)
            neg_r = int(grp["has_negative_aspect"].sum())
            hid_r = int(grp["is_hidden_complaint"].sum())
            brand_summary.append(
                {
                    "brand": str(brand),
                    "valid_reviews": cnt,
                    "avg_rating": round(float(grp["rating"].mean()), 2),
                    "negative_review_rate_pct": round((neg_r / cnt) * 100.0, 2) if cnt else 0.0,
                    "hidden_complaint_count": hid_r,
                }
            )

        # Price-tier summary (at review grain!)
        tier_summary: list[dict[str, Any]] = []
        for tier, grp in reviews.groupby("price_tier"):
            cnt = len(grp)
            neg_r = int(grp["has_negative_aspect"].sum())
            tier_summary.append(
                {
                    "price_tier": str(tier),
                    "valid_reviews": cnt,
                    "avg_rating": round(float(grp["rating"].mean()), 2),
                    "negative_review_rate_pct": round((neg_r / cnt) * 100.0, 2) if cnt else 0.0,
                }
            )

        # Low-rating (1-3 star) complaint share by aspect
        low_reviews = reviews.loc[reviews["rating"] <= 3, "review_id"]
        low_aspects = aspects.loc[
            aspects["review_id"].isin(low_reviews) & (aspects["sentiment_label"] == "Negative")
        ]
        total_low_neg_mentions = len(low_aspects)
        low_rating_complaint_share = {
            ak: round(
                (int((low_aspects["aspect_key"] == ak).sum()) / total_low_neg_mentions) * 100.0,
                2,
            )
            if total_low_neg_mentions > 0
            else 0.0
            for ak in self.aspects
        }

        summary: dict[str, Any] = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "coverage": {
                "sku_count": int(reviews["product_id"].nunique()),
                "brand_count": int(reviews["brand"].nunique()),
                "min_review_date": min_date,
                "max_review_date": max_date,
                "latest_month_complete": bool(is_max_month_end),
            },
            "cleaning_report": cleaning_report.to_dict(),
            "anchor_metrics": {
                "raw_reviews": cleaning_report.raw_rows,
                "valid_reviews": total_valid_reviews,
                "valid_review_rate_pct": cleaning_report.valid_review_rate_pct,
                "total_aspect_mentions": len(aspects),
                "avg_aspects_per_review": round(len(aspects) / total_valid_reviews, 2),
                "avg_rating": avg_rating,
                "reviews_with_negative_aspect": negative_review_count,
                "negative_review_rate_pct": negative_review_rate_pct,
                "high_rating_reviews_4_5": high_rating_reviews,
                "hidden_complaint_count": hidden_complaint_count,
                "hidden_complaint_rate_of_high_pct": hidden_complaint_rate_of_high_pct,
                "top_pain_point_aspect": top_pain_point["aspect_key"],
                "top_pain_point_negative_count": top_pain_point["negative_review_count"],
                "top_pain_point_negative_rate_pct": top_pain_point["negative_rate_pct"],
                "worst_rating_gap_aspect": worst_gap_aspect["aspect_key"],
                "worst_rating_gap": worst_gap_aspect["rating_gap"],
            },
            "rating_distribution": rating_distribution,
            "low_rating_complaint_share_pct": low_rating_complaint_share,
            "aspect_summary": aspect_summary,
            "brand_summary": sorted(brand_summary, key=lambda x: x["valid_reviews"], reverse=True),
            "price_tier_summary": tier_summary,
            "brand_aspect_nss": brand_aspect_nss,
            "monthly_trends": monthly_trends,
        }
        if validation_report is not None:
            summary["model_validation"] = {
                "selected_model": validation_report.get("selected_model"),
                "macro_f1_gate": validation_report.get("macro_f1_gate"),
                "gate_passed": validation_report.get("gate_passed"),
                "sentiment_macro_f1": validation_report.get("selected_metrics", {}).get(
                    "sentiment_macro_f1"
                ),
                "sentiment_accuracy": validation_report.get("selected_metrics", {}).get(
                    "sentiment_accuracy"
                ),
                "aspect_macro_f1": validation_report.get("selected_metrics", {}).get(
                    "aspect_macro_f1"
                ),
            }
        return summary

    @staticmethod
    def build_run_summary(
        summary: dict[str, Any],
        cleaning_report: CleaningReport,
        config: PipelineConfig,
        chart_paths: list[Path],
        runtime_sec: float,
    ) -> dict[str, Any]:
        """Build a manifest strictly matching run_summary.schema.json."""
        anchors = summary["anchor_metrics"]
        key_metrics: dict[str, float | int | str | bool] = {
            "sku_count": int(summary["coverage"]["sku_count"]),
            "brand_count": int(summary["coverage"]["brand_count"]),
            "valid_review_rate_pct": float(anchors["valid_review_rate_pct"]),
            "total_aspect_mentions": int(anchors["total_aspect_mentions"]),
            "avg_rating": float(anchors["avg_rating"]),
            "negative_review_rate_pct": float(anchors["negative_review_rate_pct"]),
            "hidden_complaint_count": int(anchors["hidden_complaint_count"]),
            "top_pain_point_aspect": str(anchors["top_pain_point_aspect"]),
            "worst_rating_gap_aspect": str(anchors["worst_rating_gap_aspect"]),
            "worst_rating_gap": float(anchors["worst_rating_gap"]),
        }
        mv = summary.get("model_validation")
        if isinstance(mv, dict):
            if mv.get("sentiment_macro_f1") is not None:
                key_metrics["sentiment_macro_f1"] = float(mv["sentiment_macro_f1"])
            if mv.get("aspect_macro_f1") is not None:
                key_metrics["aspect_macro_f1"] = float(mv["aspect_macro_f1"])
            if mv.get("gate_passed") is not None:
                key_metrics["macro_f1_gate_passed"] = bool(mv["gate_passed"])

        rel_figures = [f"images/{p.name}" for p in chart_paths]
        return {
            "project": "voc-aspect-sentiment-analysis",
            "run_timestamp": datetime.now(UTC).isoformat(),
            "objective": (
                "Identify aspect-level pain points, star rating impact, and hidden complaints "
                "across Vietnamese e-commerce electronics accessory reviews on Tiki."
            ),
            "data_sources": [
                {
                    "name": "Tiki Public Reviews API v2 (immutable JSON snapshots)",
                    "format": "json",
                    "path": "data/raw",
                },
                {
                    "name": "Curated 20-SKU Product Catalog",
                    "format": "csv",
                    "path": "data/external/product_catalog.csv",
                },
                {
                    "name": "Hand-Annotated Ground Truth Sample (180 reviews)",
                    "format": "csv",
                    "path": "data/external/ground_truth_sample.csv",
                },
            ],
            "row_counts": {
                "raw": int(cleaning_report.raw_rows),
                "clean": int(cleaning_report.valid_rows),
                "dropped": int(cleaning_report.total_dropped),
            },
            "cleaning_audit": {
                "missing_handled": int(cleaning_report.empty_or_short_removed),
                "duplicates_removed": int(cleaning_report.duplicates_removed),
                "invalid_types_fixed": int(cleaning_report.invalid_meta_removed),
                "categories_normalized": int(cleaning_report.categories_normalized),
            },
            "key_metrics": key_metrics,
            "artifacts": {
                "figures": rel_figures,
                "tables": [
                    "data/processed/fact_reviews.csv",
                    "data/processed/fact_review_aspects.csv",
                    "outputs/summary.json",
                    "outputs/validation_report.json",
                ],
            },
            "reproducibility": {
                "seed": int(config.random_seed),
                "python_version": platform.python_version(),
                "runtime_sec": round(float(runtime_sec), 3),
            },
        }


class VoCPipeline:
    """Dependency-injected orchestrator for all VoC & ABSA CLI stages."""

    def __init__(
        self,
        config: PipelineConfig,
        scraper: TikiReviewScraper,
        snapshot_loader: RawSnapshotLoader,
        cleaner: ReviewCleaner,
        labeler: HybridABSALabeler,
        evaluator: ABSAEvaluator,
        analyzer: VoCAnalyzer,
        visualizer: VoCVisualizer,
        db_loader: PostgresLoader | None = None,
    ) -> None:
        """Initialize the pipeline orchestrator with injected collaborators."""
        self.config = config
        self.scraper = scraper
        self.snapshot_loader = snapshot_loader
        self.cleaner = cleaner
        self.labeler = labeler
        self.evaluator = evaluator
        self.analyzer = analyzer
        self.visualizer = visualizer
        self.db_loader = db_loader

    def _load_catalog(self) -> pd.DataFrame:
        """Read the external curated product catalog CSV."""
        if not self.config.catalog_file.exists():
            raise VoCAnalysisError(f"Product catalog not found: {self.config.catalog_file}")
        df = pd.read_csv(self.config.catalog_file, dtype={"product_id": str})
        df["product_id"] = df["product_id"].str.strip()
        return df

    def run(
        self,
        stage: str = "all",
        from_raw: str | None = None,
        skip_db: bool = False,
    ) -> dict[str, Any]:
        """Execute one or all pipeline stages and return run metadata.

        Args:
            stage: One of extract, clean, validate, label, load, analyze, visualize, all.
            from_raw: Optional snapshot date ('YYYY-MM-DD' or 'all') for offline replay.
            skip_db: If True, skips PostgreSQL UPSERT and run logging.

        Returns:
            Dictionary listing completed stages and headline output paths.
        """
        started = time.perf_counter()
        completed: list[str] = []
        catalog_df = self._load_catalog()
        snapshot_selector = from_raw or "all"

        self.config.processed_dir.mkdir(parents=True, exist_ok=True)
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Extract live raw snapshots
        if stage == "extract" or (stage == "all" and from_raw is None):
            self.scraper.extract_catalog(catalog_df=catalog_df)
            completed.append("extract")
            if stage == "extract":
                return {"stages": completed}

        # Stage 2: Clean raw snapshots & emit spam waterfall
        clean_df: pd.DataFrame | None = None
        cleaning_report: CleaningReport | None = None
        clean_path = self.config.processed_dir / "reviews_clean.csv"
        report_path = self.config.processed_dir / "cleaning_report.json"

        if stage in ("clean", "all", "label", "analyze", "visualize", "load"):
            if stage in ("clean", "all") or not clean_path.exists() or not report_path.exists():
                raw_df = self.snapshot_loader.load_reviews(snapshot_date=snapshot_selector)
                clean_df, cleaning_report = self.cleaner.clean(raw_df, catalog_df=catalog_df)
                clean_df.to_csv(clean_path, index=False, encoding="utf-8")
                report_path.write_text(
                    json.dumps(cleaning_report.to_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                completed.append("clean")
                if stage == "clean":
                    return {"stages": completed, "cleaning_report": cleaning_report.to_dict()}
            else:
                clean_df = pd.read_csv(clean_path, dtype={"review_id": str, "product_id": str})
                raw_rep = json.loads(report_path.read_text(encoding="utf-8"))
                cleaning_report = CleaningReport(
                    raw_rows=int(raw_rep["raw_rows"]),
                    duplicates_removed=int(raw_rep["duplicates_removed"]),
                    invalid_meta_removed=int(raw_rep["invalid_meta_removed"]),
                    empty_or_short_removed=int(raw_rep["empty_or_short_removed"]),
                    spam_coin_removed=int(raw_rep["spam_coin_removed"]),
                    valid_rows=int(raw_rep["valid_rows"]),
                    categories_normalized=int(raw_rep["categories_normalized"]),
                    orphan_product_keys=int(raw_rep["orphan_product_keys"]),
                )

        # Stage 3: Validate ABSA models via 5-fold StratifiedGroupKFold(groups=review_id)
        validation_report: dict[str, Any] | None = None
        if stage in ("validate", "all"):
            if not self.config.ground_truth_file.exists():
                raise VoCAnalysisError(
                    f"Ground truth sample not found: {self.config.ground_truth_file}"
                )
            gt_df = pd.read_csv(
                self.config.ground_truth_file,
                dtype={"review_id": str, "product_id": str},
            )
            validation_report = self.evaluator.evaluate_all(
                gt_df=gt_df,
                validation_report_path=self.config.validation_report_json,
                runs_csv_path=self.config.runs_csv,
            )
            completed.append("validate")
            if stage == "validate":
                return {"stages": completed, "validation_report": validation_report}
        elif self.config.validation_report_json.exists():
            validation_report = json.loads(
                self.config.validation_report_json.read_text(encoding="utf-8")
            )

        # Stage 4: Fit final ABSA model on ground truth & label all valid reviews
        fact_reviews_path = self.config.processed_dir / "fact_reviews.csv"
        fact_aspects_path = self.config.processed_dir / "fact_review_aspects.csv"
        fact_reviews_df: pd.DataFrame | None = None
        fact_aspects_df: pd.DataFrame | None = None

        if stage in ("label", "all"):
            assert clean_df is not None
            gt_df = pd.read_csv(
                self.config.ground_truth_file,
                dtype={"review_id": str, "product_id": str},
            )
            self.labeler.fit(gt_df)
            fact_aspects_df = self.labeler.predict(clean_df)
            fact_reviews_df = clean_df[
                [
                    "review_id",
                    "product_id",
                    "rating",
                    "title",
                    "content",
                    "content_clean",
                    "char_len",
                    "review_date",
                    "created_at",
                    "thank_count",
                    "is_purchased",
                ]
            ].copy()
            fact_reviews_df.to_csv(fact_reviews_path, index=False, encoding="utf-8")
            fact_aspects_df.to_csv(fact_aspects_path, index=False, encoding="utf-8")
            completed.append("label")
            if stage == "label":
                return {"stages": completed, "aspect_rows": len(fact_aspects_df)}
        elif fact_reviews_path.exists() and fact_aspects_path.exists():
            fact_reviews_df = pd.read_csv(
                fact_reviews_path, dtype={"review_id": str, "product_id": str}
            )
            fact_aspects_df = pd.read_csv(fact_aspects_path, dtype={"review_id": str})

        # Stage 5: PostgreSQL idempotent load
        if stage in ("load", "all") and not skip_db and self.db_loader is not None:
            assert fact_reviews_df is not None and fact_aspects_df is not None
            assert cleaning_report is not None
            t0 = time.perf_counter()
            self.db_loader.execute_sql_file(self.config.schema_sql)
            self.db_loader.execute_sql_file(self.config.analytics_views_sql)
            self.db_loader.upsert_products(catalog_df)
            self.db_loader.upsert_reviews(fact_reviews_df)
            self.db_loader.upsert_review_aspects(fact_aspects_df)
            self.db_loader.log_etl_run(
                snapshot_date=TikiReviewScraper.utc_today_str(),
                raw_rows=cleaning_report.raw_rows,
                valid_rows=cleaning_report.valid_rows,
                dropped_rows=cleaning_report.total_dropped,
                aspect_rows=len(fact_aspects_df),
                duration_sec=time.perf_counter() - t0,
                status="SUCCESS",
            )
            self.db_loader.dispose()
            completed.append("load")
            if stage == "load":
                return {"stages": completed}

        # Stage 6 & 7: Analyze & Visualize
        summary: dict[str, Any] | None = None
        chart_paths: list[Path] = []
        if stage in ("analyze", "visualize", "all"):
            assert fact_reviews_df is not None and fact_aspects_df is not None
            assert cleaning_report is not None
            summary = self.analyzer.analyze(
                fact_reviews_df=fact_reviews_df,
                fact_aspects_df=fact_aspects_df,
                catalog_df=catalog_df,
                cleaning_report=cleaning_report,
                validation_report=validation_report,
            )
            self.config.summary_json.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if stage in ("analyze", "all"):
                completed.append("analyze")

            if stage in ("visualize", "all"):
                chart_paths = self.visualizer.render_all(summary)
                completed.append("visualize")

            runtime_sec = time.perf_counter() - started
            run_summary = self.analyzer.build_run_summary(
                summary=summary,
                cleaning_report=cleaning_report,
                config=self.config,
                chart_paths=chart_paths,
                runtime_sec=runtime_sec,
            )
            self.config.run_summary_json.write_text(
                json.dumps(run_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return {"stages": completed, "summary_path": str(self.config.summary_json)}
