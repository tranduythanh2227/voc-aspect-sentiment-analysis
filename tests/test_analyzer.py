"""Offline hand-calculated KPI and SQLite CTE 0.00 reconciliation tests."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from voc_absa.analyzer import VoCAnalyzer
from voc_absa.base import DataValidationError
from voc_absa.cleaner import CleaningReport

ASPECTS = (
    "Product_Quality",
    "Delivery_Shipping",
    "Packaging",
    "Price_Value",
    "Customer_Service",
    "Other",
)


def _sample_star_schema() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, CleaningReport]:
    catalog = pd.DataFrame(
        [
            {"product_id": "P1", "brand": "Alpha", "price_tier": "Budget", "product_name": "Mouse"},
            {"product_id": "P2", "brand": "Beta", "price_tier": "Mid-range", "product_name": "Headset"},
        ]
    )
    reviews = pd.DataFrame(
        [
            {"review_id": "R1", "product_id": "P1", "rating": 5, "review_date": "2026-10-10"},
            {"review_id": "R2", "product_id": "P1", "rating": 2, "review_date": "2026-10-15"},
            {"review_id": "R3", "product_id": "P2", "rating": 4, "review_date": "2026-10-20"},
            {"review_id": "R4", "product_id": "P2", "rating": 1, "review_date": "2026-11-05"},
        ]
    )
    # R1 has 2 aspects (multi-aspect test: must NOT double-count R1's rating!)
    aspects = pd.DataFrame(
        [
            {"review_id": "R1", "aspect_key": "Product_Quality", "sentiment_label": "Positive", "confidence_score": 0.9},
            {"review_id": "R1", "aspect_key": "Delivery_Shipping", "sentiment_label": "Negative", "confidence_score": 0.8},
            {"review_id": "R2", "aspect_key": "Delivery_Shipping", "sentiment_label": "Negative", "confidence_score": 0.85},
            {"review_id": "R3", "aspect_key": "Product_Quality", "sentiment_label": "Positive", "confidence_score": 0.92},
            {"review_id": "R4", "aspect_key": "Product_Quality", "sentiment_label": "Negative", "confidence_score": 0.95},
        ]
    )
    report = CleaningReport(
        raw_rows=10,
        duplicates_removed=2,
        invalid_meta_removed=1,
        empty_or_short_removed=2,
        spam_coin_removed=1,
        valid_rows=4,
        categories_normalized=2,
        orphan_product_keys=0,
    )
    return catalog, reviews, aspects, report


def test_hand_calculated_kpis_and_anti_double_counting() -> None:
    catalog, reviews, aspects, report = _sample_star_schema()
    analyzer = VoCAnalyzer(aspects=ASPECTS)
    summary = analyzer.analyze(reviews, aspects, catalog, report)
    anchors = summary["anchor_metrics"]

    # Avg rating strictly over 4 distinct reviews: (5+2+4+1)/4 = 3.00
    assert anchors["valid_reviews"] == 4
    assert anchors["total_aspect_mentions"] == 5
    assert anchors["avg_rating"] == pytest.approx(3.00, abs=0.001)
    # Hidden complaint: R1 (rating 5, negative Delivery_Shipping)
    assert anchors["hidden_complaint_count"] == 1
    assert anchors["negative_review_count" if "negative_review_count" in anchors else "reviews_with_negative_aspect"] == 3

    by_aspect = {r["aspect_key"]: r for r in summary["aspect_summary"]}
    # Delivery_Shipping: mentioned in 2/4 = 50%, 2 neg => NegRate = 100%, NSS = -100
    # Rating with complaint (R1=5, R2=2) = 3.50; without (R3=4, R4=1) = 2.50; gap = +1.00
    deliv = by_aspect["Delivery_Shipping"]
    assert deliv["mention_rate_pct"] == pytest.approx(50.0, abs=0.01)
    assert deliv["negative_rate_pct"] == pytest.approx(100.0, abs=0.01)
    assert deliv["nss"] == pytest.approx(-100.0, abs=0.01)
    assert deliv["rating_gap"] == pytest.approx(1.00, abs=0.01)

    # Product_Quality: mentioned in 3/4 = 75%, 2 pos, 1 neg => NSS = (2-1)/3 * 100 = +33.33
    # Rating with complaint (R4=1) = 1.00; without (R1=5, R2=2, R3=4) = 3.67; gap = -2.67
    pq = by_aspect["Product_Quality"]
    assert pq["mention_rate_pct"] == pytest.approx(75.0, abs=0.01)
    assert pq["nss"] == pytest.approx(33.33, abs=0.01)
    assert pq["rating_gap"] == pytest.approx(-2.67, abs=0.01)


def test_sqlite_cte_reconciliation_zero_variance() -> None:
    """Mirror sql/analytics_views.sql logic in SQLite to assert 0.00 delta vs Python."""
    catalog, reviews, aspects, report = _sample_star_schema()
    summary = VoCAnalyzer(aspects=ASPECTS).analyze(reviews, aspects, catalog, report)
    py_by_aspect = {r["aspect_key"]: r for r in summary["aspect_summary"]}

    conn = sqlite3.connect(":memory:")
    catalog.to_sql("dim_products", conn, index=False)
    reviews.to_sql("fact_reviews", conn, index=False)
    aspects.to_sql("fact_review_aspects", conn, index=False)
    pd.DataFrame({"aspect_key": list(ASPECTS)}).to_sql("dim_aspects", conn, index=False)

    sql_rows = conn.execute(
        """
        WITH aspect_flags AS (
            SELECT
                fr.review_id,
                fr.rating,
                da.aspect_key,
                MAX(CASE WHEN fra.aspect_key IS NOT NULL THEN 1 ELSE 0 END) AS is_mentioned,
                MAX(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END) AS is_positive,
                MAX(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END) AS is_negative
            FROM fact_reviews AS fr
            CROSS JOIN dim_aspects AS da
            LEFT JOIN fact_review_aspects AS fra
                ON fr.review_id = fra.review_id
                AND da.aspect_key = fra.aspect_key
            GROUP BY fr.review_id, fr.rating, da.aspect_key
        )
        SELECT
            aspect_key,
            SUM(is_mentioned) AS mention_count,
            ROUND(
                (SUM(is_positive) - SUM(is_negative)) * 100.0
                / NULLIF(SUM(is_mentioned), 0),
                2
            ) AS nss,
            ROUND(
                COALESCE(AVG(CASE WHEN is_negative = 1 THEN rating * 1.0 END), 0)
                - COALESCE(AVG(CASE WHEN is_negative = 0 THEN rating * 1.0 END), 0),
                2
            ) AS rating_gap
        FROM aspect_flags
        GROUP BY aspect_key
        """
    ).fetchall()
    conn.close()

    for ak, m_cnt, nss, gap in sql_rows:
        py = py_by_aspect[ak]
        assert int(m_cnt) == py["mention_count"]
        if m_cnt > 0:
            assert float(nss) == pytest.approx(py["nss"], abs=0.01)
        if ak in ("Product_Quality", "Delivery_Shipping"):
            assert float(gap) == pytest.approx(py["rating_gap"], abs=0.01)


def test_analyzer_rejects_duplicate_review_id() -> None:
    catalog, reviews, aspects, report = _sample_star_schema()
    dup_reviews = pd.concat([reviews, reviews.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate review_id"):
        VoCAnalyzer(aspects=ASPECTS).analyze(dup_reviews, aspects, catalog, report)
