"""Offline unit tests for TikiReviewScraper and RawSnapshotLoader."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from voc_absa.base import ScraperError
from voc_absa.scraper import RawSnapshotLoader, TikiReviewScraper

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parse_reviews_extracts_utc_iso_and_fields(tmp_path: Path) -> None:
    scraper = TikiReviewScraper(base_url="https://example.test", raw_dir=tmp_path)
    payload = {
        "product_id": "1001",
        "reviews": [
            {
                "id": 99,
                "rating": 5,
                "title": "Cực kì hài lòng",
                "content": "Dùng rất tốt",
                "created_at": 1761955200,
                "thank_count": 2,
                "customer_id": 7,
            }
        ],
    }
    rows = scraper.parse_reviews(payload)
    assert len(rows) == 1
    assert rows[0]["review_id"] == "99"
    assert rows[0]["product_id"] == "1001"
    assert rows[0]["created_at"].endswith("+00:00")


def test_fetch_product_reviews_paginates_with_mock_session(tmp_path: Path) -> None:
    session = MagicMock()
    resp1 = MagicMock()
    resp1.json.return_value = {
        "paging": {"total": 2, "last_page": 2},
        "data": [{"id": 1, "rating": 5, "content": "ok tot", "created_at": 1761955200}],
    }
    resp2 = MagicMock()
    resp2.json.return_value = {
        "paging": {"total": 2, "last_page": 2},
        "data": [{"id": 2, "rating": 4, "content": "giao nhanh", "created_at": 1762041600}],
    }
    session.get.side_effect = [resp1, resp2]

    scraper = TikiReviewScraper(
        base_url="https://example.test/reviews",
        raw_dir=tmp_path,
        page_size=1,
        max_reviews_per_sku=2,
        rate_limit_sec=0.0,
        session=session,
    )
    payload = scraper.fetch_product_reviews("1001")
    assert payload["fetched_count"] == 2
    assert len(payload["reviews"]) == 2
    assert session.get.call_count == 2


def test_raw_snapshot_loader_reads_offline_without_mutation() -> None:
    raw_dir = FIXTURES_DIR / "raw"
    loader = RawSnapshotLoader(raw_dir=raw_dir)
    assert len(loader) == 2
    df = loader.load_reviews("2026-12-01")
    assert len(df) == 9
    assert set(df["product_id"].unique()) == {"1001", "1002"}


def test_save_raw_snapshot_refuses_overwrite(tmp_path: Path) -> None:
    scraper = TikiReviewScraper(base_url="https://example.test", raw_dir=tmp_path)
    scraper.save_raw_snapshot("2026-12-01", "sample.json", {"reviews": []})
    with pytest.raises(ScraperError, match="immutable"):
        scraper.save_raw_snapshot("2026-12-01", "sample.json", {"reviews": []})
