"""Offline contract and waterfall tests for ReviewCleaner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from voc_absa.base import DataValidationError, MissingColumnError
from voc_absa.cleaner import ReviewCleaner

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_cleaner() -> ReviewCleaner:
    return ReviewCleaner.from_teencode_file(FIXTURES_DIR / "teencode_fixture.json")


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_id": "1",
                "product_id": "1001",
                "rating": 5,
                "title": "Cực kì hài lòng",
                "content": "Sp ko lỗi, ship nhanh",
                "created_at": "2026-11-01T10:00:00Z",
            },
            {
                "review_id": "1",  # duplicate ID
                "product_id": "1001",
                "rating": 5,
                "title": "Cực kì hài lòng",
                "content": "Sp ko lỗi, ship nhanh",
                "created_at": "2026-11-01T10:00:00Z",
            },
            {
                "review_id": "2",  # invalid rating
                "product_id": "1001",
                "rating": 9,
                "title": "Bad meta",
                "content": "Chuột dùng khá ổn",
                "created_at": "2026-11-02T10:00:00Z",
            },
            {
                "review_id": "3",  # empty content with Tiki auto-generated title
                "product_id": "1001",
                "rating": 5,
                "title": "Cực kì hài lòng",
                "content": "",
                "created_at": "2026-11-03T10:00:00Z",
            },
            {
                "review_id": "4",  # coin-farming spam
                "product_id": "1001",
                "rating": 5,
                "title": "Cực kì hài lòng",
                "content": "Hình ảnh chỉ mang tính chất nhận xu thôi",
                "created_at": "2026-11-04T10:00:00Z",
            },
            {
                "review_id": "5",  # valid with orphan product_id
                "product_id": "9999",
                "rating": 3,
                "title": "Bình thường",
                "content": "Đóng gói ổn, giá hơi cao",
                "created_at": "2026-11-05T10:00:00Z",
            },
        ]
    )


def test_clean_empty_dataframe_raises() -> None:
    cleaner = _make_cleaner()
    with pytest.raises(DataValidationError, match="empty"):
        cleaner.clean(pd.DataFrame())


def test_clean_missing_required_column_raises() -> None:
    cleaner = _make_cleaner()
    bad_df = _sample_raw_df().drop(columns=["content"])
    with pytest.raises(MissingColumnError, match="content"):
        cleaner.clean(bad_df)


def test_clean_all_null_core_column_raises() -> None:
    cleaner = _make_cleaner()
    bad_df = _sample_raw_df()
    bad_df["rating"] = pd.NA
    with pytest.raises(DataValidationError, match="rating"):
        cleaner.clean(bad_df)


def test_clean_waterfall_counts_teencode_and_orphan_keys() -> None:
    cleaner = _make_cleaner()
    raw = _sample_raw_df()
    raw_snapshot = raw.copy()
    catalog = pd.read_csv(FIXTURES_DIR / "catalog_fixture.csv", dtype={"product_id": str})

    clean_df, report = cleaner.clean(raw, catalog_df=catalog)

    # Non-mutation assertion
    pd.testing.assert_frame_equal(raw, raw_snapshot)

    assert report.raw_rows == 6
    assert report.duplicates_removed == 1
    assert report.invalid_meta_removed == 1
    assert report.empty_or_short_removed == 1
    assert report.spam_coin_removed == 1
    assert report.valid_rows == 2
    assert report.orphan_product_keys == 1
    assert report.valid_review_rate_pct == pytest.approx(33.33, abs=0.01)

    row1 = clean_df.loc[clean_df["review_id"] == "1"].iloc[0]
    assert "sản phẩm" in row1["content_clean"]
    assert "không" in row1["content_clean"]
    assert "giao hàng" in row1["content_clean"]


def test_clean_is_idempotent() -> None:
    cleaner = _make_cleaner()
    catalog = pd.read_csv(FIXTURES_DIR / "catalog_fixture.csv", dtype={"product_id": str})
    once_df, _ = cleaner.clean(_sample_raw_df(), catalog_df=catalog)
    twice_df, report2 = cleaner.clean(once_df, catalog_df=catalog)

    assert report2.total_dropped == 0
    pd.testing.assert_frame_equal(once_df, twice_df)
