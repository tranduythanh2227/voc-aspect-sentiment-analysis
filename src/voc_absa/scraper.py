"""Tiki public reviews API scraper and offline immutable snapshot loader."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from voc_absa.base import BaseScraper, ScraperError

logger = logging.getLogger(__name__)


class TikiReviewScraper(BaseScraper):
    """Collects paginated customer reviews from Tiki's public v2 reviews API."""

    def __init__(
        self,
        base_url: str,
        raw_dir: Path,
        page_size: int = 20,
        max_reviews_per_sku: int = 500,
        timeout_sec: int = 15,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        rate_limit_sec: float = 0.3,
        user_agent: str = "Mozilla/5.0",
        session: requests.Session | None = None,
    ) -> None:
        """Initialize the Tiki review scraper.

        Args:
            base_url: Tiki reviews API URL.
            raw_dir: Directory where immutable JSON snapshots are archived.
            page_size: Reviews requested per API page.
            max_reviews_per_sku: Maximum reviews fetched per SKU.
            timeout_sec: Request timeout in seconds.
            max_retries: Max retries on transient HTTP failures.
            backoff_factor: Exponential backoff multiplier.
            rate_limit_sec: Delay between API page requests.
            user_agent: HTTP User-Agent string.
            session: Optional injected requests.Session for tests.
        """
        super().__init__(
            base_url=base_url,
            raw_dir=raw_dir,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            rate_limit_sec=rate_limit_sec,
            user_agent=user_agent,
            session=session,
        )
        self.page_size = page_size
        self.max_reviews_per_sku = max_reviews_per_sku

    def fetch_product_reviews(
        self,
        product_id: str,
        max_reviews: int | None = None,
    ) -> dict[str, Any]:
        """Fetch raw paginated reviews for one Tiki product.

        Args:
            product_id: Tiki numeric product identifier as string.
            max_reviews: Optional override for maximum reviews to fetch.

        Returns:
            Dictionary containing product metadata and raw review objects.

        Raises:
            ScraperError: If an API request fails mid-collection.
        """
        cap = self.max_reviews_per_sku if max_reviews is None else max_reviews
        max_pages = max(1, (cap + self.page_size - 1) // self.page_size)
        collected: list[dict[str, Any]] = []
        reported_total = 0
        rating_summary: dict[str, Any] = {}

        for page in range(1, max_pages + 1):
            params = {
                "limit": self.page_size,
                "include": "comments,contribute_info",
                "sort": "score|desc,id|desc,stars|all",
                "page": page,
                "product_id": str(product_id),
            }
            payload = self._get_json(self.base_url, params=params)
            paging = payload.get("paging") or {}
            reported_total = int(paging.get("total", reported_total) or 0)
            last_page = int(paging.get("last_page", 1) or 1)
            if page == 1 and isinstance(payload.get("stars"), dict):
                rating_summary = payload["stars"]

            batch = payload.get("data") or []
            if not batch:
                break
            collected.extend(batch)
            if len(collected) >= cap or page >= last_page:
                break

        collected = collected[:cap]
        logger.info(
            "Fetched %d / %d reported reviews for product_id=%s",
            len(collected),
            reported_total,
            product_id,
        )
        return {
            "source": "tiki_v2_reviews",
            "product_id": str(product_id),
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "reported_total": reported_total,
            "fetched_count": len(collected),
            "rating_summary": rating_summary,
            "reviews": collected,
        }

    def parse_reviews(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Normalize a raw Tiki product review snapshot into flat records.

        Args:
            payload: Raw snapshot dictionary returned by fetch_product_reviews
                or loaded from disk.

        Returns:
            List of flat dictionaries with canonical review fields.
        """
        product_id = str(payload.get("product_id", "")).strip()
        records: list[dict[str, Any]] = []
        for item in payload.get("reviews", []):
            if not isinstance(item, dict):
                continue
            raw_ts = item.get("created_at")
            created_iso = self._epoch_to_utc_iso(raw_ts)
            timeline = item.get("timeline") or {}
            is_purchased = bool(
                item.get("is_photo") is not None
                or timeline.get("review_created_date")
                or (item.get("created_by") or {}).get("purchased_at")
                or item.get("purchased_at")
            )
            records.append(
                {
                    "review_id": str(item.get("id", "")).strip() or None,
                    "product_id": product_id or str(item.get("product_id", "")).strip() or None,
                    "rating": item.get("rating"),
                    "title": item.get("title"),
                    "content": item.get("content"),
                    "created_at": created_iso,
                    "thank_count": item.get("thank_count", 0),
                    "comment_count": item.get("comment_count", 0),
                    "is_purchased": is_purchased,
                    "customer_id": str(item.get("customer_id", "")).strip() or None,
                }
            )
        return records

    @staticmethod
    def _epoch_to_utc_iso(raw_ts: Any) -> str | None:
        """Convert epoch seconds or ISO string into UTC ISO-8601 string."""
        if raw_ts is None or raw_ts == "":
            return None
        if isinstance(raw_ts, (int, float)):
            try:
                return datetime.fromtimestamp(float(raw_ts), tz=UTC).isoformat()
            except (OSError, OverflowError, ValueError):
                return None
        text = str(raw_ts).strip()
        if text.isdigit():
            try:
                return datetime.fromtimestamp(float(text), tz=UTC).isoformat()
            except (OSError, OverflowError, ValueError):
                return None
        return text or None

    def extract_catalog(
        self,
        catalog_df: pd.DataFrame,
        snapshot_date: str | None = None,
    ) -> list[Path]:
        """Fetch and archive raw snapshots for every product in the catalog.

        Args:
            catalog_df: DataFrame containing a 'product_id' column.
            snapshot_date: Optional YYYY-MM-DD snapshot directory name.

        Returns:
            List of archived raw JSON file paths.

        Raises:
            ScraperError: If catalog lacks 'product_id' or archiving fails.
        """
        if "product_id" not in catalog_df.columns:
            raise ScraperError("Product catalog missing required 'product_id' column.")
        date_str = snapshot_date or self.utc_today_str()
        saved_paths: list[Path] = []
        for pid in catalog_df["product_id"].astype(str).tolist():
            payload = self.fetch_product_reviews(product_id=pid)
            saved_paths.append(
                self.save_raw_snapshot(
                    snapshot_date=date_str,
                    filename=f"tiki_reviews_{pid}.json",
                    payload=payload,
                )
            )
        logger.info("Archived %d SKU snapshots to %s", len(saved_paths), date_str)
        return saved_paths


class RawSnapshotLoader:
    """Read-only loader for replaying immutable raw JSON review snapshots offline."""

    def __init__(self, raw_dir: Path, parser: TikiReviewScraper | None = None) -> None:
        """Initialize the offline snapshot loader.

        Args:
            raw_dir: Root directory containing dated raw snapshot subfolders.
            parser: Optional parser implementing parse_reviews().
        """
        self.raw_dir = Path(raw_dir)
        self._parser = parser

    def list_snapshot_files(self, snapshot_date: str = "all") -> list[Path]:
        """Return sorted JSON snapshot file paths for a date or all dates.

        Args:
            snapshot_date: Either 'YYYY-MM-DD' or 'all'.

        Returns:
            Sorted list of JSON file paths.

        Raises:
            ScraperError: If no matching snapshot directory or files exist.
        """
        if not self.raw_dir.exists():
            raise ScraperError(f"Raw snapshot directory not found: {self.raw_dir}")

        if snapshot_date == "all":
            date_dirs = sorted(p for p in self.raw_dir.iterdir() if p.is_dir())
        else:
            target = self.raw_dir / snapshot_date
            if not target.is_dir():
                raise ScraperError(f"Snapshot folder not found: {target}")
            date_dirs = [target]

        files: list[Path] = []
        for folder in date_dirs:
            files.extend(sorted(folder.glob("*.json")))
        if not files:
            raise ScraperError(
                f"No JSON review snapshots found under {self.raw_dir} for '{snapshot_date}'."
            )
        return files

    def load_reviews(self, snapshot_date: str = "all") -> pd.DataFrame:
        """Load and flatten raw JSON snapshots into a single DataFrame without mutating disk.

        Args:
            snapshot_date: Either 'YYYY-MM-DD' or 'all'.

        Returns:
            DataFrame of flat raw review records.
        """
        files = self.list_snapshot_files(snapshot_date=snapshot_date)
        parser = self._parser or TikiReviewScraper(base_url="", raw_dir=self.raw_dir)
        rows: list[dict[str, Any]] = []
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ScraperError(f"Failed reading snapshot {path}: {exc}") from exc
            parsed = parser.parse_reviews(payload)
            snapshot_tag = path.parent.name
            for row in parsed:
                row["snapshot_date"] = snapshot_tag
            rows.extend(parsed)
        logger.info("Loaded %d raw review rows from %d snapshot files.", len(rows), len(files))
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        """Return count of available raw JSON snapshot files."""
        if not self.raw_dir.exists():
            return 0
        return sum(1 for p in self.raw_dir.rglob("*.json") if p.is_file())

    def __repr__(self) -> str:
        """Return concise representation."""
        return f"RawSnapshotLoader(raw_dir={self.raw_dir.name!r}, files={len(self)})"
