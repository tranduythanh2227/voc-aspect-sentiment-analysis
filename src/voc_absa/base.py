"""Base exceptions and abstract scraper interface for the VoC & ABSA pipeline."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class VoCAnalysisError(Exception):
    """Base exception for all handled VoC & ABSA pipeline failures."""


class ConfigError(VoCAnalysisError):
    """Raised when configuration YAML or required parameters are invalid."""


class ScraperError(VoCAnalysisError):
    """Raised when fetching or loading raw review snapshots fails."""


class MissingColumnError(VoCAnalysisError):
    """Raised when an input DataFrame is missing one or more required columns."""


class DataValidationError(VoCAnalysisError):
    """Raised when input data violates schema, nullability, or integrity contracts."""


class ModelingError(VoCAnalysisError):
    """Raised when ABSA training, evaluation, or inference fails."""


class DatabaseLoadError(VoCAnalysisError):
    """Raised when PostgreSQL connection, DDL execution, or UPSERT fails."""


class BaseScraper(ABC):
    """Abstract base scraper centralizing HTTP retries, rate limits, and raw archiving.

    Subclasses implement endpoint-specific fetching and payload parsing while
    reusing deterministic retry backoff and immutable JSON snapshot persistence.
    """

    def __init__(
        self,
        base_url: str,
        raw_dir: Path,
        timeout_sec: int = 15,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        rate_limit_sec: float = 0.3,
        user_agent: str = "Mozilla/5.0",
        session: requests.Session | None = None,
    ) -> None:
        """Initialize the base HTTP scraper.

        Args:
            base_url: Target API endpoint URL.
            raw_dir: Root directory where immutable raw JSON snapshots are written.
            timeout_sec: Per-request HTTP timeout in seconds.
            max_retries: Maximum retry count for transient HTTP errors.
            backoff_factor: Exponential backoff factor between retries.
            rate_limit_sec: Polite sleep interval between outbound requests.
            user_agent: HTTP User-Agent header value.
            session: Optional injected requests.Session for offline unit testing.
        """
        self.base_url = base_url
        self.raw_dir = Path(raw_dir)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.rate_limit_sec = rate_limit_sec
        self.user_agent = user_agent
        self._session = session or self._build_session()

    def _build_session(self) -> requests.Session:
        """Build a requests.Session configured with retry backoff."""
        session = requests.Session()
        retry = Retry(
            total=self.max_retries,
            backoff_factor=self.backoff_factor,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept": "application/json, text/plain, */*",
            }
        )
        return session

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        """Issue a rate-limited GET request and decode its JSON payload.

        Args:
            url: Endpoint URL.
            params: Query string parameters.

        Returns:
            Decoded JSON response dictionary.

        Raises:
            ScraperError: If the HTTP request fails or returns non-JSON content.
        """
        try:
            response = self._session.get(
                url,
                params=params,
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise ScraperError(f"HTTP request failed for {url} ({params}): {exc}") from exc
        except ValueError as exc:
            raise ScraperError(f"Invalid JSON returned from {url} ({params}): {exc}") from exc
        finally:
            if self.rate_limit_sec > 0:
                time.sleep(self.rate_limit_sec)

        if not isinstance(payload, dict):
            raise ScraperError(f"Expected JSON object from {url}, got {type(payload).__name__}.")
        return payload

    def save_raw_snapshot(
        self,
        snapshot_date: str,
        filename: str,
        payload: dict[str, Any],
    ) -> Path:
        """Persist an immutable raw JSON snapshot without overwriting existing files.

        Args:
            snapshot_date: Snapshot folder date string (YYYY-MM-DD).
            filename: Output JSON filename.
            payload: Serializable JSON dictionary.

        Returns:
            Path to the persisted snapshot file.

        Raises:
            ScraperError: If the target immutable file already exists.
        """
        target_dir = self.raw_dir / snapshot_date
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename
        if target_path.exists():
            raise ScraperError(
                f"Refusing to overwrite immutable raw snapshot: {target_path}"
            )
        target_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.debug("Archived raw snapshot %s", target_path.name)
        return target_path

    @staticmethod
    def utc_today_str() -> str:
        """Return current UTC date formatted as YYYY-MM-DD."""
        return datetime.now(UTC).strftime("%Y-%m-%d")

    @abstractmethod
    def fetch_product_reviews(
        self,
        product_id: str,
        max_reviews: int,
    ) -> dict[str, Any]:
        """Fetch raw paginated reviews for a single product.

        Args:
            product_id: Source platform product identifier.
            max_reviews: Maximum number of reviews to collect for this product.

        Returns:
            Raw snapshot payload dictionary.
        """

    @abstractmethod
    def parse_reviews(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Normalize a raw product snapshot payload into flat review records.

        Args:
            payload: Raw snapshot payload dictionary.

        Returns:
            List of normalized review dictionaries.
        """

    def __repr__(self) -> str:
        """Return concise string representation."""
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"rate_limit_sec={self.rate_limit_sec})"
        )
