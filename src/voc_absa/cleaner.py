"""Pure, idempotent Vietnamese review cleaning and spam-filtering waterfall."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from voc_absa.base import DataValidationError, MissingColumnError

logger = logging.getLogger(__name__)

_SPAM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"nhận\s*xu|lấy\s*xu|kiếm\s*xu|tích\s*xu|săn\s*xu", re.IGNORECASE),
    re.compile(r"mang\s+tính\s+chất\s+(?:nhận\s*xu|minh\s*họa|tham\s*khảo)", re.IGNORECASE),
    re.compile(r"hình\s+ảnh\s+(?:chỉ\s+)?mang\s+tính\s+chất", re.IGNORECASE),
    re.compile(r"cho\s+đủ\s+(?:ký\s*tự|kí\s*tự|chữ|số\s*từ)", re.IGNORECASE),
    re.compile(r"(.)\1{6,}", re.IGNORECASE),
    re.compile(r"\b(\w+)(\s+\1){4,}\b", re.IGNORECASE),
)

_MEANINGFUL_CHAR_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]")
_MULTISPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s.,!?;:\-/%()À-ỹ]", re.UNICODE)


@dataclass(frozen=True)
class CleaningReport:
    """Immutable audit summary of the sequential review cleaning waterfall."""

    raw_rows: int
    duplicates_removed: int
    invalid_meta_removed: int
    empty_or_short_removed: int
    spam_coin_removed: int
    valid_rows: int
    categories_normalized: int
    orphan_product_keys: int

    @property
    def total_dropped(self) -> int:
        """Return total number of dropped rows across all waterfall steps."""
        return (
            self.duplicates_removed
            + self.invalid_meta_removed
            + self.empty_or_short_removed
            + self.spam_coin_removed
        )

    @property
    def valid_review_rate_pct(self) -> float:
        """Return Valid Review Rate percentage in [0, 100]."""
        if self.raw_rows == 0:
            return 0.0
        return round((self.valid_rows / self.raw_rows) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report fields and derived rates to a JSON-safe dictionary."""
        payload = asdict(self)
        payload["total_dropped"] = self.total_dropped
        payload["valid_review_rate_pct"] = self.valid_review_rate_pct
        return payload


class ReviewCleaner:
    """Validates, deduplicates, filters spam, and normalizes Vietnamese reviews.

    All transformations are pure (never mutating caller DataFrames) and idempotent:
    running clean() twice produces identical output and zero extra drops.
    """

    def __init__(
        self,
        required_columns: tuple[str, ...] = (
            "review_id",
            "product_id",
            "rating",
            "content",
            "created_at",
        ),
        core_non_null_columns: tuple[str, ...] = (
            "review_id",
            "product_id",
            "rating",
            "created_at",
        ),
        min_char_len: int = 5,
        teencode_map: dict[str, str] | None = None,
    ) -> None:
        """Initialize the review cleaner.

        Args:
            required_columns: Columns required on incoming raw DataFrames.
            core_non_null_columns: Required columns that cannot be all-null.
            min_char_len: Minimum count of alphanumeric/Vietnamese characters in content.
            teencode_map: Optional dictionary mapping lowercase teencode to standard forms.
        """
        self.required_columns = required_columns
        self.core_non_null_columns = core_non_null_columns
        self.min_char_len = min_char_len
        self.teencode_map = {
            unicodedata.normalize("NFC", k.strip().lower()): unicodedata.normalize(
                "NFC", v.strip().lower()
            )
            for k, v in (teencode_map or {}).items()
            if k.strip() and v.strip()
        }
        self._teencode_regex = self._compile_teencode_regex(self.teencode_map)

    @classmethod
    def from_teencode_file(
        cls,
        teencode_path: Path,
        required_columns: tuple[str, ...] = (
            "review_id",
            "product_id",
            "rating",
            "content",
            "created_at",
        ),
        core_non_null_columns: tuple[str, ...] = (
            "review_id",
            "product_id",
            "rating",
            "created_at",
        ),
        min_char_len: int = 5,
    ) -> ReviewCleaner:
        """Construct a ReviewCleaner by loading a JSON teencode dictionary.

        Args:
            teencode_path: Path to JSON file mapping abbreviations to standard words.
            required_columns: Columns required on incoming raw DataFrames.
            core_non_null_columns: Columns that must contain at least one non-null value.
            min_char_len: Minimum meaningful character count threshold.

        Returns:
            Configured ReviewCleaner instance.

        Raises:
            DataValidationError: If the teencode dictionary file cannot be parsed.
        """
        path = Path(teencode_path)
        if not path.exists():
            raise DataValidationError(f"Teencode dictionary not found: {path}")
        try:
            mapping = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataValidationError(f"Invalid teencode JSON {path}: {exc}") from exc
        if not isinstance(mapping, dict):
            raise DataValidationError(f"Teencode dictionary must be a JSON object: {path}")
        return cls(
            required_columns=required_columns,
            core_non_null_columns=core_non_null_columns,
            min_char_len=min_char_len,
            teencode_map=mapping,
        )

    @staticmethod
    def _compile_teencode_regex(mapping: dict[str, str]) -> re.Pattern[str] | None:
        """Compile a single word-boundary-safe regex for teencode replacement."""
        if not mapping:
            return None
        sorted_keys = sorted(mapping.keys(), key=len, reverse=True)
        escaped = "|".join(re.escape(k) for k in sorted_keys)
        return re.compile(rf"(?<![0-9a-zA-ZÀ-ỹ])({escaped})(?![0-9a-zA-ZÀ-ỹ])", re.IGNORECASE)

    def _validate_contract(self, df: pd.DataFrame) -> None:
        """Validate non-empty, required columns, and non-all-null core fields."""
        if df.empty:
            raise DataValidationError("Input review DataFrame is empty.")
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise MissingColumnError(
                f"Input review DataFrame is missing required columns: {missing}"
            )
        all_null_cols = [
            col for col in self.core_non_null_columns if df[col].isna().all()
        ]
        if all_null_cols:
            raise DataValidationError(
                f"Core required columns are completely null: {all_null_cols}"
            )

    def normalize_text(self, text: str) -> str:
        """Normalize Unicode NFC, lowercase, strip filler symbols, and expand teencode.

        Args:
            text: Raw Vietnamese review content string.

        Returns:
            Normalized lowercase Vietnamese text.
        """
        normalized = unicodedata.normalize("NFC", text).lower()
        normalized = _PUNCT_STRIP_RE.sub(" ", normalized)
        normalized = _MULTISPACE_RE.sub(" ", normalized).strip()
        if self._teencode_regex is not None:
            normalized = self._teencode_regex.sub(
                lambda m: self.teencode_map.get(m.group(1).lower(), m.group(1).lower()),
                normalized,
            )
            normalized = _MULTISPACE_RE.sub(" ", normalized).strip()
        return normalized

    @staticmethod
    def is_spam_or_coin_farming(text: str) -> bool:
        """Return True if review text matches spam, coin-farming, or repetition patterns."""
        for pattern in _SPAM_PATTERNS:
            if pattern.search(text):
                return True
        return False

    @staticmethod
    def _count_meaningful_chars(text: str) -> int:
        """Count alphanumeric and Vietnamese diacritic characters."""
        return len(_MEANINGFUL_CHAR_RE.findall(text))

    def clean(
        self,
        raw_df: pd.DataFrame,
        catalog_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, CleaningReport]:
        """Run the full sequential cleaning waterfall without mutating input DataFrames.

        Important Tiki DQ note: filtering inspects ONLY `content`, never Tiki's
        auto-generated `title` (e.g., 'Cực kì hài lòng'), which is populated even
        when customers leave an empty review body.

        Args:
            raw_df: Raw reviews DataFrame.
            catalog_df: Optional product catalog DataFrame for many-to-one enrichment.

        Returns:
            Tuple of (clean_df, CleaningReport).

        Raises:
            DataValidationError: On empty input, all-null core columns, or zero valid rows.
            MissingColumnError: When required columns are absent.
        """
        self._validate_contract(raw_df)
        df = raw_df.copy()
        raw_rows = len(df)

        # Normalize key columns cleanly before deduplication.
        df["review_id"] = df["review_id"].astype("string").str.strip()
        df["product_id"] = df["product_id"].astype("string").str.strip()
        df["review_id"] = df["review_id"].replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})
        df["product_id"] = df["product_id"].replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})

        # Step 1: Deterministic deduplication on review_id (keep earliest valid entry).
        valid_id_mask = df["review_id"].notna()
        null_id_count = int((~valid_id_mask).sum())
        df_with_id = df.loc[valid_id_mask].sort_values(
            by=["review_id", "created_at"],
            kind="mergesort",
            na_position="last",
        )
        before_dedup = len(df_with_id)
        df_dedup = df_with_id.drop_duplicates(subset=["review_id"], keep="first").copy()
        duplicates_removed = before_dedup - len(df_dedup)

        # Step 2: Validate rating in [1..5], non-null product_id, and parseable UTC timestamp.
        df_dedup["rating"] = pd.to_numeric(df_dedup["rating"], errors="coerce")
        parsed_ts = pd.to_datetime(df_dedup["created_at"], utc=True, errors="coerce")
        meta_valid = (
            df_dedup["product_id"].notna()
            & df_dedup["rating"].notna()
            & df_dedup["rating"].isin([1, 2, 3, 4, 5])
            & parsed_ts.notna()
        )
        invalid_meta_removed = null_id_count + int((~meta_valid).sum())
        df_meta = df_dedup.loc[meta_valid].copy()
        df_meta["rating"] = df_meta["rating"].astype(int)
        df_meta["created_at"] = parsed_ts.loc[meta_valid].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        df_meta["review_date"] = parsed_ts.loc[meta_valid].dt.strftime("%Y-%m-%d")

        # Step 3: Filter empty, null, emoji-only, or short content (< min_char_len chars).
        raw_content = df_meta["content"].fillna("").astype(str).map(
            lambda s: unicodedata.normalize("NFC", s).strip()
        )
        meaningful_lens = raw_content.map(self._count_meaningful_chars)
        non_empty_mask = meaningful_lens >= self.min_char_len
        empty_or_short_removed = int((~non_empty_mask).sum())
        df_text = df_meta.loc[non_empty_mask].copy()
        df_text["content"] = raw_content.loc[non_empty_mask]

        # Step 4: Filter spam, coin-farming ("nhận xu"), and excessive repetition.
        spam_mask = df_text["content"].map(self.is_spam_or_coin_farming)
        spam_coin_removed = int(spam_mask.sum())
        df_valid = df_text.loc[~spam_mask].copy()

        # Step 5: Normalize Vietnamese text and expand teencode.
        df_valid["content_clean"] = df_valid["content"].map(self.normalize_text)
        df_valid["char_len"] = df_valid["content_clean"].map(len).astype(int)
        categories_normalized = int(
            (df_valid["content"].str.lower() != df_valid["content_clean"]).sum()
        )

        # Ensure optional metadata columns exist with clean defaults.
        if "title" not in df_valid.columns:
            df_valid["title"] = ""
        else:
            df_valid["title"] = df_valid["title"].fillna("").astype(str)
        if "thank_count" not in df_valid.columns:
            df_valid["thank_count"] = 0
        else:
            df_valid["thank_count"] = (
                pd.to_numeric(df_valid["thank_count"], errors="coerce").fillna(0).astype(int)
            )
        if "is_purchased" not in df_valid.columns:
            df_valid["is_purchased"] = False
        else:
            df_valid["is_purchased"] = df_valid["is_purchased"].fillna(False).astype(bool)

        # Step 6: Optional catalog enrichment using explicit many_to_one merge integrity.
        orphan_product_keys = 0
        if catalog_df is not None:
            cat = catalog_df.copy()
            if "product_id" not in cat.columns:
                raise MissingColumnError("Catalog DataFrame missing required 'product_id' column.")
            cat["product_id"] = cat["product_id"].astype("string").str.strip()
            enrich_cols = [c for c in cat.columns if c == "product_id" or c not in df_valid.columns]
            if len(enrich_cols) > 1:
                left_rows = len(df_valid)
                right_rows = len(cat)
                df_valid = df_valid.merge(
                    cat[enrich_cols],
                    on="product_id",
                    how="left",
                    validate="many_to_one",
                )
                merged_rows = len(df_valid)
                logger.info(
                    "Catalog merge complete: left=%d right=%d merged=%d",
                    left_rows,
                    right_rows,
                    merged_rows,
                )
            known_ids = set(cat["product_id"].dropna().tolist())
            orphan_product_keys = int((~df_valid["product_id"].isin(known_ids)).sum())
            if orphan_product_keys > 0:
                logger.warning(
                    "Detected %d review rows with orphan product_id.", orphan_product_keys
                )

        df_valid = df_valid.reset_index(drop=True)
        report = CleaningReport(
            raw_rows=raw_rows,
            duplicates_removed=duplicates_removed,
            invalid_meta_removed=invalid_meta_removed,
            empty_or_short_removed=empty_or_short_removed,
            spam_coin_removed=spam_coin_removed,
            valid_rows=len(df_valid),
            categories_normalized=categories_normalized,
            orphan_product_keys=orphan_product_keys,
        )
        logger.info("Cleaning waterfall complete: %s", report.to_dict())
        return df_valid, report
