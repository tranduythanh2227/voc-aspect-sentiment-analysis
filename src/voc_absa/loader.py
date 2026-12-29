"""PostgreSQL loader executing schema DDL, analytical views, and idempotent UPSERTs."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from voc_absa.base import DatabaseLoadError

logger = logging.getLogger(__name__)


class PostgresLoader:
    """Loads dimensions, Dual-Fact tables, and ETL run telemetry into PostgreSQL."""

    def __init__(self, database_url: str | None = None) -> None:
        """Initialize PostgresLoader from explicit URL or DATABASE_URL env var.

        Args:
            database_url: Optional SQLAlchemy PostgreSQL connection URI.

        Raises:
            DatabaseLoadError: If no database URL is available.
        """
        load_dotenv()
        resolved = database_url or os.getenv("DATABASE_URL")
        if not resolved:
            raise DatabaseLoadError(
                "DATABASE_URL is not set. Copy .env.example to .env and configure PostgreSQL."
            )
        if resolved.startswith("postgresql://"):
            resolved = resolved.replace("postgresql://", "postgresql+psycopg2://", 1)
        elif resolved.startswith("postgres://"):
            resolved = resolved.replace("postgres://", "postgresql+psycopg2://", 1)
        self._database_url = resolved
        self._engine: Engine | None = None

    @property
    def engine(self) -> Engine:
        """Lazily construct and cache the SQLAlchemy Engine."""
        if self._engine is None:
            try:
                self._engine = create_engine(self._database_url, pool_pre_ping=True)
            except Exception as exc:
                raise DatabaseLoadError(f"Failed creating PostgreSQL engine: {exc}") from exc
        return self._engine

    def execute_sql_file(self, sql_path: Path) -> None:
        """Execute all statements in a SQL script inside a single transaction.

        Args:
            sql_path: Path to the SQL script file.

        Raises:
            DatabaseLoadError: If the file is missing or SQL execution fails.
        """
        path = Path(sql_path)
        if not path.exists():
            raise DatabaseLoadError(f"SQL file not found: {path}")
        sql_text = path.read_text(encoding="utf-8")
        try:
            with self.engine.begin() as conn:
                conn.exec_driver_sql(sql_text)
            logger.info("Executed SQL script %s", path.name)
        except SQLAlchemyError as exc:
            raise DatabaseLoadError(f"Failed executing {path.name}: {exc}") from exc

    def upsert_products(self, catalog_df: pd.DataFrame) -> int:
        """Idempotently UPSERT product dimension rows into dim_products.

        Args:
            catalog_df: DataFrame matching dim_products columns.

        Returns:
            Number of rows processed.
        """
        records = catalog_df[
            [
                "product_id",
                "product_name",
                "brand",
                "category",
                "sub_category",
                "price_vnd",
                "price_tier",
            ]
        ].to_dict(orient="records")
        stmt = text(
            """
            INSERT INTO dim_products (
                product_id, product_name, brand, category,
                sub_category, price_vnd, price_tier
            ) VALUES (
                :product_id, :product_name, :brand, :category,
                :sub_category, :price_vnd, :price_tier
            )
            ON CONFLICT (product_id) DO UPDATE SET
                product_name = EXCLUDED.product_name,
                brand        = EXCLUDED.brand,
                category     = EXCLUDED.category,
                sub_category = EXCLUDED.sub_category,
                price_vnd    = EXCLUDED.price_vnd,
                price_tier   = EXCLUDED.price_tier,
                updated_at   = NOW();
            """
        )
        return self._execute_batch(stmt, records, "dim_products")

    def upsert_reviews(self, fact_reviews_df: pd.DataFrame) -> int:
        """Idempotently UPSERT valid reviews into fact_reviews (1 row / review_id).

        Args:
            fact_reviews_df: Cleaned review-grain DataFrame.

        Returns:
            Number of rows processed.
        """
        cols = [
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
        records = fact_reviews_df[cols].to_dict(orient="records")
        stmt = text(
            """
            INSERT INTO fact_reviews (
                review_id, product_id, rating, title, content, content_clean,
                char_len, review_date, created_at, thank_count, is_purchased
            ) VALUES (
                :review_id, :product_id, :rating, :title, :content, :content_clean,
                :char_len, CAST(:review_date AS DATE), CAST(:created_at AS TIMESTAMPTZ),
                :thank_count, :is_purchased
            )
            ON CONFLICT (review_id) DO UPDATE SET
                product_id    = EXCLUDED.product_id,
                rating        = EXCLUDED.rating,
                title         = EXCLUDED.title,
                content       = EXCLUDED.content,
                content_clean = EXCLUDED.content_clean,
                char_len      = EXCLUDED.char_len,
                review_date   = EXCLUDED.review_date,
                created_at    = EXCLUDED.created_at,
                thank_count   = EXCLUDED.thank_count,
                is_purchased  = EXCLUDED.is_purchased;
            """
        )
        return self._execute_batch(stmt, records, "fact_reviews")

    def upsert_review_aspects(self, fact_aspects_df: pd.DataFrame) -> int:
        """Idempotently UPSERT aspect sentiment rows into fact_review_aspects.

        Args:
            fact_aspects_df: DataFrame at grain (review_id, aspect_key).

        Returns:
            Number of rows processed.
        """
        cols = ["review_id", "aspect_key", "sentiment_label", "confidence_score"]
        records = fact_aspects_df[cols].to_dict(orient="records")
        stmt = text(
            """
            INSERT INTO fact_review_aspects (
                review_id, aspect_key, sentiment_label, confidence_score
            ) VALUES (
                :review_id, :aspect_key, :sentiment_label, :confidence_score
            )
            ON CONFLICT (review_id, aspect_key) DO UPDATE SET
                sentiment_label  = EXCLUDED.sentiment_label,
                confidence_score = EXCLUDED.confidence_score;
            """
        )
        return self._execute_batch(stmt, records, "fact_review_aspects")

    def log_etl_run(
        self,
        snapshot_date: str,
        raw_rows: int,
        valid_rows: int,
        dropped_rows: int,
        aspect_rows: int,
        duration_sec: float,
        status: str = "SUCCESS",
    ) -> None:
        """Insert one operational telemetry row into etl_run_logs."""
        valid_rate = round((valid_rows / raw_rows) * 100.0, 2) if raw_rows > 0 else 0.0
        stmt = text(
            """
            INSERT INTO etl_run_logs (
                snapshot_date, raw_rows, valid_rows, dropped_rows,
                aspect_rows, valid_review_rate_pct, duration_sec, status
            ) VALUES (
                CAST(:snapshot_date AS DATE), :raw_rows, :valid_rows, :dropped_rows,
                :aspect_rows, :valid_review_rate_pct, :duration_sec, :status
            );
            """
        )
        try:
            with self.engine.begin() as conn:
                conn.execute(
                    stmt,
                    {
                        "snapshot_date": snapshot_date,
                        "raw_rows": int(raw_rows),
                        "valid_rows": int(valid_rows),
                        "dropped_rows": int(dropped_rows),
                        "aspect_rows": int(aspect_rows),
                        "valid_review_rate_pct": valid_rate,
                        "duration_sec": round(float(duration_sec), 2),
                        "status": status,
                    },
                )
        except SQLAlchemyError as exc:
            raise DatabaseLoadError(f"Failed inserting etl_run_logs: {exc}") from exc

    def _execute_batch(
        self,
        stmt: object,
        records: list[dict[str, object]],
        table_name: str,
    ) -> int:
        """Execute a parameterized UPSERT batch inside a single transaction."""
        if not records:
            logger.info("No rows to upsert for %s.", table_name)
            return 0
        try:
            with self.engine.begin() as conn:
                conn.execute(stmt, records)  # type: ignore[arg-type]
            logger.info("Upserted %d rows into %s", len(records), table_name)
            return len(records)
        except SQLAlchemyError as exc:
            raise DatabaseLoadError(f"UPSERT failed on {table_name}: {exc}") from exc

    def dispose(self) -> None:
        """Dispose pooled database connections."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    def __repr__(self) -> str:
        """Return safe representation without exposing connection credentials."""
        return f"PostgresLoader(connected={self._engine is not None})"
