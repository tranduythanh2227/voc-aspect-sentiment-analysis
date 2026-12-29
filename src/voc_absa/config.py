"""Typed YAML configuration loader for the VoC & ABSA pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from voc_absa.base import ConfigError


@dataclass(frozen=True)
class PipelineConfig:
    """Validated runtime configuration resolved relative to the repository root."""

    root_dir: Path
    raw_dir: Path
    processed_dir: Path
    catalog_file: Path
    teencode_file: Path
    ground_truth_file: Path
    schema_sql: Path
    analytics_views_sql: Path
    outputs_dir: Path
    charts_dir: Path
    images_dir: Path
    summary_json: Path
    run_summary_json: Path
    validation_report_json: Path
    runs_csv: Path
    pipeline_log: Path
    base_url: str
    timeout_sec: int
    max_retries: int
    backoff_factor: float
    rate_limit_sec: float
    page_size: int
    max_reviews_per_sku: int
    user_agent: str
    min_char_len: int
    required_columns: tuple[str, ...]
    core_non_null_columns: tuple[str, ...]
    aspects: tuple[str, ...]
    sentiments: tuple[str, ...]
    random_seed: int
    n_splits: int
    macro_f1_gate: float
    tfidf_max_features: int
    budget_max_vnd: int
    midrange_max_vnd: int
    log_level: str

    @staticmethod
    def _require_section(data: dict[str, Any], key: str) -> dict[str, Any]:
        """Extract and validate a required top-level YAML mapping."""
        section = data.get(key)
        if not isinstance(section, dict):
            raise ConfigError(f"Missing or invalid config section: '{key}'.")
        return section

    @staticmethod
    def _require_str(section: dict[str, Any], key: str, section_name: str) -> str:
        """Extract a required non-empty string field."""
        value = section.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"Missing or invalid string '{section_name}.{key}'.")
        return value.strip()

    @classmethod
    def from_yaml(cls, config_path: Path, root_dir: Path | None = None) -> PipelineConfig:
        """Load and validate PipelineConfig from a YAML file.

        Args:
            config_path: Path to the YAML configuration file.
            root_dir: Base directory for resolving relative paths. Defaults to
                config_path's parent directory.

        Returns:
            Validated immutable PipelineConfig instance.

        Raises:
            ConfigError: If the YAML file is missing, unreadable, or invalid.
        """
        cfg_file = Path(config_path)
        if not cfg_file.exists():
            raise ConfigError(f"Config file not found: {cfg_file}")

        base_root = Path(root_dir) if root_dir is not None else cfg_file.resolve().parent
        try:
            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML config {cfg_file}: {exc}") from exc

        if not isinstance(loaded, dict):
            raise ConfigError(f"Expected YAML mapping in {cfg_file}.")

        paths = cls._require_section(loaded, "paths")
        http = cls._require_section(loaded, "http")
        dq = cls._require_section(loaded, "data_quality")
        modeling = cls._require_section(loaded, "modeling")
        analytics = cls._require_section(loaded, "analytics")
        tiers = cls._require_section(analytics, "price_tiers")
        log_cfg = loaded.get("logging", {})
        if not isinstance(log_cfg, dict):
            raise ConfigError("Invalid config section: 'logging'.")

        aspects = loaded.get("aspects")
        sentiments = loaded.get("sentiments")
        if not isinstance(aspects, list) or len(aspects) < 2:
            raise ConfigError("Config 'aspects' must be a list with at least 2 entries.")
        if not isinstance(sentiments, list) or len(sentiments) < 2:
            raise ConfigError("Config 'sentiments' must be a list with at least 2 entries.")

        def _rel(key: str) -> Path:
            return base_root / cls._require_str(paths, key, "paths")

        required_cols = dq.get("required_columns", [])
        core_cols = dq.get("core_non_null_columns", [])
        if not isinstance(required_cols, list) or not required_cols:
            raise ConfigError("Config 'data_quality.required_columns' must be non-empty.")
        if not isinstance(core_cols, list) or not core_cols:
            raise ConfigError("Config 'data_quality.core_non_null_columns' must be non-empty.")

        return cls(
            root_dir=base_root,
            raw_dir=_rel("raw_dir"),
            processed_dir=_rel("processed_dir"),
            catalog_file=_rel("catalog_file"),
            teencode_file=_rel("teencode_file"),
            ground_truth_file=_rel("ground_truth_file"),
            schema_sql=_rel("schema_sql"),
            analytics_views_sql=_rel("analytics_views_sql"),
            outputs_dir=_rel("outputs_dir"),
            charts_dir=_rel("charts_dir"),
            images_dir=_rel("images_dir"),
            summary_json=_rel("summary_json"),
            run_summary_json=_rel("run_summary_json"),
            validation_report_json=_rel("validation_report_json"),
            runs_csv=_rel("runs_csv"),
            pipeline_log=_rel("pipeline_log"),
            base_url=cls._require_str(http, "base_url", "http"),
            timeout_sec=int(http.get("timeout_sec", 15)),
            max_retries=int(http.get("max_retries", 3)),
            backoff_factor=float(http.get("backoff_factor", 1.0)),
            rate_limit_sec=float(http.get("rate_limit_sec", 0.3)),
            page_size=int(http.get("page_size", 20)),
            max_reviews_per_sku=int(http.get("max_reviews_per_sku", 500)),
            user_agent=cls._require_str(http, "user_agent", "http"),
            min_char_len=int(dq.get("min_char_len", 5)),
            required_columns=tuple(str(c) for c in required_cols),
            core_non_null_columns=tuple(str(c) for c in core_cols),
            aspects=tuple(str(a) for a in aspects),
            sentiments=tuple(str(s) for s in sentiments),
            random_seed=int(modeling.get("random_seed", 42)),
            n_splits=int(modeling.get("n_splits", 5)),
            macro_f1_gate=float(modeling.get("macro_f1_gate", 0.80)),
            tfidf_max_features=int(modeling.get("tfidf_max_features", 2500)),
            budget_max_vnd=int(tiers.get("budget_max_vnd", 300000)),
            midrange_max_vnd=int(tiers.get("midrange_max_vnd", 1000000)),
            log_level=str(log_cfg.get("level", "INFO")).upper(),
        )

    def __repr__(self) -> str:
        """Return concise summary representation."""
        return (
            f"PipelineConfig(root={self.root_dir.name!r}, "
            f"aspects={len(self.aspects)}, seed={self.random_seed})"
        )
