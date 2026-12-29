"""End-to-end offline CLI pipeline test using lightweight fixtures."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

import run as cli_run

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_offline_e2e_pipeline_cli(tmp_path: Path) -> None:
    # Copy fixture workspace into isolated temp directory
    raw_dir = tmp_path / "data" / "raw" / "2026-12-01"
    ext_dir = tmp_path / "data" / "external"
    raw_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)
    shutil.copy2(FIXTURES_DIR / "raw" / "2026-12-01" / "tiki_reviews_1001.json", raw_dir)
    shutil.copy2(FIXTURES_DIR / "raw" / "2026-12-01" / "tiki_reviews_1002.json", raw_dir)
    shutil.copy2(FIXTURES_DIR / "catalog_fixture.csv", ext_dir / "product_catalog.csv")
    shutil.copy2(FIXTURES_DIR / "teencode_fixture.json", ext_dir / "teencode_dict.json")

    gt_rows = [
        ("1", "1001", 5, "sản phẩm dùng rất tốt", "Product_Quality", "Positive"),
        ("1", "1001", 5, "giao hàng hơi chậm", "Delivery_Shipping", "Negative"),
        ("2", "1001", 2, "hộp móp rách đóng gói sơ sài", "Packaging", "Negative"),
        ("5", "1001", 4, "giá hợp lý đáng tiền", "Price_Value", "Positive"),
        ("5", "1001", 4, "giao hàng nhanh", "Delivery_Shipping", "Positive"),
        ("6", "1002", 1, "tai nghe bị rè lỗi", "Product_Quality", "Negative"),
        ("6", "1002", 1, "bảo hành không trả lời", "Customer_Service", "Negative"),
        ("7", "1002", 3, "âm thanh bình thường", "Product_Quality", "Neutral"),
        ("8", "1002", 5, "rất thích mua lần hai", "Other", "Positive"),
        ("9", "1002", 3, "đóng gói bình thường", "Packaging", "Neutral"),
        ("10", "1002", 3, "giá bình thường tạm ổn", "Price_Value", "Neutral"),
        ("11", "1001", 2, "chăm sóc khách hàng kém", "Customer_Service", "Negative"),
        ("12", "1001", 4, "đóng gói kỹ càng cẩn thận", "Packaging", "Positive"),
        ("13", "1002", 4, "nhân viên hỗ trợ nhiệt tình", "Customer_Service", "Positive"),
        ("14", "1001", 2, "giá hơi đắt không đáng", "Price_Value", "Negative"),
        ("15", "1002", 3, "giao hàng tạm ổn bình thường", "Delivery_Shipping", "Neutral"),
        ("16", "1001", 3, "mới nhận hàng chưa dùng", "Other", "Neutral"),
    ]
    pd.DataFrame(
        gt_rows,
        columns=["review_id", "product_id", "rating", "content_clean", "aspect_key", "sentiment_label"],
    ).to_csv(ext_dir / "ground_truth_sample.csv", index=False)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """paths:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  catalog_file: "data/external/product_catalog.csv"
  teencode_file: "data/external/teencode_dict.json"
  ground_truth_file: "data/external/ground_truth_sample.csv"
  schema_sql: "sql/schema.sql"
  analytics_views_sql: "sql/analytics_views.sql"
  outputs_dir: "outputs"
  charts_dir: "outputs/charts"
  images_dir: "images"
  summary_json: "outputs/summary.json"
  run_summary_json: "outputs/run_summary.json"
  validation_report_json: "outputs/validation_report.json"
  runs_csv: "outputs/runs.csv"
  pipeline_log: "outputs/pipeline.log"
http:
  base_url: "https://example.test/reviews"
  user_agent: "pytest"
data_quality:
  min_char_len: 5
  required_columns: ["review_id", "product_id", "rating", "content", "created_at"]
  core_non_null_columns: ["review_id", "product_id", "rating", "created_at"]
aspects: ["Product_Quality", "Delivery_Shipping", "Packaging", "Price_Value", "Customer_Service", "Other"]
sentiments: ["Positive", "Neutral", "Negative"]
modeling:
  random_seed: 42
  n_splits: 3
  macro_f1_gate: 0.40
  tfidf_max_features: 500
analytics:
  price_tiers:
    budget_max_vnd: 300000
    midrange_max_vnd: 1000000
""",
        encoding="utf-8",
    )

    # Patch PROJECT_ROOT so CLI resolves relative paths inside tmp_path
    orig_root = cli_run.PROJECT_ROOT
    cli_run.PROJECT_ROOT = tmp_path
    try:
        exit_code = cli_run.main(
            ["--stage", "all", "--config", str(cfg_path), "--from-raw", "all", "--skip-db"]
        )
    finally:
        cli_run.PROJECT_ROOT = orig_root

    assert exit_code == 0
    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text(encoding="utf-8"))
    assert summary["anchor_metrics"]["raw_reviews"] == 9
    assert summary["anchor_metrics"]["valid_reviews"] == 6
    assert (tmp_path / "outputs" / "run_summary.json").exists()
    assert len(list((tmp_path / "images").glob("*.png"))) == 5
