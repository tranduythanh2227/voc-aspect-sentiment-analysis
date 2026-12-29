"""Offline tests for ABSA clause splitting, labeling, and zero-leakage CV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc_absa.labeler import (
    ABSAEvaluator,
    BaselineRuleLabeler,
    HybridABSALabeler,
    split_vietnamese_clauses,
)

ASPECTS = (
    "Product_Quality",
    "Delivery_Shipping",
    "Packaging",
    "Price_Value",
    "Customer_Service",
    "Other",
)
SENTIMENTS = ("Positive", "Neutral", "Negative")


def _synthetic_gt_df() -> pd.DataFrame:
    rows = [
        ("r1", "sản phẩm dùng rất tốt", "Product_Quality", "Positive"),
        ("r1", "sản phẩm dùng rất tốt nhưng giao hàng quá chậm", "Delivery_Shipping", "Negative"),
        ("r2", "đóng gói cẩn thận, hộp nguyên seal", "Packaging", "Positive"),
        ("r3", "hộp móp rách, đóng gói sơ sài", "Packaging", "Negative"),
        ("r4", "giá rẻ hợp lý đáng tiền", "Price_Value", "Positive"),
        ("r5", "giá quá đắt không đáng tiền", "Price_Value", "Negative"),
        ("r6", "tai nghe bị rè lỗi không nghe được", "Product_Quality", "Negative"),
        ("r7", "nhân viên chăm sóc khách hàng hỗ trợ nhiệt tình", "Customer_Service", "Positive"),
        ("r8", "giao hàng siêu nhanh đúng hẹn", "Delivery_Shipping", "Positive"),
        ("r9", "bảo hành không trả lời nhắn tin", "Customer_Service", "Negative"),
        ("r10", "sản phẩm bình thường tạm ổn", "Product_Quality", "Neutral"),
        ("r11", "mới nhận hàng chưa dùng thử", "Other", "Neutral"),
        ("r12", "mua lần hai rất thích", "Other", "Positive"),
        ("r13", "hàng tạm được bình thường", "Other", "Neutral"),
        ("r14", "giao hàng trễ hẹn quá lâu", "Delivery_Shipping", "Negative"),
        ("r15", "chất lượng kém không bền", "Product_Quality", "Negative"),
        ("r16", "đóng gói tạm ổn bình thường", "Packaging", "Neutral"),
        ("r17", "giá bình thường chấp nhận được", "Price_Value", "Neutral"),
        ("r18", "tư vấn nhanh gọn lịch sự", "Customer_Service", "Positive"),
    ]
    return pd.DataFrame(
        rows, columns=["review_id", "content_clean", "aspect_key", "sentiment_label"]
    )


def test_split_vietnamese_clauses_handles_contrast() -> None:
    clauses = split_vietnamese_clauses("sản phẩm tốt nhưng giao hàng quá chậm")
    assert len(clauses) == 2
    assert "sản phẩm tốt" in clauses[0]
    assert "giao hàng quá chậm" in clauses[1]


def test_baseline_rule_multi_aspect_and_negation() -> None:
    labeler = BaselineRuleLabeler(aspects=ASPECTS, sentiments=SENTIMENTS)
    text = "chuột dùng rất mượt nhưng giao hàng chậm và đóng gói sơ sài"
    aspects = labeler.detect_aspects(text)
    assert "Product_Quality" in aspects
    assert "Delivery_Shipping" in aspects
    assert "Packaging" in aspects

    assert labeler.predict_aspect_sentiment(text, "Product_Quality")[0] == "Positive"
    assert labeler.predict_aspect_sentiment(text, "Delivery_Shipping")[0] == "Negative"
    assert labeler.predict_aspect_sentiment(text, "Packaging")[0] == "Negative"


def test_evaluator_zero_leakage_group_cv(tmp_path: Path) -> None:
    gt = _synthetic_gt_df()
    evaluator = ABSAEvaluator(
        aspects=ASPECTS,
        sentiments=SENTIMENTS,
        n_splits=3,
        macro_f1_gate=0.40,
        random_seed=42,
    )
    report = evaluator.evaluate_all(
        gt_df=gt,
        validation_report_path=tmp_path / "validation_report.json",
        runs_csv_path=tmp_path / "runs.csv",
    )
    assert report["leakage_check"].startswith("PASS")
    assert set(report["models"].keys()) == {
        "baseline_rule",
        "tfidf_linear",
        "hybrid_rule_tfidf",
    }
    assert (tmp_path / "runs.csv").exists()


def test_hybrid_labeler_outputs_unique_aspect_pairs() -> None:
    gt = _synthetic_gt_df()
    model = HybridABSALabeler(aspects=ASPECTS, sentiments=SENTIMENTS, random_seed=42)
    model.fit(gt)
    reviews = pd.DataFrame(
        [
            {"review_id": "x1", "content_clean": "sản phẩm tốt nhưng hộp móp"},
            {"review_id": "x2", "content_clean": "rất thích mua lần hai"},
        ]
    )
    preds = model.predict(reviews)
    assert not preds.duplicated(subset=["review_id", "aspect_key"]).any()
    assert set(preds["review_id"]) == {"x1", "x2"}
