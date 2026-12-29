-- Cross-Layer Reconciliation Checks: Voice of Customer (VoC) & ABSA
-- Expected variance across every check: 0 rows / 0.00 delta.

-- Check 1: Grain uniqueness on fact_reviews (must return 0 rows)
SELECT
    fr.review_id,
    COUNT(*) AS dup_count
FROM fact_reviews AS fr
GROUP BY fr.review_id
HAVING COUNT(*) > 1;

-- Check 2: Grain uniqueness on fact_review_aspects (must return 0 rows)
SELECT
    fra.review_id,
    fra.aspect_key,
    COUNT(*) AS dup_count
FROM fact_review_aspects AS fra
GROUP BY fra.review_id, fra.aspect_key
HAVING COUNT(*) > 1;

-- Check 3: Orphan FK check across Dual-Fact tables (all counts must equal 0)
SELECT
    (SELECT COUNT(*)
     FROM fact_reviews AS fr
     LEFT JOIN dim_products AS dp ON fr.product_id = dp.product_id
     WHERE dp.product_id IS NULL) AS orphan_review_products,
    (SELECT COUNT(*)
     FROM fact_review_aspects AS fra
     LEFT JOIN fact_reviews AS fr ON fra.review_id = fr.review_id
     WHERE fr.review_id IS NULL) AS orphan_aspect_reviews,
    (SELECT COUNT(*)
     FROM fact_reviews AS fr
     LEFT JOIN fact_review_aspects AS fra ON fr.review_id = fra.review_id
     WHERE fra.review_id IS NULL) AS reviews_without_aspects;

-- Check 4: Zero-variance reconciliation between base fact tables and analytical views
WITH base_review_totals AS (
    SELECT
        COUNT(*)::NUMERIC AS review_count,
        ROUND(AVG(fr.rating::NUMERIC), 2) AS avg_rating
    FROM fact_reviews AS fr
),
mismatch_view_totals AS (
    SELECT
        COUNT(*)::NUMERIC AS review_count,
        ROUND(AVG(vm.rating::NUMERIC), 2) AS avg_rating
    FROM vw_rating_sentiment_mismatch AS vm
),
base_aspect_totals AS (
    SELECT COUNT(*)::NUMERIC AS aspect_mention_total
    FROM fact_review_aspects
),
summary_view_totals AS (
    SELECT COALESCE(SUM(vp.mention_count), 0)::NUMERIC AS aspect_mention_total
    FROM vw_aspect_pain_point_summary AS vp
)
SELECT
    (br.review_count - mv.review_count) AS review_count_delta,
    (br.avg_rating - mv.avg_rating) AS avg_rating_delta,
    (ba.aspect_mention_total - sv.aspect_mention_total) AS aspect_mention_delta
FROM base_review_totals AS br
CROSS JOIN mismatch_view_totals AS mv
CROSS JOIN base_aspect_totals AS ba
CROSS JOIN summary_view_totals AS sv;
