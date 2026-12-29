-- Analytical Views: Voice of Customer (VoC) & ABSA Star Schema
-- Anti-Double-Counting Standard: pre-aggregate N-side (fact_review_aspects)
-- before joining back to 1-side (fact_reviews). Never use DISTINCT fan-out fixes.

-- ---------------------------------------------------------------------------
-- 1. vw_dim_date
-- Input Grain     : MIN/MAX(fact_reviews.review_date)
-- Output Grain    : 1 row / calendar_date (full calendar years for BI time intelligence)
-- Scope Filters   : None
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_dim_date AS
WITH bounds AS (
    SELECT
        DATE_TRUNC('year', COALESCE(MIN(fr.review_date), CURRENT_DATE))::DATE AS start_date,
        (
            DATE_TRUNC('year', COALESCE(MAX(fr.review_date), CURRENT_DATE))
            + INTERVAL '1 year'
            - INTERVAL '1 day'
        )::DATE AS end_date,
        DATE_TRUNC('month', COALESCE(MAX(fr.review_date), CURRENT_DATE))::DATE AS latest_month_start,
        MAX(fr.review_date) AS max_observed_date
    FROM fact_reviews AS fr
),
calendar AS (
    SELECT
        gs::DATE AS calendar_date,
        b.latest_month_start,
        b.max_observed_date
    FROM bounds AS b
    CROSS JOIN GENERATE_SERIES(b.start_date, b.end_date, INTERVAL '1 day') AS gs
)
SELECT
    c.calendar_date AS date_key,
    EXTRACT(YEAR FROM c.calendar_date)::INT AS calendar_year,
    EXTRACT(MONTH FROM c.calendar_date)::INT AS calendar_month,
    TO_CHAR(c.calendar_date, 'YYYY-MM') AS year_month,
    TO_CHAR(c.calendar_date, 'Mon YYYY') AS month_label,
    (EXTRACT(YEAR FROM c.calendar_date)::INT * 100
        + EXTRACT(MONTH FROM c.calendar_date)::INT) AS year_month_sort,
    CASE
        WHEN c.calendar_date < c.latest_month_start THEN TRUE
        WHEN c.max_observed_date = (
            DATE_TRUNC('month', c.max_observed_date) + INTERVAL '1 month' - INTERVAL '1 day'
        )::DATE AND c.calendar_date <= c.max_observed_date THEN TRUE
        ELSE FALSE
    END AS is_complete_month
FROM calendar AS c;


-- ---------------------------------------------------------------------------
-- 2. vw_fact_review_aspects
-- Input Grain     : fact_review_aspects (1 row / review_id x aspect_key)
-- Join Cardinality: N:1 -> fact_reviews (key columns only for Dual-Fact Star Schema)
-- Output Grain    : 1 row / (review_id, aspect_key)
-- Scope Filters   : Valid reviews only (inherited from fact_reviews PK FK integrity)
-- Why this view exists: Enables Power BI Dual-Fact Star Schema where both
-- fact_reviews and vw_fact_review_aspects join ONLY to Dim tables (no Fact-to-Fact link).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_fact_review_aspects AS
SELECT
    fra.review_id,
    fr.product_id,
    fr.review_date,
    fra.aspect_key,
    fra.sentiment_label,
    fra.confidence_score,
    CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END AS is_positive,
    CASE WHEN fra.sentiment_label = 'Neutral' THEN 1 ELSE 0 END AS is_neutral,
    CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END AS is_negative
FROM fact_review_aspects AS fra
INNER JOIN fact_reviews AS fr
    ON fra.review_id = fr.review_id;


-- ---------------------------------------------------------------------------
-- 3. vw_aspect_pain_point_summary
-- Input Grain     : fact_reviews (1 row / review_id) x dim_aspects (6 rows)
-- Join Cardinality: 1:N pre-aggregated by (review_id, aspect_key) before averaging ratings
-- Output Grain    : 1 row / aspect_key
-- Scope Filters   : All valid reviews in fact_reviews
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_aspect_pain_point_summary AS
WITH total_reviews AS (
    SELECT COUNT(*)::NUMERIC AS total_valid_reviews
    FROM fact_reviews
),
aspect_flags AS (
    SELECT
        fr.review_id,
        fr.rating,
        da.aspect_key,
        da.aspect_label,
        da.owner_team,
        da.sort_order,
        MAX(CASE WHEN fra.aspect_key IS NOT NULL THEN 1 ELSE 0 END) AS is_mentioned,
        MAX(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END) AS is_positive,
        MAX(CASE WHEN fra.sentiment_label = 'Neutral' THEN 1 ELSE 0 END) AS is_neutral,
        MAX(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END) AS is_negative
    FROM fact_reviews AS fr
    CROSS JOIN dim_aspects AS da
    LEFT JOIN fact_review_aspects AS fra
        ON fr.review_id = fra.review_id
        AND da.aspect_key = fra.aspect_key
    GROUP BY
        fr.review_id,
        fr.rating,
        da.aspect_key,
        da.aspect_label,
        da.owner_team,
        da.sort_order
),
agg AS (
    SELECT
        af.aspect_key,
        af.aspect_label,
        af.owner_team,
        af.sort_order,
        SUM(af.is_mentioned)::INT AS mention_count,
        SUM(af.is_positive)::INT AS positive_count,
        SUM(af.is_neutral)::INT AS neutral_count,
        SUM(af.is_negative)::INT AS negative_review_count,
        AVG(CASE WHEN af.is_negative = 1 THEN af.rating::NUMERIC END) AS avg_rating_negative,
        AVG(CASE WHEN af.is_negative = 0 THEN af.rating::NUMERIC END) AS avg_rating_non_negative
    FROM aspect_flags AS af
    GROUP BY
        af.aspect_key,
        af.aspect_label,
        af.owner_team,
        af.sort_order
)
SELECT
    a.aspect_key,
    a.aspect_label,
    a.owner_team,
    a.mention_count,
    a.positive_count,
    a.neutral_count,
    a.negative_review_count,
    ROUND((a.mention_count::NUMERIC / NULLIF(tr.total_valid_reviews, 0)) * 100.0, 2) AS mention_rate_pct,
    ROUND((a.positive_count::NUMERIC / NULLIF(a.mention_count::NUMERIC, 0)) * 100.0, 2) AS positive_rate_pct,
    ROUND((a.neutral_count::NUMERIC / NULLIF(a.mention_count::NUMERIC, 0)) * 100.0, 2) AS neutral_rate_pct,
    ROUND((a.negative_review_count::NUMERIC / NULLIF(a.mention_count::NUMERIC, 0)) * 100.0, 2) AS negative_rate_pct,
    ROUND(
        ((a.positive_count - a.negative_review_count)::NUMERIC
            / NULLIF(a.mention_count::NUMERIC, 0)) * 100.0,
        2
    ) AS nss,
    ROUND(COALESCE(a.avg_rating_negative, 0), 2) AS avg_rating_with_complaint,
    ROUND(COALESCE(a.avg_rating_non_negative, 0), 2) AS avg_rating_without_complaint,
    ROUND(
        COALESCE(a.avg_rating_negative - a.avg_rating_non_negative, 0),
        2
    ) AS rating_gap
FROM agg AS a
CROSS JOIN total_reviews AS tr
ORDER BY a.sort_order;


-- ---------------------------------------------------------------------------
-- 4. vw_brand_aspect_nss
-- Input Grain     : fact_review_aspects (1 row / review_id x aspect_key)
-- Join Cardinality: N:1 -> fact_reviews -> dim_products
-- Output Grain    : 1 row / (brand, aspect_key)
-- Scope Filters   : All valid reviews with aspect labels
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_brand_aspect_nss AS
SELECT
    dp.brand,
    fra.aspect_key,
    COUNT(*)::INT AS mention_count,
    SUM(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END)::INT AS positive_count,
    SUM(CASE WHEN fra.sentiment_label = 'Neutral' THEN 1 ELSE 0 END)::INT AS neutral_count,
    SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END)::INT AS negative_count,
    ROUND(
        (SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END)::NUMERIC
            / NULLIF(COUNT(*)::NUMERIC, 0)) * 100.0,
        2
    ) AS negative_rate_pct,
    ROUND(
        ((SUM(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END)
          - SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END))::NUMERIC
            / NULLIF(COUNT(*)::NUMERIC, 0)) * 100.0,
        2
    ) AS nss
FROM fact_review_aspects AS fra
INNER JOIN fact_reviews AS fr
    ON fra.review_id = fr.review_id
INNER JOIN dim_products AS dp
    ON fr.product_id = dp.product_id
GROUP BY dp.brand, fra.aspect_key;


-- ---------------------------------------------------------------------------
-- 5. vw_monthly_aspect_trends
-- Input Grain     : fact_review_aspects (1 row / review_id x aspect_key)
-- Join Cardinality: N:1 -> fact_reviews -> vw_dim_date
-- Output Grain    : 1 row / (year_month, aspect_key)
-- Scope Filters   : Boundary partial month explicitly marked is_complete_month = FALSE
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_monthly_aspect_trends AS
SELECT
    dd.year_month,
    dd.is_complete_month,
    fra.aspect_key,
    COUNT(*)::INT AS mention_count,
    SUM(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END)::INT AS positive_count,
    SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END)::INT AS negative_count,
    ROUND(
        (SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END)::NUMERIC
            / NULLIF(COUNT(*)::NUMERIC, 0)) * 100.0,
        2
    ) AS negative_rate_pct,
    ROUND(
        ((SUM(CASE WHEN fra.sentiment_label = 'Positive' THEN 1 ELSE 0 END)
          - SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END))::NUMERIC
            / NULLIF(COUNT(*)::NUMERIC, 0)) * 100.0,
        2
    ) AS nss
FROM fact_review_aspects AS fra
INNER JOIN fact_reviews AS fr
    ON fra.review_id = fr.review_id
INNER JOIN vw_dim_date AS dd
    ON fr.review_date = dd.date_key
GROUP BY
    dd.year_month,
    dd.is_complete_month,
    fra.aspect_key;


-- ---------------------------------------------------------------------------
-- 6. vw_rating_sentiment_mismatch
-- Input Grain     : fact_reviews (1 row / review_id)
-- Join Cardinality: Pre-aggregate fact_review_aspects by review_id before LEFT JOIN
-- Output Grain    : 1 row / review_id (with high_rating_hidden_complaint flag)
-- Scope Filters   : High ratings (4-5 stars) containing >= 1 Negative aspect
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_rating_sentiment_mismatch AS
WITH review_sentiment_rollup AS (
    SELECT
        fra.review_id,
        COUNT(*)::INT AS aspect_count,
        SUM(CASE WHEN fra.sentiment_label = 'Negative' THEN 1 ELSE 0 END)::INT AS negative_aspect_count,
        STRING_AGG(
            CASE WHEN fra.sentiment_label = 'Negative' THEN fra.aspect_key END,
            ', '
            ORDER BY fra.aspect_key
        ) AS negative_aspects
    FROM fact_review_aspects AS fra
    GROUP BY fra.review_id
)
SELECT
    fr.review_id,
    fr.product_id,
    dp.brand,
    fr.review_date,
    fr.rating,
    rsr.aspect_count,
    rsr.negative_aspect_count,
    COALESCE(rsr.negative_aspects, '') AS negative_aspects,
    CASE
        WHEN fr.rating >= 4 AND COALESCE(rsr.negative_aspect_count, 0) > 0 THEN TRUE
        ELSE FALSE
    END AS is_hidden_complaint,
    fr.content_clean
FROM fact_reviews AS fr
INNER JOIN dim_products AS dp
    ON fr.product_id = dp.product_id
LEFT JOIN review_sentiment_rollup AS rsr
    ON fr.review_id = rsr.review_id;
