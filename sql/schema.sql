-- PostgreSQL Schema: Voice of Customer (VoC) & Aspect-Based Sentiment Analysis
-- Input / Storage Layer (Idempotent DDL)
-- Grain Contracts:
--   dim_products        : 1 row / product_id
--   dim_aspects         : 1 row / aspect_key (6 fixed taxonomy rows)
--   fact_reviews        : 1 row / review_id (authoritative source for rating & review counts)
--   fact_review_aspects : 1 row / (review_id, aspect_key) (1:N child of fact_reviews)
--   etl_run_logs        : 1 row / pipeline execution run

CREATE TABLE IF NOT EXISTS dim_products (
    product_id   VARCHAR(32) PRIMARY KEY,
    product_name VARCHAR(500) NOT NULL,
    brand        VARCHAR(100) NOT NULL,
    category     VARCHAR(120) NOT NULL,
    sub_category VARCHAR(120) NOT NULL,
    price_vnd    NUMERIC(14, 2) NOT NULL CHECK (price_vnd >= 0),
    price_tier   VARCHAR(32) NOT NULL CHECK (price_tier IN ('Budget', 'Mid-range', 'Flagship')),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dim_aspects (
    aspect_key   VARCHAR(40) PRIMARY KEY,
    aspect_label VARCHAR(80) NOT NULL,
    owner_team   VARCHAR(60) NOT NULL,
    description  TEXT NOT NULL,
    sort_order   SMALLINT NOT NULL
);

INSERT INTO dim_aspects (aspect_key, aspect_label, owner_team, description, sort_order)
VALUES
    ('Product_Quality', 'Product Quality', 'Product', 'Build quality, durability, battery, sound, accuracy, authenticity', 1),
    ('Delivery_Shipping', 'Delivery & Shipping', 'Operations', 'Delivery speed, courier handling, delays, shipment tracking', 2),
    ('Packaging', 'Packaging', 'Operations', 'Box condition, protective wrap, seal integrity, missing accessories', 3),
    ('Price_Value', 'Price & Value', 'Commercial', 'Price competitiveness, discounts, perceived value for money', 4),
    ('Customer_Service', 'Customer Service', 'CSKH', 'Seller/platform response speed, warranty, return and refund support', 5),
    ('Other', 'Other / General', 'General', 'Generic praise or remarks without a specific operational aspect', 6)
ON CONFLICT (aspect_key) DO UPDATE SET
    aspect_label = EXCLUDED.aspect_label,
    owner_team   = EXCLUDED.owner_team,
    description  = EXCLUDED.description,
    sort_order   = EXCLUDED.sort_order;

CREATE TABLE IF NOT EXISTS fact_reviews (
    review_id     VARCHAR(32) PRIMARY KEY,
    product_id    VARCHAR(32) NOT NULL REFERENCES dim_products (product_id),
    rating        SMALLINT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    title         TEXT NOT NULL DEFAULT '',
    content       TEXT NOT NULL,
    content_clean TEXT NOT NULL,
    char_len      INTEGER NOT NULL CHECK (char_len >= 0),
    review_date   DATE NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL,
    thank_count   INTEGER NOT NULL DEFAULT 0 CHECK (thank_count >= 0),
    is_purchased  BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS fact_review_aspects (
    review_id        VARCHAR(32) NOT NULL REFERENCES fact_reviews (review_id) ON DELETE CASCADE,
    aspect_key       VARCHAR(40) NOT NULL REFERENCES dim_aspects (aspect_key),
    sentiment_label  VARCHAR(16) NOT NULL CHECK (sentiment_label IN ('Positive', 'Neutral', 'Negative')),
    confidence_score NUMERIC(5, 4) NOT NULL CHECK (confidence_score >= 0 AND confidence_score <= 1),
    PRIMARY KEY (review_id, aspect_key)
);

CREATE TABLE IF NOT EXISTS etl_run_logs (
    run_id                BIGSERIAL PRIMARY KEY,
    snapshot_date         DATE NOT NULL,
    raw_rows              INTEGER NOT NULL CHECK (raw_rows >= 0),
    valid_rows            INTEGER NOT NULL CHECK (valid_rows >= 0),
    dropped_rows          INTEGER NOT NULL CHECK (dropped_rows >= 0),
    aspect_rows           INTEGER NOT NULL CHECK (aspect_rows >= 0),
    valid_review_rate_pct NUMERIC(5, 2) NOT NULL CHECK (valid_review_rate_pct BETWEEN 0 AND 100),
    duration_sec          NUMERIC(10, 2) NOT NULL CHECK (duration_sec >= 0),
    status                VARCHAR(20) NOT NULL,
    executed_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fact_reviews_product_date
    ON fact_reviews (product_id, review_date);

CREATE INDEX IF NOT EXISTS idx_fact_reviews_rating
    ON fact_reviews (rating);

CREATE INDEX IF NOT EXISTS idx_fact_review_aspects_aspect_sentiment
    ON fact_review_aspects (aspect_key, sentiment_label);

CREATE INDEX IF NOT EXISTS idx_dim_products_brand_tier
    ON dim_products (brand, price_tier);
