# KPI Dictionary & Anti-Double-Counting Specification

All metrics are implemented identically across **Python (`src/voc_absa/analyzer.py`)**, **PostgreSQL (`sql/analytics_views.sql`)**, and **Power BI DAX (`powerbi/measures.dax`)**.

## 1. Global Scope & Grain Contracts

| Table / View | Primary Key (Grain) | Role |
| :--- | :--- | :--- |
| `dim_products` | `product_id` | 20 SKUs across 9 brands, 4 sub-categories, 2 price tiers |
| `dim_aspects` | `aspect_key` | 6 fixed aspects (`Product_Quality`, `Delivery_Shipping`, `Packaging`, `Price_Value`, `Customer_Service`, `Other`) |
| `dim_date` / `vw_dim_date` | `Date` / `date_key` | Calendar date with `IsCompleteMonth` boundary flag |
| `fact_reviews` | `review_id` | Single source of truth for review volume, avg rating, and hidden complaints |
| `fact_review_aspects` | `(review_id, aspect_key)` | `1:N` aspect-level sentiment labels (`Positive`, `Neutral`, `Negative`) |
| `vw_fact_review_aspects` | `(review_id, aspect_key)` | Enriched key view enabling Dual-Fact Star Schema (zero Fact-to-Fact links) |

- **Date Basis:** UTC `DATE` extracted from Tiki epoch `created_at`.
- **Complete Period:** Partial boundary month (`2026-12`) flagged `is_complete_month = FALSE`.
- **Ratio-of-Sums Rule:** Every percentage divides aggregated counts (`SUM / NULLIF(SUM, 0)` or `DIVIDE(..., ..., 0)`), never averaging row-level ratios.

## 2. Core KPI Formulas (1:1 Parity)

| KPI | Grain | SQL Logic (`analytics_views.sql`) | DAX Measure (`measures.dax`) |
| :--- | :--- | :--- | :--- |
| **Valid Review Rate (%)** | Run / Cohort | `valid_rows / NULLIF(raw_rows, 0) * 100` | Logged in `etl_run_logs` & `summary.json` |
| **Total Valid Reviews** | `fact_reviews` | `COUNT(*)` | `COALESCE(COUNTROWS(fact_reviews), 0)` |
| **Avg Rating** | `fact_reviews` | `AVG(rating::NUMERIC)` | `COALESCE(AVERAGE(fact_reviews[rating]), 0)` |
| **Aspect Mention Rate (%)** | `aspect_key` | `mention_count / NULLIF(total_valid_reviews, 0) * 100` | `DIVIDE(DISTINCTCOUNT(vw_fra[review_id]), CALCULATE(COUNTROWS(fact_reviews), ALL(dim_aspects)), 0)` |
| **Aspect Negative Rate (%)** | `aspect_key` | `negative_count / NULLIF(mention_count, 0) * 100` | `DIVIDE([Negative Aspect Mentions], [Total Aspect Mentions], 0)` |
| **Net Sentiment Score (NSS)** | `aspect_key` | `(pos_cnt - neg_cnt) / NULLIF(mention_count, 0) * 100` | `([Aspect Positive Rate (%)] - [Aspect Negative Rate (%)]) * 100` |
| **Rating Gap (Impact)** | `fact_reviews` | `AVG(rating WHERE is_neg=1) - AVG(rating WHERE is_neg=0)` after pre-agg CTE | `[Avg Rating (With Complaint)] - [Avg Rating (No Complaint)]` via `TREATAS` |
| **Hidden Complaint Count** | `fact_reviews` | `rating >= 4 AND negative_aspect_count > 0` | `CALCULATE(COUNTROWS(fact_reviews), rating >= 4, TREATAS(NegIds, review_id))` |

## 3. Anti-Double-Counting Pattern
Joining `fact_reviews (1)` directly to `fact_review_aspects (N)` inflates review counts and over-weights multi-aspect reviews (`avg = 1.65` aspects/review).
- **SQL:** Pre-aggregate `fact_review_aspects` inside a CTE (`GROUP BY review_id` or `(review_id, aspect_key)`) before joining back to `fact_reviews`.
- **Power BI:** Keep **both** `fact_reviews` and `vw_fact_review_aspects` linked **Many-to-One (`*:1`), Single Direction** solely to shared dimensions (`dim_products`, `dim_date`, `dim_aspects`), propagating `review_id` filters explicitly via `TREATAS(VALUES(...), ...)`.
