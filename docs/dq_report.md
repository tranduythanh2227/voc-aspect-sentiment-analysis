# Data Quality, Preprocessing & Reconciliation Report

## 1. Sequential Cleaning & Spam Waterfall

| Step | Rule Applied | Rows Removed | % of Raw | Remaining |
| :--- | :--- | ---: | ---: | ---: |
| **0. Raw Snapshot** | Immutable Tiki API v2 JSON (`20` SKUs, cap `500`/SKU) | — | 100.00% | **9,151** |
| **1. Deduplicate** | Deterministic keep-first on `review_id` | 0 | 0.00% | 9,151 |
| **2. Meta Integrity** | Non-null keys, `rating ∈ [1..5]`, valid UTC `created_at` | 0 | 0.00% | 9,151 |
| **3. Empty / Short** | `content` body has `< 5` alphanumeric/Vietnamese chars | **-4,857** | **53.08%** | 4,294 |
| **4. Spam / Coin-Farm** | Regex filter (*"nhận xu"*, *"minh họa"*, *"cho đủ chữ"*, repeats) | **-32** | **0.35%** | **4,262** |
| **5. Catalog Enrich** | `pd.merge(..., validate="many_to_one")` (`0` orphans) | 0 | 0.00% | **4,262** |

- **Valid Review Rate:** **`46.57%`** (`4,262 / 9,151`)
- **Text Normalized (Unicode NFC + lowercase + teencode):** **`2,040`** reviews (`47.86%` of valid reviews)

## 2. Key Data Quality Findings & Traps Handled
- **Tiki Auto-Generated Title Trap:**
  - *Symptom:* `4,857` reviews had populated `title` strings (e.g., *"Cực kì hài lòng"*) alongside completely empty `content` bodies.
  - *Risk:* Filtering on `title + content` would flood ABSA models with platform boilerplate instead of genuine customer text.
  - *Fix:* `ReviewCleaner` inspects **exclusively `content`**, preserving `title` strictly as metadata.
- **Unnormalized Vietnamese Teencode & Abbreviations:**
  - *Symptom:* Informal tokens (`ko`, `k`, `sp`, `dc/đc`, `ship`, `okela`, `dg`, `bh`, `auth`, `fake`, `cskh`).
  - *Fix:* Boundary-safe compiled regex expands `data/external/teencode_dict.json` without corrupting substrings inside normal words.
- **Minor Teencode Edge Case Noted:** Mapping `"cung": "cũng"` occasionally converts `"cung cấp"` → `"cũng cấp"` (observed in `< 5` reviews). Documented transparently; left unedited on current Ground Truth snapshot to preserve exact string consistency between `reviews_clean.csv` and `ground_truth_sample.csv`.
- **Two-Word Repetition Spam:** Single-word repetition (`>= 5x`) is caught by regex; multi-word praise loops (e.g., `"tuyệt vời tuyệt vời..."`) survive as `Other: Positive`.

## 3. Known Dataset & Modeling Limitations
- **Sampling Bias:** 20 best-selling hardware SKUs on Tiki capped at `500` reviews each (`sort=score|desc`), favoring higher-rated, longer-tenured listings over newly launched or delisted items.
- **Small Minority Class (`Other`):** Only `8 / 180` Ground Truth reviews fell into `Other` (generic comments with no specific operational aspect), yielding `Other` detection `F1 = 0.375` while all 5 actionable aspects achieved `F1 = 0.885–0.943`.
- **Temporal Sparsity:** Review dates span `2017-12-15` to `2026-12-29` with declining recent-year review volume per SKU; boundary partial month `2026-12` is flagged `is_complete_month = FALSE` and excluded from active monthly trends.

## 4. Cross-Layer Reconciliation Evidence (`0.00` Variance)

Verified live on **PostgreSQL 18 (`voc_absa`)** after **2 consecutive `run.py --stage load --from-raw all` runs** (idempotent counts: `dim_products=20`, `dim_aspects=6`, `fact_reviews=4,262`, `fact_review_aspects=7,014`, `etl_run_logs=1 -> 2` both `SUCCESS`) using `sql/reconciliation_check.sql` and cross-checked against `outputs/summary.json`:

| Check | Live PostgreSQL Value | Python `summary.json` | Delta |
| :--- | ---: | ---: | ---: |
| Duplicate `review_id` (`fact_reviews`) | 0 | 0 | **0** |
| Duplicate `(review_id, aspect_key)` | 0 | 0 | **0** |
| Orphan `product_id` / reviews w/o aspects | 0 / 0 | 0 / 0 | **0** |
| Total Valid Reviews | 4,262 | 4,262 | **0** |
| Avg Star Rating | 4.41 | 4.41 | **0.00** |
| Total Aspect Mentions | 7,014 | 7,014 | **0** |
| Hidden Complaints (4–5★) | 568 | 568 | **0** |
| `Customer_Service` NSS / Rating Gap | +2.46 / -2.32 | +2.46 / -2.32 | **0.00** |
| `Product_Quality` NSS / Rating Gap | +52.85 / -1.54 | +52.85 / -1.54 | **0.00** |
| `Delivery_Shipping` NSS / Rating Gap | +65.84 / -1.20 | +65.84 / -1.20 | **0.00** |
| `Packaging` NSS / Rating Gap | +51.60 / -0.69 | +51.60 / -0.69 | **0.00** |
| `Price_Value` NSS / Rating Gap | +77.00 / -0.61 | +77.00 / -0.61 | **0.00** |
| `Other` NSS / Rating Gap | +39.43 / -0.86 | +39.43 / -0.86 | **0.00** |

> *Live views verified:* `vw_dim_date` (`3,652` rows), `vw_fact_review_aspects` (`7,014` rows), `vw_aspect_pain_point_summary` (`6` rows), `vw_brand_aspect_nss` (`54` rows), `vw_monthly_aspect_trends` (`524` rows), `vw_rating_sentiment_mismatch` (`4,262` rows).
> *Power BI Desktop live Refresh verified (`0.00` variance vs PostgreSQL & Python):* `Total Valid Reviews = 4,262`, `Avg Star Rating = 4.41`, `Negative Review Rate = 24.96%`, `4–5★ Hidden Complaints = 568`, `Top Pain Point = Product Quality`. Screenshots and full PDF exported to `powerbi/screenshots/`.
