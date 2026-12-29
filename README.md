# Voice of Customer (VoC) & Aspect-Based Sentiment Analysis (ABSA)

An end-to-end Vietnamese e-commerce NLP & analytics pipeline collecting **9,151 raw reviews** across **20 Digital Electronics & Accessories SKUs (9 brands)** from the Tiki Public Reviews API, filtering spam/coin-farming down to **4,262 valid reviews**, running a **zero-leakage 5-fold CV Hybrid ABSA model (`86.84%` Accuracy, `84.73%` Sentiment Macro F1)**, loading a **PostgreSQL Dual-Fact Star Schema**, and feeding a 2-page **Power BI `.pbip` Monitor** with five `300 dpi` analytical charts.

**Tech Stack:** `Python 3.13 (OOP, scikit-learn, pandas, SQLAlchemy, matplotlib, pytest, ruff)` · `PostgreSQL` · `Power BI (.pbip / TMDL / PBIR)` · `GitHub Actions CI`

**Deep Technical Docs:** [Analytical Report](docs/report.md) · [KPI Dictionary](docs/kpi_dictionary.md) · [Data Quality & Reconciliation Report](docs/dq_report.md)

---

## 1. Architecture & Anchor Metrics

```mermaid
flowchart LR
    API["Tiki Public Reviews API v2"] -->|"HTTP Retry + Rate Limit"| RAW["data/raw/YYYY-MM-DD/ (Read-Only JSON)"]
    RAW -->|"RawSnapshotLoader (Offline)"| CLN["ReviewCleaner (Spam & Teencode Waterfall)"]
    CLN -->|"4,262 Valid Reviews"| ABSA["HybridABSALabeler (TF-IDF + Linguistic Stack)"]
    GT["180-Review Ground Truth (304 Pairs)"] -->|"5-Fold StratifiedGroupKFold"| VAL["validation_report.json (Macro F1 = 84.73%)"]
    ABSA --> FR["fact_reviews (1 row / review_id)"]
    ABSA --> FRA["fact_review_aspects (1 row / review x aspect)"]
    FR --> PG["PostgreSQL Dual-Fact Star Schema"]
    FRA --> PG
    PG --> PBI["Power BI PBIP Monitor (2 Pages, 20 DAX)"]
    FR --> ANL["VoCAnalyzer + 300-dpi Charts"]
    FRA --> ANL
```

| Metric | Scope / Grain | Verified Value |
| :--- | :--- | ---: |
| Raw / Valid Reviews | 20 SKUs, 9 brands (`2017-12-15` to `2026-12-29`) | **9,151** / **4,262** (`46.57%`) |
| Total Aspect Mentions | `fact_review_aspects` (`review_id × aspect_key`) | **7,014** (`1.65` / review) |
| Overall Avg Star Rating | `fact_reviews` (zero `1:N` fan-out) | **4.41 ★** |
| Reviews w/ Negative Aspect | Distinct `review_id` (`>= 1` Negative) | **1,064** (`24.96%`) |
| 4–5★ Hidden Complaints | High ratings containing `>= 1` Negative aspect | **568** (`15.71%` of 4–5★) |
| Top Volume Pain Point | Non-`Other` aspect w/ most negative reviews | **`Product_Quality`** (`727`, `21.03%`) |
| Worst Star Rating Gap | Review-grain gap (`Neg Avg − Non-Neg Avg`) | **`Customer_Service`** (**`-2.32 ★`**) |

## 2. Ground Truth ABSA Validation (Zero Data Leakage)

Evaluated strictly on **180 hand-annotated Tiki reviews (`304` aspect pairs)** using **5-fold `StratifiedGroupKFold` grouped by `review_id`** (text-only features; `rating` excluded; disjoint `review_id` asserted every fold):

| Run | Model | Accuracy | Sentiment Macro F1 | Aspect Micro F1 | Aspect Macro F1 | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `r00` | `hybrid_prob_fusion_v1` *(OR-fusion + warranty bug)* | 76.97% | 66.42% | 86.94% | 70.22% | REVERT |
| `r01` | `baseline_rule` *(Vietnamese lexicon + inquiry rule)* | 82.24% | 76.97% | 88.75% | **82.93%** | BENCHMARK |
| `r02` | `tfidf_linear` *(Word+Char TF-IDF + LogisticReg)* | 75.00% | 72.22% | 84.94% | 65.09% | BENCHMARK |
| `r03` | **`hybrid_rule_tfidf` *(Feature-level TF-IDF + linguistic)*** | **86.84%** | **84.73%** | **89.11%** | 81.97% | **KEEP** |

> Selected model passes the `Macro F1 >= 80%` Quality Gate (`Positive F1=0.90`, `Neutral F1=0.79`, `Negative F1=0.85`).

## 3. Top 4 Key Insights
- **Hidden Complaints Behind High Stars:** **568** of **3,615** 4–5★ reviews (**15.71%**) contain at least one negative aspect — led by `Product_Quality` (`344`), `Delivery_Shipping` (`113`), and `Packaging` (`107`). Star rating alone hides early fulfillment friction ([BQ1](docs/report.md#bq1-sentiment-vs-star-rating-mismatch)).
- **Quality Drives Volume, Service Drives Severity:** Among 1–3★ complaints, `Product_Quality` accounts for **59.01%** of negative mentions (`727` reviews, **`-1.54 ★`** gap). However, `Customer_Service` inflicts the steepest drop (**`-2.32 ★`**, `2.14` vs `4.46`, `n=91`) and holds the lowest NSS (**`+2.46`**) ([BQ2–BQ3](docs/report.md#bq2-negative-complaint-share-in-1-3-star-reviews)).
- **Brand Service Gap:** **Microlab** (`4.09 ★`, CS NSS **`-16`**, `n=45`) and **TP-Link** (`4.30 ★`, CS NSS **`-3`**, `n=76`) lag sharply on warranty/support perception vs **UGREEN** (`4.78 ★`) and **Apple** (`4.67 ★`) ([BQ4](docs/report.md#bq4-brand-benchmarking--monthly-trends)).
- **Tiki Auto-Title DQ Trap:** **4,857 of 9,151 raw reviews (53.08%)** had empty or `< 5`-char `content` bodies despite populated auto-generated `title` fields (e.g., *"Cực kì hài lòng"*), making body-only filtering mandatory ([DQ Report](docs/dq_report.md)).

## 4. Visual Highlights

![Data Quality and Spam Filtering Waterfall](images/01_dq_spam_waterfall.png)

![Pain Point Priority Matrix](images/02_pain_point_matrix.png)

![Star Rating Impact by Aspect Complaint](images/03_rating_gap_impact.png)

![Brand by Aspect Net Sentiment Score Heatmap](images/05_brand_aspect_nss_heatmap.png)

*(Monthly trend chart available in [images/04_monthly_negative_trend.png](images/04_monthly_negative_trend.png).)*

### Power BI Dashboard (2-Page Interactive Monitor)

![Power BI Dual-Fact Star Schema](powerbi/screenshots/star_schema.png)

![Page 1: Sentiment Overview and Pain Point Matrix](powerbi/screenshots/page1_overview_matrix.png)

![Page 2: Brand Deep-dive and Verbatim Explorer](powerbi/screenshots/page2_brand_verbatim.png)

Interactive `.pbip` project: [powerbi/VoC_ABSA_Monitor.pbip](powerbi/VoC_ABSA_Monitor.pbip) · [Full Dashboard PDF](powerbi/screenshots/VoC_ABSA_Monitor.pdf) · [Build & Refresh Guide](powerbi/powerbi_build_guide.md)

## 5. Decision Playbook
| Signal / Segment | Concrete Action & Owner | Primary KPI & Guardrail |
| :--- | :--- | :--- |
| `Customer_Service` **`-2.32 ★` gap** (Microlab `-16`, TP-Link `-3` NSS) | Deploy clear warranty/DOA self-service cards & 4-hour SLA escalation (**CSKH**) | CS Negative Rate `< 18%`; CSAT & resolution time |
| `Product_Quality` **`59.01%`** of 1–3★ complaints (`727` neg reviews) | Audit top defect SKUs (`MK235` `4.07★`, `M-108BT` `4.07★`, `M-106BT` `4.10★`) with vendor QC (**Product**) | Defect-related return rate; warranty claim rate |
| `Packaging` **`23.82%`** neg rate (`107` hidden 4–5★ mentions) | Enforce double-bubble wrap & seal checks for Sony/boxed audio (**Operations**) | Packaging Negative Rate `< 12%`; damage claims |
| `Delivery_Shipping` **`-1.20 ★` gap** (`113` hidden 4–5★ mentions) | Monitor TikiNOW SLA breaches & proactive delay notifications (**Operations**) | On-time delivery %; Delivery NSS `> +75` |

## 6. Key Limitations
- Sample covers **20 Electronics & Accessories SKUs on 1 platform (Tiki)** capped at 500 reviews/SKU (skewed toward top-scored reviews).
- Lightweight text-only ABSA cannot reliably resolve deep sarcasm or subtle mixed praise; `Other` class (`n=8`) has lower detection F1 (`0.375`).
- Monthly trend series has low recent-month counts (partial boundary month `2026-12` excluded from active trend plots).
- **Full 4-layer reconciliation complete (`0.00` variance):** `PostgreSQL 18 (voc_absa) ↔ Python (summary.json) ↔ Power BI Desktop (Refresh verified: 4,262 / 4.41 ★ / 24.96% / 568) ↔ Docs`.

## 7. Repository Structure & Quickstart
```text
voc-aspect-sentiment-analysis/
├── .github/workflows/ci.yml   # Offline ruff + pytest + Markdown link check
├── data/external/             # 20-SKU catalog, teencode dict, 180-review ground truth
├── docs/                      # report.md, kpi_dictionary.md, dq_report.md
├── images/                    # 5 tracked 300-dpi analytical PNG charts
├── outputs/                   # Reconciled summary.json, run_summary.json, validation_report.json, runs.csv
├── powerbi/                   # Dual-Fact Star Schema .pbip (TMDL/PBIR), measures.dax, build guide
├── sql/                       # schema.sql, analytics_views.sql, reconciliation_check.sql
├── src/voc_absa/              # Modular OOP ETL, cleaner, ABSA labeler, loader, analyzer, visualizer
├── tests/                     # 17 offline pytest contract, leakage & SQL reconciliation tests
├── config.yaml / requirements.txt / run.py / .env.example
└── README.md
```

```bash
python -m venv .venv
pip install -r requirements.txt
pytest -v && ruff check src tests run.py
python run.py --stage all --from-raw all --skip-db   # Offline replay (needs local data/raw/)
```
