# Power BI Desktop Build & Refresh Guide — VoC & ABSA Monitor

This project is authored in Git-friendly **PBIP format** (TMDL Semantic Model + PBIR Report) with zero binary `.pbix` packages committed to Git.

## 1. Prerequisites
- **Power BI Desktop** (latest 2025/2026 release) with preview features enabled under *File → Options and settings → Options → Preview features*:
  - Power BI Project (`.pbip`) save option
  - Store semantic model using TMDL format
  - Store reports using enhanced metadata format (PBIR)
- **PostgreSQL 14+** running with database `voc_absa` populated via:
  ```bash
  python run.py --stage all
  ```

## 2. Opening & Configuring Parameters
1. Double-click `powerbi/VoC_ABSA_Monitor.pbip` to open in Power BI Desktop.
2. Go to **Home → Transform data → Edit parameters** and verify:
   - `Server`: `localhost:5432` (or your PostgreSQL host:port)
   - `Database`: `voc_absa`
3. Click **Home → Refresh**. Enter your local PostgreSQL credentials when prompted (credentials are never stored inside this repository).

## 3. Data Model Architecture (Dual-Fact Star Schema)
To eliminate `1:N` fan-out between reviews (`fact_reviews`) and aspect labels (`vw_fact_review_aspects`), **no Fact-to-Fact relationship exists**. All cross-filtering flows **Many-to-One (`*:1`), Single Direction** from both facts into shared dimensions:
- `fact_reviews.product_id → dim_products.product_id`
- `fact_reviews.review_date → dim_date.Date`
- `vw_fact_review_aspects.product_id → dim_products.product_id`
- `vw_fact_review_aspects.review_date → dim_date.Date`
- `vw_fact_review_aspects.aspect_key → dim_aspects.aspect_key`

Review-grain KPIs impacted by aspect complaints (`Negative Review Count`, `Rating Gap (Impact)`, `Hidden Complaint Count (4-5 Star)`) propagate IDs cleanly using `TREATAS(VALUES(...))`.

## 4. Report Pages
- **Page 1 — Sentiment Overview & Pain Points:** Executive header with dynamic Data Coverage card, synced Brand/Price Tier slicers, 5 KPI cards, Pain Point Priority Scatter Matrix (*Mention Rate* vs *Negative Rate*), Review-Grain *Rating Gap* impact bar chart, and Star Rating distribution.
- **Page 2 — Brand Deep-dive & Verbatim:** Synced Brand/Aspect/Sentiment/Price Tier slicers, Brand Net Sentiment Score (NSS) bar chart, Monthly Negative Rate line chart (`Categorical` axis), and interactive *Verbatim Explorer* table.

## 5. Exporting Shareable Deliverables
- **Standalone `.pbix`:** *File → Save As → `.pbix`* (gitignored locally).
- **GitHub-readable PDF:** *File → Export → Export to PDF* saved to `powerbi/screenshots/VoC_ABSA_Monitor.pdf`.
- **Screenshots:** Capture `star_schema.png`, `page1_overview_matrix.png`, and `page2_brand_verbatim.png` into `powerbi/screenshots/`.

> **Note:** On a fresh Git clone before clicking Refresh in Desktop, `.pbip` contains definitions only (no embedded data cache). Run `psql -d voc_absa -f sql/reconciliation_check.sql` after load and confirm `0.00` variance across `Total Valid Reviews`, `Avg Rating`, and `Total Aspect Mentions`.
