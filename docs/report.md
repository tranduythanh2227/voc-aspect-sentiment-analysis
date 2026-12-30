# Analytical Report — Voice of Customer (VoC) & ABSA

> **Dataset:** 20 Tiki Digital Electronics & Accessories SKUs (9 brands) · `2017-12-15` to `2026-12-29`  
> **Scope:** `9,151` raw reviews → `4,262` valid reviews (`46.57%`) → `7,014` `(review_id, aspect_key)` labels  
> **Model:** `hybrid_rule_tfidf` (`86.84%` Accuracy, `84.73%` Sentiment Macro F1, text-only, zero `rating` leakage)

---

## BQ1: Sentiment vs. Star Rating Mismatch

- **Fact:** Across `4,262` valid reviews (`fact_reviews`, avg rating `4.41 ★`), `3,615` reviews (`84.82%`) carry 4 or 5 stars.
- **Finding:** **568 of those 3,615 high-rated reviews (`15.71%`)** still contain at least one `Negative` aspect label (*Hidden Complaints*).
- **Evidence:** Breakdown of negative mentions inside 4–5★ reviews:
  - `Product_Quality`: **344** mentions (minor flaws, cable stiffness, scratch marks)
  - `Delivery_Shipping`: **113** mentions (late delivery forgiven after product works well)
  - `Packaging`: **107** mentions (dented box, bent cord, opened seal)
  - `Price_Value`: **58** mentions (high shipping fee, slight price premium)
  - `Other`: **37** mentions · `Customer_Service`: **21** mentions
- **Insight:** Monitoring headline Star Rating alone masks early fulfillment and packaging erosion before it tips ratings to 1–3★.
- **Recommendation & KPI:** Trigger automated Operations/Packaging alerts whenever `Hidden Complaint Count (4-5 Star)` rises `>= 20%` WoW on any SKU. Guardrail: monitor 1–3★ conversion rate on flagged SKUs.

## BQ2: Negative Complaint Share in 1-3 Star Reviews

- **Fact:** `647` valid reviews are rated 1–3★ (`1★: 307`, `2★: 126`, `3★: 214`), producing negative aspect complaints across all 6 aspects.
- **Finding:** `Product_Quality` dominates low-star complaints (**59.01%**), followed by `Delivery_Shipping` (**14.79%**), `Customer_Service` (**10.79%**), `Packaging` (**7.55%**), `Price_Value` (**4.01%**), and `Other` (**3.85%**).
- **Evidence:** See [Pain Point Priority Matrix](../images/02_pain_point_matrix.png) and reconciled `summary.json`:

| Aspect | Mentions | Mention Rate | Positive | Neutral | Negative | Neg Rate | NSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Product_Quality` | 3,457 | 81.11% | 2,554 | 176 | 727 | 21.03% | +52.85 |
| `Delivery_Shipping` | 1,256 | 29.47% | 1,036 | 11 | 209 | 16.64% | +65.84 |
| `Price_Value` | 900 | 21.12% | 777 | 39 | 84 | 9.33% | +77.00 |
| `Packaging` | 655 | 15.37% | 494 | 5 | 156 | 23.82% | +51.60 |
| `Customer_Service` | 325 | 7.63% | 99 | 135 | 91 | **28.00%** | **+2.46** |
| `Other` | 421 | 9.88% | 228 | 131 | 62 | 14.73% | +39.43 |

- **Insight:** Product defects drive **volume**, whereas Customer Service and Packaging drive **proportionally higher negativity** per mention (`28.00%` and `23.82%`).
- **Recommendation & KPI:** Allocate vendor QC audits to the top 3 lowest-rated SKUs (`Logitech MK235` `4.07 ★`, `Microlab M-108BT` `4.07 ★`, `Microlab M-106BT` `4.10 ★`). Primary KPI: Product Quality Negative Rate (`21.03% → < 16%`).

## BQ3: Star Rating Gap (Impact Analysis)

- **Fact:** Rating Gap compares `Avg Rating (reviews with >= 1 Negative on Aspect X)` minus `Avg Rating (reviews without Negative on Aspect X)` strictly at `fact_reviews` grain (`1 row / review_id`) to eliminate `1:N` fan-out.
- **Finding:** `Customer_Service` inflicts the largest rating penalty (**`-2.32 ★`**), ahead of `Product_Quality` (**`-1.54 ★`**), `Delivery_Shipping` (**`-1.20 ★`**), `Packaging` (**`-0.69 ★`**), and `Price_Value` (**`-0.61 ★`**).
- **Evidence:** See [Star Rating Impact Chart](../images/03_rating_gap_impact.png):

| Aspect | Avg Rating (With Complaint) | Avg Rating (No Complaint) | Rating Gap | Neg Reviews (`n`) |
| :--- | ---: | ---: | ---: | ---: |
| `Customer_Service` | 2.14 ★ | 4.46 ★ | **-2.32 ★** | 91 |
| `Product_Quality` | 3.13 ★ | 4.67 ★ | **-1.54 ★** | 727 |
| `Delivery_Shipping` | 3.27 ★ | 4.47 ★ | **-1.20 ★** | 209 |
| `Packaging` | 3.74 ★ | 4.43 ★ | **-0.69 ★** | 156 |
| `Price_Value` | 3.81 ★ | 4.42 ★ | **-0.61 ★** | 84 |

- **Insight:** Customers frequently forgive dented packaging (`3.74 ★`) or minor price gripes (`3.81 ★`), but unanswered warranty, refund, or invoice escalations collapse ratings to `2.14 ★`. Notice `Customer_Service` also has `135` Neutral mentions (`41.54%`) — mostly polite warranty/exchange inquiries awaiting fast resolution.
- **Recommendation & KPI:** Proactive 4-hour SLA reply queue for warranty/DOA questions before Neutral inquiries convert into `-2.32 ★` Negative reviews (**Owner: CSKH**).

## BQ4: Brand Benchmarking & Monthly Trends

- **Fact:** Across `9` brands (`n=94` to `n=1,267` valid reviews per brand), overall performance diverges significantly by aspect.
- **Finding:** **UGREEN** (`4.78 ★`, `12.31%` neg review rate) and **Apple** (`4.67 ★`, `19.65%`) outperform **Microlab** (`4.09 ★`, `32.65%`) and **TP-Link** (`4.30 ★`, `26.67%`).
- **Evidence:** See [Brand × Aspect NSS Heatmap](../images/05_brand_aspect_nss_heatmap.png) and [Monthly Trend Chart](../images/04_monthly_negative_trend.png):

| Brand | Valid Reviews | Avg Rating | Neg Review Rate | Hidden 4–5★ |
| :--- | ---: | ---: | ---: | ---: |
| Logitech | 1,267 | 4.45 ★ | 23.99% | 162 |
| TP-Link | 900 | 4.30 ★ | 26.67% | 116 |
| Sony | 558 | 4.37 ★ | 28.67% | 91 |
| Apple | 509 | 4.67 ★ | 19.65% | 72 |
| Microlab | 441 | 4.09 ★ | 32.65% | 64 |
| UGREEN | 195 | 4.78 ★ | 12.31% | 20 |
| Baseus | 159 | 4.38 ★ | 27.67% | 21 |
| FIRO | 139 | 4.42 ★ | 15.83% | 5 |
| ROCK SPACE | 94 | 4.45 ★ | 27.66% | 17 |

- **Insight:** All three negative brand-aspect cells (`NSS <= 0`, `n >= 5`) sit in `Customer_Service`: **Microlab (`-16`)**, **TP-Link (`-3`)**, and **Logitech (`0`)** — hardware categories requiring setup/warranty guidance. Meanwhile, monthly trends exclude partial boundary month `2026-12` and filter to active complete months (`>= 25` total aspect mentions) to reduce tiny-sample distortion; individual sub-aspects (e.g., `Packaging` in `2023-10`) can still exhibit high variance when monthly mention counts are small.
- **Recommendation & KPI:** Publish QR-linked setup & warranty troubleshooting guides inside router/speaker boxes (**Owners: Product + CSKH**). Target: lift `Microlab` & `TP-Link` CS NSS above `+15` within 1 quarter.
