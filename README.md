# E-Commerce Customer Behaviour and Business Performance Analysis (Indian Online Retailer)

A statistical analysis of **12,000 customers and 58,000 orders** from an Indian online retailer (January 2022 to December 2024): how customers buy, who is most valuable, what discounts do, and what 2025 sales will look like. It covers data cleaning, descriptive statistics, probability distributions, sampling, correlation, hypothesis tests, regression, forecasting and RFM segmentation, all in one executed Jupyter notebook.

![RFM customer segments](outputs/figures/20_rfm_segments.png)

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Business problem](#2-business-problem)
3. [Dataset](#3-dataset)
4. [Objectives](#4-objectives)
5. [Technologies used](#5-technologies-used)
6. [Project workflow](#6-project-workflow)
7. [Analysis performed](#7-analysis-performed)
8. [Key findings](#8-key-findings)
9. [Business recommendations](#9-business-recommendations)
10. [How to run in VS Code](#10-how-to-run-in-vs-code)
11. [Using your own data](#11-using-your-own-data)
12. [Limitations](#12-limitations)
13. [Repository structure](#13-repository-structure)
14. [Author](#14-author)

---

## 1. Project overview

| | |
|---|---|
| **Type** | Statistical analysis (descriptive statistics, probability, sampling, hypothesis testing, regression, forecasting, segmentation) |
| **Records** | 12,015 raw customer rows and 58,423 raw order rows; 12,000 customers and 58,378 orders after cleaning |
| **Main deliverable** | [`notebooks/03_ecommerce_customer_analysis.ipynb`](notebooks/03_ecommerce_customer_analysis.ipynb), with all outputs saved so it renders on GitHub |

## 2. Business problem

You are a data analyst at an Indian e-commerce company. Management wants to understand how customers buy, identify the valuable ones and improve revenue. Six questions need answers:

1. Do premium customers spend significantly more?
2. Which customer segment generates the highest revenue?
3. Does discount percentage influence purchasing behaviour?
4. Is customer age associated with product preferences?
5. Which factors influence customer spending?
6. What will future sales look like?

## 3. Dataset

- **Two tables:** customers (age, gender, city, tier, membership, signup date) and orders (date, category, price, quantity, discount, payment, device, status).
- **Size:** 12,000 customers (9,753 placed an order), 58,378 orders of which 52,644 were delivered; net revenue ₹26.24 crore.
- **Indian context:** 26 cities in three tiers, rupee values (shown in lakh and crore), UPI and cash on delivery, Diwali and other sale periods.
- **Data quality issues handled in the notebook:** duplicates, mixed spellings, discounts stored as fractions, missing order values, two date formats, impossible ages. See [`data/README.md`](data/README.md).

## 4. Objectives

- Clean two messy tables and document each decision.
- Describe purchase behaviour: revenue over time, categories, payment, city tier, cancellations and returns.
- Fit probability distributions and show how sampling and the central limit theorem behave on skewed money data.
- Test, with effect sizes, whether premium members spend more and whether age, discount and payment method matter.
- Build regression models of spending and order frequency, and forecast 2025 monthly revenue.
- Segment customers with RFM and turn the results into recommendations.

## 5. Technologies used

Python 3 · pandas · NumPy · SciPy · statsmodels · scikit-learn (train/test split only) · Matplotlib · Seaborn · Jupyter Notebook (VS Code)

## 6. Project workflow

```
Inspect -> Clean -> Describe behaviour -> Distributions & sampling -> Correlation
   -> Hypothesis tests -> Discount analysis -> Regression -> Forecasting -> RFM segmentation
   -> Answer business questions -> Recommendations
```

## 7. Analysis performed

| # | Analysis | Notebook section |
|---|----------|------------------|
| 1 | Data cleaning and preprocessing (duplicates, spellings, units, dates, missing values, consistency checks) | 2–3 |
| 2 | Customer purchase behaviour (revenue trend, categories, payment, tier, cancellations, returns) | 4 |
| 3 | Descriptive statistics (skewness, percentiles, customer concentration, Gini) | 5 |
| 4 | Probability distributions (Poisson, negative binomial, lognormal, Bayes' theorem, binomial) | 6 |
| 5 | Sampling techniques (central limit theorem, confidence-interval coverage, stratified vs simple sampling, bootstrap) | 7 |
| 6 | Correlation and covariance (Pearson, Spearman, unit dependence of covariance) | 8 |
| 7 | Hypothesis testing (Welch t, Mann-Whitney, two-proportion z-tests, chi-square, Kruskal-Wallis, Holm correction) | 9 |
| 8 | Discount analysis (basket size, returns, confounding by sale season) | 10 |
| 9 | Regression (customer-level OLS, order-level OLS, Poisson frequency model, variable importance, train/test check) | 11 |
| 10 | Sales forecasting (decomposition, seasonal naive, Holt-Winters, trend regression, holdout test) | 12 |
| 11 | Customer segmentation with RFM | 13 |
| 12 | Answers to the six business questions | 15 |

## 8. Key findings

All numbers come from the executed notebook.

### Headline numbers

| Measure | Value |
|---|---|
| Net revenue (delivered orders, 2022–2024) | **₹26.24 crore** |
| Revenue by year | ₹4.90 Cr (2022) → ₹8.59 Cr (2023, +75%) → ₹12.74 Cr (2024, +48%) |
| Average order value | ₹4,984 (median ₹1,849) |
| Repeat customers (2+ orders) | 81.8% |
| Cancellation rate / return rate | 3.9% of orders / 6.1% of non-cancelled orders |
| Top 20% of customers' share of revenue | 62.8% (Gini 0.61) |
| Electronics | 15.7% of orders, **61.6% of revenue** |

![Monthly net revenue](outputs/figures/01_monthly_net_revenue.png)

### Answers to the business questions

| Question | Answer |
|---|---|
| **Do premium customers spend significantly more?** | **Yes.** Median total spend is ₹19,628 vs ₹11,992 (**1.64x**, 95% interval 1.49x–1.79x; Cohen's d = 0.34). Adjusted for age, gender, tier and time active: **+64%** (53%–75%). The gap comes mainly from frequency (**1.52x as many orders per year**); each premium order is only 16% larger. |
| **Which customer segment generates the highest revenue?** | **RFM "Champions"**: 23% of customers, **49% of revenue** (average spend ₹57,111). With "Loyal" customers they bring 71% of revenue from 43% of customers. By other cuts: Tier 1 cities 58%, ages 25–34 47%, Electronics 62%. |
| **Does discount percentage influence purchasing behaviour?** | **Basket size, yes; order count, no clear evidence.** Each +10 points of discount multiplies extra items by 1.22 (1.21–1.23), but net order value still falls 3.6% per 10 points. Once sale periods are controlled for, daily orders show no clear link to the average discount (−0.8% per point, p = 0.13). Discounts of 30%+ raise return odds by 22%. |
| **Is customer age associated with product preferences?** | **Yes, but weakly** (chi-square p < 0.001, Cramér's V = 0.11). Ages 55+ buy Health & Fitness at 2.3x the average rate and Fashion at 0.4x; ages 18–24 over-buy Fashion (1.4x) and Electronics (1.2x). Gender is a stronger separator (V = 0.21). |
| **Which factors influence customer spending?** | **What is bought** (category carries 98% of the model's explanatory power; an Electronics order is about 5x a Fashion order). Then **membership** (+16% per order), **time as a customer** (doubling it: +71% total spend), **city tier** (Tier 3 orders 7% smaller, Tier 3 customers order 0.81x as often) and **age** (+4% per decade per order). Payment method and device have no effect after controls. |
| **What will future sales look like?** | **About ₹17.0 crore in 2025, +33% on 2024** (80% range ₹14.7–22.2 Cr), with October and November bringing about 30% of the year. Holt-Winters won the holdout test (MAPE 8.7% vs 33% for repeating last year and 29% for a trend regression). |

### Charts

**Categories: Electronics dominates revenue, Fashion dominates order counts**

![Category revenue and orders](outputs/figures/02_category_revenue_and_orders.png)

**Cash on delivery grows as city size shrinks**

![Payment by city tier](outputs/figures/03_payment_by_city_tier.png)

**Premium members spend more on every measure**

![Premium vs standard](outputs/figures/11_premium_vs_standard_spend.png)

**Which age group over-buys which category**

![Age and category](outputs/figures/12_age_group_category_mix.png)

**Discounts add items to the basket; returns rise at deep discounts**

![Discount effects](outputs/figures/13_discount_effect_on_quantity.png)

**What moves the value of an order**

![Regression coefficients](outputs/figures/15_regression_coefficients.png)

**Forecast for 2025** (Holt-Winters, 80% range)

![Forecast 2025](outputs/figures/19_forecast_2025.png)

<details>
<summary><b>More charts</b> (click to expand)</summary>

| | |
|---|---|
| ![Orders per customer](outputs/figures/04_orders_per_customer.png) | ![Order value](outputs/figures/05_order_value_distribution.png) |
| ![Concentration](outputs/figures/06_customer_revenue_concentration.png) | ![Distributions](outputs/figures/07_probability_distributions.png) |
| ![CLT](outputs/figures/08_central_limit_theorem.png) | ![Stratified](outputs/figures/09_simple_vs_stratified_sampling.png) |
| ![Correlation](outputs/figures/10_correlation_matrix.png) | ![Daily](outputs/figures/14_daily_orders_vs_discount.png) |
| ![Diagnostics](outputs/figures/16_regression_diagnostics.png) | ![Decomposition](outputs/figures/17_seasonal_decomposition.png) |
| ![Holdout](outputs/figures/18_forecast_holdout.png) | |

</details>

### Hypothesis testing report

Every test states its assumptions and reports an effect size; p-values are adjusted together with the Holm method. Full table: [`outputs/tables/hypothesis_tests.csv`](outputs/tables/hypothesis_tests.csv).

| Question | Test | Result | Effect size |
|---|---|---|---|
| Premium vs standard total spend | Welch t-test (log) and Mann-Whitney | p < 0.001 | median ratio 1.64x, d = 0.34 |
| Premium vs standard order value | Welch t-test (log) and Mann-Whitney | p < 0.001 | median ratio 1.15x, d = 0.10 (small) |
| COD vs prepaid cancellation | Two-proportion z-test | 8.4% vs 3.0%, p < 0.001 | +5.4 points (4.9–6.0) |
| Fashion vs other returns | Two-proportion z-test | 13.0% vs 4.2%, p < 0.001 | +8.7 points (8.1–9.4) |
| Premium vs standard repeat rate | Two-proportion z-test | 87.0% vs 80.4%, p < 0.001 | +6.6 points (4.9–8.3) |
| Age group vs category | Chi-square | p < 0.001 | Cramér's V = 0.11 |
| Gender vs category | Chi-square | p < 0.001 | V = 0.21 |
| Payment method vs city tier | Chi-square | p < 0.001 | V = 0.15 |
| Return outcome vs discount band | Chi-square | p < 0.001 | V = 0.04 (very small) |
| Spend per year by tier / age / gender | Kruskal-Wallis | all significant | epsilon² ≤ 0.02 (tiny) |

### What else the statistics show

- **Order values are extremely skewed** (skewness 7.4), so sample means need a few hundred orders to look normal. A 95% confidence interval from 100 orders covered the true mean only about 90% of the time; at 2,000 orders it reached 95%.
- **Stratified sampling by category cut the standard error by 21%** for the same 300 orders.
- **Orders per customer follow a negative binomial, not a Poisson** (variance 7.1x the mean).
- **Large samples make everything significant**, so effect sizes matter more than p-values (for example, discount band vs returns is significant but has V = 0.04).
- **Forecast lesson:** a log-linear trend regression over-forecast 2024 by 30% because it assumed growth would keep compounding.

## 9. Business recommendations

| Priority | Recommendation | Evidence |
|---|---|---|
| 1 | **Protect Champions and Loyal customers** (43% of customers, 71% of revenue) with early access to festive sales and membership perks. | RFM segments; top 20% of customers = 63% of revenue. |
| 2 | **Run a win-back campaign for "At Risk" customers in September**, before the festive peak. | 1,584 customers, 17% of revenue, silent for about 229 days. |
| 3 | **Grow premium membership**, aiming at frequency rather than larger baskets. Test before assuming enrolment *causes* higher spend. | 1.52x order rate; +64% adjusted total spend. |
| 4 | **Use discounts selectively:** favour Fashion, Grocery and Home & Kitchen; avoid blanket 30%+ discounts in Fashion; A/B test before relying on discounts to lift order counts. | Extra items x1.22 per 10 points; net order value −3.6%; returns +22% odds at 30%+. |
| 5 | **Cut COD cancellations and Fashion returns** with COD confirmation, prepaid incentives in Tier 2–3 cities and better size guidance. | COD cancel 8.4% vs 3.0%; Fashion return 13.0% vs 4.2%. |
| 6 | **Plan stock, delivery and marketing for October–November**, and plan 2025 around about ₹17 Cr (range ₹14.7–22.2 Cr). | Seasonal index 1.80 and 1.59; holdout MAPE 8.7%. |

> These recommendations show how to turn the analysis into actions. Test them (for example with A/B tests) before rolling them out widely.

### RFM segments

| Segment | Customers | Share of revenue | Avg. orders | Days since last order |
|---|---|---|---|---|
| Champions | 2,245 (23%) | 49% | 11.5 | 29 |
| Loyal | 1,915 (20%) | 22% | 6.1 | 56 |
| Promising | 563 (6%) | 2% | 2.3 | 33 |
| New Customers | 372 (4%) | 1% | 1.0 | 35 |
| Needs Attention | 662 (7%) | 2% | 1.7 | 71 |
| At Risk | 1,584 (17%) | 17% | 5.6 | 229 |
| Hibernating | 2,232 (23%) | 6% | 1.5 | 362 |

Reference date 1 January 2025; scores from quintiles of recency, frequency and monetary value. Full table: [`outputs/tables/rfm_segments.csv`](outputs/tables/rfm_segments.csv).

## 10. How to run in VS Code

**Requirements:** Python 3.10 or newer, and VS Code with the *Python* and *Jupyter* extensions.

```bash
# 1. Clone the repository
git clone https://github.com/Aditya-Sonwane/E-Commerce-Customer-Behaviour-Analysis.git
cd indian-ecommerce-customer-analysis

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install the libraries
pip install -r requirements.txt
```

4. The raw data is already in `data/raw/`.
5. Open `notebooks/03_ecommerce_customer_analysis.ipynb` in VS Code, choose the `.venv` kernel and click **Run All**. It takes a few minutes and rewrites every chart in `outputs/figures/` and table in `outputs/tables/`.

The notebook already contains its saved outputs, so you can read it on GitHub or in VS Code without running anything.

## 11. Using your own data

1. Prepare two CSV files with the column names in [`data/README.md`](data/README.md) and save them over `data/raw/customers.csv` and `data/raw/orders.csv` (or change the paths in `src/helpers.py`).
2. Run the notebook. The cleaning rules in Section 3 (spellings, date formats, discount units) may need adjusting to your data.
3. Re-read every interpretation: the written text was based on the results of this dataset.

## 12. Limitations

- **Single retailer.** Results describe this dataset and may not hold for other businesses; unmeasured drivers (marketing spend, stock-outs, competitor prices) are not in the data.
- **Association, not causation.** Premium members spend more, but the analysis cannot show that membership causes it.
- **No costs or margins.** Revenue is not profit, so the profitability of discounts is unknown.
- **Only buyers are observed.** There is no browsing or abandoned-cart data, so the effect of discounts on who starts buying is unmeasured.
- **Customers who joined before 2022** appear only from January 2022, so "years active" counts from then.
- **Forecast from 36 months.** Only three festive seasons exist, and the forecast assumes the recent growth pattern continues.
- **City tiers are a simple classification**, and 1.6% of customers have no age (excluded from age analyses).

## 13. Repository structure

```
indian-ecommerce-customer-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 03_ecommerce_customer_analysis.ipynb   # full analysis, outputs included
├── src/
│   └── helpers.py                             # paths, chart style, statistics helpers
├── data/
│   ├── README.md                              # data dictionary, data-quality issues
│   ├── raw/
│   │   ├── customers.csv
│   │   └── orders.csv
│   └── processed/
│       ├── customers_clean.csv
│       └── orders_clean.csv.gz
└── outputs/
    ├── figures/                               # 21 charts
    └── tables/                                # summary tables (CSV)
```

