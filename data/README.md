# Data folder

## About the data

The project uses two tables for an Indian online retailer: customers (12,000) and their orders (58,000+, January 2022 to December 2024). Customer and order IDs are anonymous. The raw files contain typical data-quality problems, so the cleaning step in the notebook has real work to do.

## Files

| File | What it is | Size |
|---|---|---|
| `raw/customers.csv` | One row per customer, **with data-quality problems** (12,015 rows) | 0.7 MB |
| `raw/orders.csv` | One row per order, **with data-quality problems** (58,423 rows) | 6.3 MB |
| `processed/customers_clean.csv` | Cleaned customers (12,000 rows), written by the notebook | 0.7 MB |
| `processed/orders_clean.csv.gz` | Cleaned orders joined to customer details (58,378 rows, 29 columns), written by the notebook | 2.4 MB |

## What the data contains

- **Period:** orders from 1 January 2022 to 31 December 2024; customers who signed up from July 2020.
- **Size:** 12,000 customers, of whom 9,753 placed at least one order; 58,378 orders after cleaning, 52,644 of them delivered.
- **India:** 26 Indian cities in three tiers, rupee prices, UPI / cash on delivery / cards, Diwali, Republic Day and Independence Day sale periods.

## Data-quality problems found and fixed

| Problem | Rows affected | Fixed in notebook |
|---|---|---|
| Duplicate customer rows | 15 | 3.1 |
| Duplicate order rows | 45 | 3.2 |
| City written several ways (Bangalore / Bengaluru, New Delhi / Delhi, trailing space) | 794 | 3.1 |
| Gender abbreviated (M / F) | 397 | 3.1 |
| Membership in lower case | 90 | 3.1 |
| Age missing or impossible (0, 3, 150, 999) | 188 | 3.1 (set to missing, not guessed) |
| Payment method in lower case | 500 | 3.2 |
| Category in UPPER CASE with trailing space | 250 | 3.2 |
| Discount stored as a fraction (0.2 instead of 20) | 40 | 3.2 |
| Order value missing | 160 | 3.2 (rebuilt exactly from price, quantity and discount) |
| Dates in a second format (DD-MM-YYYY) | 70 | 3.2 |

## Data dictionary

### customers

| Column | Meaning |
|---|---|
| `customer_id` | Customer key (C00001 ...) |
| `signup_date` | Date the customer joined |
| `age` | Age in years |
| `gender` | Male / Female / Other |
| `city`, `state` | Customer city and state |
| `city_tier` | Tier 1, Tier 2 or Tier 3 (a simple classification used for this project) |
| `membership` | Premium (paid membership) or Standard |

### orders

| Column | Meaning |
|---|---|
| `order_id` | Order key (ORD0000001 ...) |
| `customer_id` | Links to customers |
| `order_date` | Date the order was placed |
| `product_category` | One of eight categories |
| `unit_price` | List price per item (rupees) |
| `quantity` | Items in the order |
| `discount_pct` | Discount percentage (0 to 50) |
| `discount_amount` | Rupees taken off |
| `order_value` | Amount charged: quantity x unit price - discount amount |
| `payment_method` | UPI, Credit Card, Debit Card, Net Banking, COD, Wallet |
| `device` | Mobile App, Mobile Web, Desktop |
| `order_status` | Delivered, Returned or Cancelled |

### Columns added during cleaning

`gross_value` (before discount), `order_month`, `year`, `month`, `weekday`, `festive_season` (October-November), `is_premium` (1/0), `age_group`, `discount_band`, `revenue` (order value for delivered orders, 0 otherwise).

## Using your own data

Prepare two CSV files with the column names above, save them over the files in `raw/` (or change the paths in `src/helpers.py`), and run the notebook. Adjust the cleaning rules in Section 3 to your data and re-read every written interpretation.