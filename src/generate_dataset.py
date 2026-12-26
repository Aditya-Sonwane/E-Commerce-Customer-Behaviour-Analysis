"""Generate a SIMULATED Indian e-commerce dataset (customers + orders).

IMPORTANT: every row is synthetic. No real customer, company or personal data is used.

Why this file exists
--------------------
Project 3 needs customer age, a premium/standard membership flag, discount % and
order dates for 10,000+ orders. The real e-commerce file available for this
project was a web-session log with no customer age, no usable membership flag and
unlabelled category codes, so it could not answer the business questions.
We therefore simulate a dataset. Every assumption is written down below.

The "true effects" in TRUE_EFFECTS are the rules used to build the data. The
notebook compares what it finds against these rules, a check that is impossible
with real data.

Run:  python src/generate_dataset.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 12_000
BASE_ORDERS_PER_YEAR = 2.3        # for a standard customer with average propensity
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")
SIGNUP_START, LAST_SIGNUP = pd.Timestamp("2020-07-01"), pd.Timestamp("2024-10-31")
DIWALI = [pd.Timestamp("2022-10-24"), pd.Timestamp("2023-11-12"), pd.Timestamp("2024-11-01")]

# --------------------------------------------------------------------------- assumptions
# city: (state, tier, weight)   (tiers are a rough classification used for this project)
CITIES = {
    "Mumbai": ("Maharashtra", "Tier 1", 9), "Delhi": ("Delhi", "Tier 1", 9),
    "Bengaluru": ("Karnataka", "Tier 1", 8), "Hyderabad": ("Telangana", "Tier 1", 6),
    "Chennai": ("Tamil Nadu", "Tier 1", 5), "Kolkata": ("West Bengal", "Tier 1", 5),
    "Pune": ("Maharashtra", "Tier 1", 5), "Ahmedabad": ("Gujarat", "Tier 1", 4),
    "Jaipur": ("Rajasthan", "Tier 2", 4), "Lucknow": ("Uttar Pradesh", "Tier 2", 4),
    "Chandigarh": ("Chandigarh", "Tier 2", 3), "Indore": ("Madhya Pradesh", "Tier 2", 3),
    "Kochi": ("Kerala", "Tier 2", 3), "Nagpur": ("Maharashtra", "Tier 2", 3),
    "Surat": ("Gujarat", "Tier 2", 3), "Coimbatore": ("Tamil Nadu", "Tier 2", 3),
    "Bhopal": ("Madhya Pradesh", "Tier 2", 3), "Visakhapatnam": ("Andhra Pradesh", "Tier 2", 2),
    "Patna": ("Bihar", "Tier 3", 3), "Ranchi": ("Jharkhand", "Tier 3", 2),
    "Dehradun": ("Uttarakhand", "Tier 3", 2), "Raipur": ("Chhattisgarh", "Tier 3", 2),
    "Guwahati": ("Assam", "Tier 3", 2), "Mysuru": ("Karnataka", "Tier 3", 2),
    "Jodhpur": ("Rajasthan", "Tier 3", 2), "Bhubaneswar": ("Odisha", "Tier 3", 2),
}
CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Beauty & Personal Care",
              "Grocery & Gourmet", "Books & Stationery", "Health & Fitness", "Toys & Baby"]
# base popularity (log-odds), change per 10 years of age above 35, female and male effect
CAT_BASE = dict(zip(CATEGORIES, [0.5, 0.6, 0.2, 0.0, 0.3, -0.3, -0.4, -0.5]))
CAT_AGE = dict(zip(CATEGORIES, [-0.20, -0.30, 0.35, -0.10, 0.15, -0.15, 0.45, 0.0]))
CAT_FEMALE = dict(zip(CATEGORIES, [-0.30, 0.50, 0.20, 0.90, 0.0, 0.0, 0.0, 0.15]))
CAT_MALE = dict(zip(CATEGORIES, [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
# unit price (list price per item): median in rupees and log standard deviation
CAT_PRICE = dict(zip(CATEGORIES, [(14000, 0.80), (1500, 0.55), (1800, 0.65), (600, 0.50),
                                  (450, 0.50), (350, 0.45), (1200, 0.60), (900, 0.60)]))
CAT_QTY_LAMBDA = dict(zip(CATEGORIES, [0.08, 0.9, 0.5, 0.8, 1.4, 0.7, 0.6, 0.5]))  # extra items beyond the first
CAT_MAX_DISCOUNT = dict(zip(CATEGORIES, [30, 50, 50, 50, 20, 40, 40, 50]))
CAT_RETURN = dict(zip(CATEGORIES, [0.06, 0.13, 0.05, 0.06, 0.01, 0.02, 0.03, 0.05]))
DISCOUNTS = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50])
DISCOUNT_W = np.array([0.12, 0.08, 0.18, 0.14, 0.18, 0.10, 0.10, 0.07, 0.03])
MONTH_BASE = [1.00, 0.90, 0.95, 0.90, 0.95, 0.90, 1.00, 1.05, 1.10, 1.45, 1.30, 1.10]

TRUE_EFFECTS = {
    "log_unit_price": {"premium": 0.12, "tier_1": 0.06, "tier_2": 0.02, "age_per_year": 0.004},
    "log_extra_items_rate": {"discount_per_pct_point": 0.020, "premium": 0.08},
    "orders_per_year_ratio_premium_vs_standard": 1.5,
    "festive_discount_tilt_per_pct_point": 0.025,
    "category_age_effect_per_decade_logit": CAT_AGE,
    "category_female_effect_logit": CAT_FEMALE,
    "category_male_effect_logit": CAT_MALE,
    "cod_extra_cancellation_probability": 0.06,
    "return_probability_by_category": CAT_RETURN,
    "growth_trend_per_day": 0.0005,
    "diwali_dates": [d.strftime("%Y-%m-%d") for d in DIWALI],
}


def softmax_choice(logits, rng):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(len(p))[:, None]
    return (p.cumsum(axis=1) < u).sum(axis=1).clip(max=p.shape[1] - 1)


def make_day_weights():
    days = pd.date_range(START, END)
    t = np.arange(len(days))
    w = np.array([MONTH_BASE[d.month - 1] for d in days], dtype=float)
    for d in DIWALI:
        w *= 1 + 1.4 * np.exp(-0.5 * ((days - d).days / 9.0) ** 2)
    w *= np.where((days.month == 1) & (days.day.isin(range(20, 27))), 1.5, 1.0)     # Republic Day sale
    w *= np.where((days.month == 8) & (days.day.isin(range(8, 16))), 1.4, 1.0)      # Independence Day sale
    w *= np.where(days.dayofweek >= 5, 1.12, 1.0)                                   # weekends
    w *= 1 + TRUE_EFFECTS["growth_trend_per_day"] * t                                # business growth
    return days, w


def make_customers(rng):
    n = N_CUSTOMERS
    names = list(CITIES)
    wts = np.array([CITIES[c][2] for c in names], float)
    city = rng.choice(names, n, p=wts / wts.sum())
    tier = np.array([CITIES[c][1] for c in city])
    age = np.clip(18 + rng.gamma(4.0, 4.5, n), 18, 70).round().astype(int)
    gender = rng.choice(["Male", "Female", "Other"], n, p=[0.52, 0.47, 0.01])
    logit = -1.6 + 0.012 * (age - 35) + 0.35 * (tier == "Tier 1")
    premium = rng.random(n) < 1 / (1 + np.exp(-logit))
    n_days = (LAST_SIGNUP - SIGNUP_START).days
    offset = np.floor(n_days * rng.random(n) ** 0.9).astype(int)
    # customers who signed up before 2022 start ordering on the first day of the data window
    signup_idx = np.clip(offset - (START - SIGNUP_START).days, 0, None)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "signup_date": SIGNUP_START + pd.to_timedelta(offset, unit="D"),
        "age": age, "gender": gender, "city": city,
        "state": [CITIES[c][0] for c in city], "city_tier": tier,
        "membership": np.where(premium, "Premium", "Standard"),
    }), signup_idx


def make_orders(cust, signup_idx, rng):
    days, w = make_day_weights()
    cum = np.concatenate([[0.0], np.cumsum(w)])
    n_days = len(days)
    premium = (cust["membership"] == "Premium").to_numpy()
    tier = cust["city_tier"].to_numpy()
    propensity = rng.gamma(1.3, 1 / 1.3, len(cust))
    tier_factor = np.select([tier == "Tier 1", tier == "Tier 2"], [1.0, 0.95], 0.85)
    years = (n_days - signup_idx) / 365.25
    lam = BASE_ORDERS_PER_YEAR * propensity * tier_factor * np.where(premium, 1.5, 1.0) * years
    n_orders = rng.poisson(lam)
    cidx = np.repeat(np.arange(len(cust)), n_orders)
    u = cum[signup_idx[cidx]] + rng.random(len(cidx)) * (cum[n_days] - cum[signup_idx[cidx]])
    day_idx = np.searchsorted(cum, u, side="right") - 1
    date = days[day_idx.clip(0, n_days - 1)]

    age = cust["age"].to_numpy()[cidx]
    gender = cust["gender"].to_numpy()[cidx]
    prem = premium[cidx]
    tr = tier[cidx]
    n = len(cidx)

    # category: depends on age and gender
    logits = np.zeros((n, len(CATEGORIES)))
    for j, c in enumerate(CATEGORIES):
        logits[:, j] = (CAT_BASE[c] + CAT_AGE[c] * (age - 35) / 10
                        + np.where(gender == "Female", CAT_FEMALE[c], 0)
                        + np.where(gender == "Male", CAT_MALE[c], 0))
    cat_idx = softmax_choice(logits, rng)
    category = np.array(CATEGORIES)[cat_idx]

    # unit price: category level plus premium / tier / age shifts (log scale)
    te = TRUE_EFFECTS["log_unit_price"]
    mu = np.log([CAT_PRICE[c][0] for c in category])
    sd = np.array([CAT_PRICE[c][1] for c in category])
    shift = (te["premium"] * prem + te["tier_1"] * (tr == "Tier 1") + te["tier_2"] * (tr == "Tier 2")
             + te["age_per_year"] * (age - 35))
    unit_price = np.exp(mu + shift + rng.normal(0, 1, n) * sd).round(2)

    # discount: festive days and Premium members get a tilt towards bigger discounts
    festive = np.zeros(n, bool)
    for d in DIWALI:
        festive |= np.abs((date - d).days) <= 14
    festive |= (date.month == 1) & (date.day >= 20) & (date.day <= 26)
    festive |= (date.month == 8) & (date.day >= 8) & (date.day <= 15)
    tilt = np.where(festive, TRUE_EFFECTS["festive_discount_tilt_per_pct_point"], 0.0) + np.where(prem, 0.005, 0.0)
    dl = np.log(DISCOUNT_W)[None, :] + tilt[:, None] * DISCOUNTS[None, :]
    discount = DISCOUNTS[softmax_choice(dl, rng)]
    discount = np.minimum(discount, [CAT_MAX_DISCOUNT[c] for c in category])

    # quantity: 1 + Poisson, rate rises with discount
    qe = TRUE_EFFECTS["log_extra_items_rate"]
    rate = (np.array([CAT_QTY_LAMBDA[c] for c in category])
            * np.exp(qe["discount_per_pct_point"] * discount + qe["premium"] * prem))
    quantity = 1 + rng.poisson(rate)

    gross = unit_price * quantity
    discount_amount = (gross * discount / 100).round(2)
    order_value = (gross - discount_amount).round(2)

    # payment method and device
    pm = ["UPI", "Credit Card", "Debit Card", "Net Banking", "COD", "Wallet"]
    pl = np.tile([1.0, 0.2, 0.0, -0.8, 0.4, -1.0], (n, 1))
    pl[:, 0] += 0.2 * (tr == "Tier 1")
    pl[:, 1] += 0.3 * (tr == "Tier 1") - 0.4 * (tr == "Tier 3") + 0.3 * prem
    pl[:, 4] += -0.3 * (tr == "Tier 1") + 0.7 * (tr == "Tier 3") - 0.5 * prem
    payment = np.array(pm)[softmax_choice(pl, rng)]
    dv = ["Mobile App", "Mobile Web", "Desktop"]
    dl2 = np.tile([0.9, -0.3, 0.0], (n, 1))
    dl2[:, 0] += -0.015 * (age - 35) + 0.3 * prem
    dl2[:, 2] += 0.02 * (age - 35)
    device = np.array(dv)[softmax_choice(dl2, rng)]

    # order status
    cod = payment == "COD"
    cancelled = rng.random(n) < 0.03 + TRUE_EFFECTS["cod_extra_cancellation_probability"] * cod
    p_ret = (np.array([CAT_RETURN[c] for c in category]) * np.where(prem, 0.8, 1.0)
             * np.where(discount >= 30, 1.25, 1.0))
    returned = (~cancelled) & (rng.random(n) < p_ret)
    status = np.where(cancelled, "Cancelled", np.where(returned, "Returned", "Delivered"))

    orders = pd.DataFrame({
        "customer_id": cust["customer_id"].to_numpy()[cidx], "order_date": date,
        "product_category": category, "unit_price": unit_price, "quantity": quantity,
        "discount_pct": discount, "discount_amount": discount_amount, "order_value": order_value,
        "payment_method": payment, "device": device, "order_status": status,
    }).sort_values("order_date", kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", [f"ORD{i:07d}" for i in range(1, len(orders) + 1)])
    return orders


def inject_quality_issues(cust, orders, rng):
    """Add the kind of mess real exports contain; the notebook must find and fix it."""
    log = {}
    c, o = cust.copy(), orders.copy()
    c["signup_date"] = c["signup_date"].dt.strftime("%Y-%m-%d")
    o["order_date"] = o["order_date"].dt.strftime("%Y-%m-%d")

    # customers
    bang = c.index[c["city"] == "Bengaluru"]
    c.loc[rng.choice(bang, int(len(bang) * 0.4), replace=False), "city"] = "Bangalore"
    dl = c.index[c["city"] == "Delhi"]
    c.loc[rng.choice(dl, int(len(dl) * 0.25), replace=False), "city"] = "New Delhi"
    c.loc[rng.choice(c.index, 120, replace=False), "city"] += " "
    log["city_variants"] = int((c["city"].isin(["Bangalore", "New Delhi"]) | c["city"].str.endswith(" ")).sum())
    gi = rng.choice(c.index, 400, replace=False)
    c.loc[gi, "gender"] = c.loc[gi, "gender"].map({"Male": "M", "Female": "F", "Other": "Other"})
    log["gender_abbreviated"] = int(c["gender"].isin(["M", "F"]).sum())
    mi = rng.choice(c.index, 90, replace=False)
    c.loc[mi, "membership"] = c.loc[mi, "membership"].str.lower()
    c["age"] = c["age"].astype(float)
    c.loc[rng.choice(c.index, 180, replace=False), "age"] = np.nan
    c.loc[rng.choice(c.index, 8, replace=False), "age"] = rng.choice([0, 3, 150, 999], 8)
    log["age_missing_or_impossible"] = int(c["age"].isna().sum() + (c["age"] < 14).sum() + (c["age"] > 100).sum())
    dup_c = c.sample(15, random_state=SEED)
    c = pd.concat([c, dup_c], ignore_index=True)
    log["duplicate_customer_rows"] = 15

    # orders
    pi = rng.choice(o.index, 500, replace=False)
    o.loc[pi, "payment_method"] = o.loc[pi, "payment_method"].str.lower()
    ci = rng.choice(o.index, 250, replace=False)
    o.loc[ci, "product_category"] = o.loc[ci, "product_category"].str.upper() + " "
    log["payment_lowercase"] = 500
    log["category_upper_trailing_space"] = 250
    fi = rng.choice(o.index[(o["discount_pct"] > 0)], 40, replace=False)
    o["discount_pct"] = o["discount_pct"].astype(float)
    o.loc[fi, "discount_pct"] = o.loc[fi, "discount_pct"] / 100.0
    log["discount_as_fraction"] = 40
    mv = rng.choice(o.index, 160, replace=False)
    o.loc[mv, "order_value"] = np.nan
    log["order_value_missing"] = 160
    di = rng.choice(o.index, 70, replace=False)
    o.loc[di, "order_date"] = pd.to_datetime(o.loc[di, "order_date"]).dt.strftime("%d-%m-%Y")
    log["date_other_format"] = 70
    dup_o = o.sample(45, random_state=SEED)
    o = pd.concat([o, dup_o], ignore_index=True)
    log["duplicate_order_rows"] = 45
    return c, o, log


def main():
    rng = np.random.default_rng(SEED)
    cust, signup_idx = make_customers(rng)
    orders = make_orders(cust, signup_idx, rng)
    c_raw, o_raw, log = inject_quality_issues(cust, orders, rng)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    c_raw.to_csv(RAW_DIR / "customers_simulated.csv", index=False)
    o_raw.to_csv(RAW_DIR / "orders_simulated.csv", index=False)
    with open(RAW_DIR / "true_effects.json", "w") as f:
        json.dump(TRUE_EFFECTS, f, indent=2)
    print("customers", c_raw.shape, "orders", o_raw.shape)
    print("customers with >=1 order:", orders["customer_id"].nunique())
    print("premium share:", (cust["membership"] == "Premium").mean().round(3))
    print("status:", orders["order_status"].value_counts(normalize=True).round(3).to_dict())
    print("net revenue (Cr):", round(orders.loc[orders.order_status == "Delivered", "order_value"].sum() / 1e7, 2))
    print("AOV:", orders["order_value"].mean().round(0), "median", orders["order_value"].median())
    print("by year:", orders.groupby(orders.order_date.dt.year).size().to_dict())
    print(orders["product_category"].value_counts(normalize=True).round(3).to_dict())
    print("injected issues:", log)


if __name__ == "__main__":
    main()
