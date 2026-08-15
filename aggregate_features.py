"""
Aggregates the normalized Customer / ServiceVisit tables (Discussion 4 schema)
into the flat, model-ready feature table using real SQL -- this is the
"SQL for data cleaning and churn-risk feature engineering" step described in
the Week 1/2 Milestones, now actually implemented rather than just planned.

Input:  customers_raw.csv, service_visits.csv (normalized, one row per visit)
Output: customers.csv (one row per customer, with engineered features --
        same schema train_model.py and app.py already expect, so nothing
        downstream needs to change)
"""

import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime

REFERENCE_DATE = "2026-08-01"

customers_raw = pd.read_csv("customers_raw.csv")
visits = pd.read_csv("service_visits.csv")

conn = sqlite3.connect(":memory:")
customers_raw.to_sql("customers", conn, index=False)
visits.to_sql("service_visits", conn, index=False)

# Real SQL aggregation: recency (days since last visit), frequency (visit
# count), and monetary (average spend) -- the RFM-style features validated
# as an industry-standard practice in Discussion 3 (Bagul et al., 2021).
query = f"""
SELECT
    c.customer_id,
    c.car_make,
    c.purchase_date,
    CASE WHEN c.warranty_expiry < '{REFERENCE_DATE}' THEN 1 ELSE 0 END AS warranty_expired,
    CAST(julianday('{REFERENCE_DATE}') - julianday(MAX(v.visit_date)) AS INTEGER) AS days_since_last_service,
    COUNT(v.visit_id) AS total_visits,
    ROUND(AVG(v.amount), 2) AS avg_spend
FROM customers c
JOIN service_visits v ON v.customer_id = c.customer_id
GROUP BY c.customer_id, c.car_make, c.purchase_date, c.warranty_expiry
"""

df = pd.read_sql_query(query, conn)
conn.close()

# Churn label: probabilistic FUTURE outcome (kept out of the SQL step on
# purpose -- in a real system this would come from a later time window,
# not from the same aggregation that produces the predictive features).
np.random.seed(42)
loyalty_proxy = 1 - (df["days_since_last_service"] / df["days_since_last_service"].max())
logit = (
    -1.2
    + (df["days_since_last_service"] / 200) * 1.1
    + df["warranty_expired"] * 1.4
    - loyalty_proxy * 1.6
    - (df["total_visits"] / 10) * 0.6
)
churn_prob = np.clip(1 / (1 + np.exp(-logit)) + np.random.normal(0, 0.12, len(df)), 0.03, 0.97)
df["churned"] = (np.random.random(len(df)) < churn_prob).astype(int)

df.to_csv("customers.csv", index=False)

print(f"Aggregated {len(visits)} raw visit records for {len(df)} customers via SQL.")
print(f"Churn rate: {df['churned'].mean():.1%}")
print(df.head(3).to_string(index=False))
