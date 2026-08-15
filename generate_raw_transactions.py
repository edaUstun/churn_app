"""
Generates the RAW, normalized data described in the Week 4 Data Schema
(Discussion 4): a Customer table and a separate ServiceVisit table, linked
one-to-many by customer_id. This replaces the earlier flat/pre-aggregated
customers.csv with the actual normalized source tables -- aggregation into
model-ready features now happens as its own explicit SQL step
(aggregate_features.py), matching the "SQL and Excel for data cleaning and
churn-risk feature engineering" step described in the Week 1/2 Milestones.

Tables produced:
  customers_raw.csv   -- customer_id, car_make, purchase_date, warranty_expiry
  service_visits.csv  -- visit_id, customer_id (FK), visit_date, amount, service_type
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N = 600
REFERENCE_DATE = datetime(2026, 8, 1)
MAKES = ["Honda", "Toyota", "Ford", "Chevrolet", "Nissan"]
SERVICE_TYPES = ["Oil Change", "Tire Rotation", "Brake Service", "Inspection", "General Repair"]

customers = []
visits = []
visit_id_counter = 1

for i in range(N):
    customer_id = f"CUST-{10000 + i}"
    car_make = np.random.choice(MAKES, p=[0.28, 0.28, 0.18, 0.15, 0.11])
    purchase_date = REFERENCE_DATE - timedelta(days=int(np.random.uniform(200, 1400)))
    warranty_expiry = purchase_date + timedelta(days=36 * 30)
    warranty_expired = warranty_expiry < REFERENCE_DATE

    customers.append({
        "customer_id": customer_id,
        "car_make": car_make,
        "purchase_date": purchase_date.date().isoformat(),
        "warranty_expiry": warranty_expiry.date().isoformat(),
    })

    # latent loyalty drives how many visits and how recent the last one is --
    # this lives only in the generator, never stored as a column, so the
    # model has to learn it indirectly from ServiceVisit rows (no leakage).
    loyalty = np.random.beta(2, 2)
    if warranty_expired:
        loyalty -= 0.25

    total_visits = max(1, int(np.random.poisson(3 + loyalty * 6)))
    days_since_last = int(np.clip(np.random.exponential(scale=(1 - loyalty) * 400 + 40), 5, 900))
    last_visit_date = REFERENCE_DATE - timedelta(days=days_since_last)

    # spread the remaining visits backward in time from the last visit
    visit_dates = [last_visit_date]
    cursor = last_visit_date
    for _ in range(total_visits - 1):
        gap = int(np.random.uniform(60, 200))
        cursor = cursor - timedelta(days=gap)
        if cursor < purchase_date:
            break
        visit_dates.append(cursor)

    for vd in visit_dates:
        amount = round(max(30, np.random.normal(180 + loyalty * 120, 40)), 2)
        visits.append({
            "visit_id": f"V-{visit_id_counter:06d}",
            "customer_id": customer_id,
            "visit_date": vd.date().isoformat(),
            "amount": amount,
            "service_type": np.random.choice(SERVICE_TYPES),
        })
        visit_id_counter += 1

customers_df = pd.DataFrame(customers)
visits_df = pd.DataFrame(visits)

customers_df.to_csv("customers_raw.csv", index=False)
visits_df.to_csv("service_visits.csv", index=False)

print(f"customers_raw.csv  -> {len(customers_df)} customers")
print(f"service_visits.csv -> {len(visits_df)} visit records "
      f"({len(visits_df) / len(customers_df):.1f} visits/customer avg)")
