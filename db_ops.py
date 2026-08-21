"""
CRUD operations against the normalized Week 4 data schema.

Operates directly on the source-of-truth tables:
  customers_raw.csv   -- Customer entity
  service_visits.csv  -- ServiceVisit entity (FK: customer_id)

These are the tables defended in Discussion 4 / Week 4 Milestone. The
derived customers.csv (aggregated features + churn labels) and model.pkl
are NOT edited directly here -- they are refreshed by re-running
aggregate_features.py after a change, matching the "logical entity, not
a stored table" design decision documented in the Week 4 Milestone for
ChurnPrediction.
"""

import pandas as pd
from datetime import datetime, timedelta

CUSTOMERS_PATH = "customers_raw.csv"
VISITS_PATH = "service_visits.csv"
AUDIT_LOG_PATH = "audit_log.csv"


def _log_action(operation, entity, record_id, details=""):
    """
    Forensic readiness: append every CRUD operation to an audit trail before
    it modifies data. This does not prevent misuse, but it means every
    create/update/delete is timestamped and attributable to a specific
    record, supporting after-the-fact investigation if data is found to be
    wrong or missing.
    """
    entry = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "operation": operation,
        "entity": entity,
        "record_id": record_id,
        "details": details,
    }])
    try:
        existing = pd.read_csv(AUDIT_LOG_PATH)
        combined = pd.concat([existing, entry], ignore_index=True)
    except FileNotFoundError:
        combined = entry
    combined.to_csv(AUDIT_LOG_PATH, index=False)


# ---------- Customer CRUD ----------

def create_customer(customer_id, car_make, purchase_date, warranty_months=36):
    df = pd.read_csv(CUSTOMERS_PATH)
    if customer_id in df["customer_id"].values:
        raise ValueError(f"Customer {customer_id} already exists.")
    purchase_dt = datetime.strptime(purchase_date, "%Y-%m-%d")
    warranty_expiry = (purchase_dt + timedelta(days=warranty_months * 30)).date().isoformat()
    new_row = pd.DataFrame([{
        "customer_id": customer_id,
        "car_make": car_make,
        "purchase_date": purchase_date,
        "warranty_expiry": warranty_expiry,
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(CUSTOMERS_PATH, index=False)
    _log_action("CREATE", "Customer", customer_id, f"car_make={car_make}")
    return df[df["customer_id"] == customer_id].iloc[0]


def read_customer(customer_id):
    df = pd.read_csv(CUSTOMERS_PATH)
    match = df[df["customer_id"] == customer_id]
    return match.iloc[0] if not match.empty else None


def update_customer_warranty(customer_id, new_warranty_expiry):
    df = pd.read_csv(CUSTOMERS_PATH)
    if customer_id not in df["customer_id"].values:
        raise ValueError(f"Customer {customer_id} not found.")
    df.loc[df["customer_id"] == customer_id, "warranty_expiry"] = new_warranty_expiry
    df.to_csv(CUSTOMERS_PATH, index=False)
    _log_action("UPDATE", "Customer", customer_id, f"warranty_expiry={new_warranty_expiry}")
    return df[df["customer_id"] == customer_id].iloc[0]


def delete_customer(customer_id, cascade=True):
    df = pd.read_csv(CUSTOMERS_PATH)
    if customer_id not in df["customer_id"].values:
        raise ValueError(f"Customer {customer_id} not found.")
    df = df[df["customer_id"] != customer_id]
    df.to_csv(CUSTOMERS_PATH, index=False)
    deleted_visits = 0
    if cascade:
        visits = pd.read_csv(VISITS_PATH)
        deleted_visits = (visits["customer_id"] == customer_id).sum()
        visits = visits[visits["customer_id"] != customer_id]
        visits.to_csv(VISITS_PATH, index=False)
    _log_action("DELETE", "Customer", customer_id, f"cascaded_visits_deleted={deleted_visits}")
    return deleted_visits


# ---------- ServiceVisit CRUD ----------

def create_visit(customer_id, visit_date, amount, service_type):
    customers = pd.read_csv(CUSTOMERS_PATH)
    if customer_id not in customers["customer_id"].values:
        raise ValueError(f"Cannot add visit: customer {customer_id} does not exist (FK constraint).")
    visits = pd.read_csv(VISITS_PATH)
    next_num = len(visits) + 1
    visit_id = f"V-{next_num:06d}"
    while visit_id in visits["visit_id"].values:
        next_num += 1
        visit_id = f"V-{next_num:06d}"
    new_row = pd.DataFrame([{
        "visit_id": visit_id,
        "customer_id": customer_id,
        "visit_date": visit_date,
        "amount": amount,
        "service_type": service_type,
    }])
    visits = pd.concat([visits, new_row], ignore_index=True)
    visits.to_csv(VISITS_PATH, index=False)
    _log_action("CREATE", "ServiceVisit", visit_id, f"customer_id={customer_id}, amount={amount}")
    return visits[visits["visit_id"] == visit_id].iloc[0]


def read_visits(customer_id):
    visits = pd.read_csv(VISITS_PATH)
    return visits[visits["customer_id"] == customer_id].sort_values("visit_date", ascending=False)


def update_visit(visit_id, amount=None, service_type=None):
    visits = pd.read_csv(VISITS_PATH)
    if visit_id not in visits["visit_id"].values:
        raise ValueError(f"Visit {visit_id} not found.")
    if amount is not None:
        visits.loc[visits["visit_id"] == visit_id, "amount"] = amount
    if service_type is not None:
        visits.loc[visits["visit_id"] == visit_id, "service_type"] = service_type
    visits.to_csv(VISITS_PATH, index=False)
    _log_action("UPDATE", "ServiceVisit", visit_id, f"amount={amount}, service_type={service_type}")
    return visits[visits["visit_id"] == visit_id].iloc[0]


def delete_visit(visit_id):
    visits = pd.read_csv(VISITS_PATH)
    if visit_id not in visits["visit_id"].values:
        raise ValueError(f"Visit {visit_id} not found.")
    visits = visits[visits["visit_id"] != visit_id]
    visits.to_csv(VISITS_PATH, index=False)
    _log_action("DELETE", "ServiceVisit", visit_id)
    return True
