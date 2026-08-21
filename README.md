# Post-Warranty Customer Churn Prediction (IT-599 Capstone Prototype)

Predicts which dealership service customers are likely to churn after their
factory warranty expires, and gives service managers a lookup-to-action tool
to intervene before they leave. Built for Option 2 (Accelerated Prototyping).

## Data pipeline (now matches the Week 4 Data Schema)

This app follows the normalized schema defended in Discussion 4: a
**Customer** table and a separate **ServiceVisit** table (one row per visit,
linked by `customer_id` as a foreign key), rather than a flat table with
pre-aggregated columns.

| File | Purpose |
|---|---|
| `generate_raw_transactions.py` | Creates the two normalized raw tables: `customers_raw.csv` (customer_id, car_make, purchase_date, warranty_expiry) and `service_visits.csv` (visit_id, customer_id FK, visit_date, amount, service_type) -- one row per visit, standing in for the real Kaggle dataset per the Week 1/2 Assumptions. |
| `aggregate_features.py` | The actual **SQL data-prep step** promised in the Week 1/2 Milestones. Loads both raw tables into SQLite and runs a real SQL `JOIN` + `GROUP BY` query to compute recency (`days_since_last_service`), frequency (`total_visits`), and monetary (`avg_spend`) -- the RFM-style features validated in Discussion 3 (Bagul et al., 2021). Outputs `customers.csv`, the model-ready feature table. |
| `train_model.py` | Trains a Random Forest classifier on the aggregated features and tunes the decision threshold to prioritize recall over precision, per the Week 2 KPI rationale. Currently reaches ~86% recall (target: >=75%). |
| `app.py` | The Streamlit app -- Customer Lookup, Risk Score, and Manager Dashboard screens, matching the Week 3 wireframes. Reads `customers.csv`, so it did not need to change when the underlying data pipeline became normalized. |

## Run it locally

```bash
pip install -r requirements.txt
python generate_raw_transactions.py   # creates customers_raw.csv + service_visits.csv
python aggregate_features.py          # SQL step -> customers.csv
python train_model.py                 # trains model.pkl
streamlit run app.py
```

All generated files are already included, so `streamlit run app.py` alone is
enough to try it immediately.

## Why this matters for the capstone narrative

- **Week 1/2** promised SQL would be used for data cleaning and feature
  engineering -- `aggregate_features.py` is that step, implemented with a
  real SQL query rather than described only in prose.
- **Week 4 (Discussion 4)** argued that a normalized `ServiceVisit` table is
  the single source of truth for recency/frequency, and that collapsing it
  into repeating columns would break the churn calculation. The raw tables
  now reflect that design directly.
- **Discussion 3 (RFM)** and **Week 2 KPIs** (>=75% recall, 60-day lead time)
  are still the model's targets -- the pipeline changed, the goals did not.

## Security controls (Prototype v2, Week 6)

- **Access control**: the app requires a password before any screen is shown
  (`app.py`). This directly addresses the top risk identified in Discussion 6
  -- an unauthenticated public URL that anyone could use to edit or delete
  real data. To run locally, create `.streamlit/secrets.toml` with:
  ```toml
  app_password = "your-chosen-password"
  ```
  If no secrets file is present, the app falls back to a default password
  (`changeme`) -- change this before deploying publicly.
- **Input validation**: Create forms reject empty or malformed customer IDs
  and non-positive visit amounts server-side, before any data is written,
  per OWASP Foundation (2010) guidance that client-side checks alone are not
  a security control.
- **Forensic readiness**: every Create, Update, and Delete operation is
  appended to `audit_log.csv` with a timestamp, operation type, entity, and
  record ID (see `db_ops.py`, `_log_action`).

## Deploy for free (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Go to share.streamlit.io, sign in with GitHub.
3. Click "New app", select the repo and `app.py` as the entry point.
4. Deploy -- you'll get a shareable public link at no cost, matching the
   zero-budget constraint from Week 1/2.

## Scope notes (per Week 2 Scope Definition)

- The "Send reminder" button is **simulated** -- it does not send a real
  SMS or email, matching the explicit out-of-scope item from Discussion 2
  and the Week 2 Milestone.
- This prototype uses a synthetic dataset in place of the real Kaggle
  "Car Sales Data" set, consistent with the Week 2 Assumptions (no access
  to proprietary dealership records).
- Swap `customers_raw.csv` / `service_visits.csv` for real cleaned data and
  re-run `aggregate_features.py` + `train_model.py` to use this on actual
  data -- `app.py` does not need to change, as long as the same feature
  columns are present in the final `customers.csv`.
