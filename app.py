"""
Post-Warranty Customer Churn Prediction -- Streamlit prototype
Capstone: IT-599, Eda Ustun

Implements the three core screens validated in the Week 3 wireframes:
  1. Customer Lookup
  2. Risk Score screen
  3. Manager Dashboard

Churn definition (Week 1/2): no recorded transaction within 12 months of a
reference date. Model target (Week 2 Objective 2): >=75% recall, with a
60-day predictive lead time so managers have time to intervene.
"""

import pickle
import pandas as pd
import streamlit as st
import db_ops as db

st.set_page_config(page_title="Dealership Churn Risk", page_icon=None, layout="centered")

# ---------- Access control (Prototype v2) ----------
# Addresses the top risk identified in Discussion 6: the app previously had no
# login requirement on its public URL. This is a lightweight gate appropriate
# for a single-role prototype (OWASP Foundation, 2010) -- it is not a
# production-grade identity system, but it closes the "anyone with the link"
# gap while keeping friction minimal for the one Service Manager role.
APP_PASSWORD = st.secrets.get("app_password", "changeme") if hasattr(st, "secrets") else "changeme"

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("Dealership Churn Risk -- Sign in")
    st.caption("Service Manager access only. Contact your administrator for the password.")
    entered = st.text_input("Password", type="password")
    if st.button("Sign in"):
        if entered == APP_PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

# ---------- Load data + model ----------
@st.cache_data
def load_data():
    df = pd.read_csv("customers.csv")
    df["warranty_expired"] = df["warranty_expired"].astype(int)
    return df

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

df = load_data()
bundle = load_model()
model, features, threshold = bundle["model"], bundle["features"], bundle["threshold"]

# score every customer once
probs = model.predict_proba(df[features])[:, 1]
df["risk_score"] = (probs * 100).round(0).astype(int)
df["at_risk"] = probs >= threshold


def risk_bucket(score):
    if score >= 60:
        return "High risk"
    elif score >= 30:
        return "Medium risk"
    return "Low risk"


df["risk_bucket"] = df["risk_score"].apply(risk_bucket)

if "selected_customer" not in st.session_state:
    st.session_state.selected_customer = None
if "reminder_sent" not in st.session_state:
    st.session_state.reminder_sent = {}

# ---------- Sidebar navigation ----------
page = st.sidebar.radio("Go to", ["Customer lookup", "Manager dashboard", "Manage records"])
st.sidebar.markdown("---")
if st.sidebar.button("Sign out"):
    st.session_state.authenticated = False
    st.rerun()
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Model recall: {bundle['recall']:.0%} "
    f"(target >= 75%)  \nPrecision: {bundle['precision']:.0%}"
)
st.sidebar.caption("Churn rule: no service visit in the last 12 months")

# =========================================================
# SCREEN 1 + 2: Customer lookup and risk score
# =========================================================
if page == "Customer lookup":
    st.title("Customer churn lookup")

    customer_id = st.text_input("Customer ID", placeholder="e.g. CUST-10087")
    col_a, col_b = st.columns([1, 3])
    with col_a:
        search_clicked = st.button("Search", type="primary")

    if search_clicked and customer_id:
        match = df[df["customer_id"].str.lower() == customer_id.strip().lower()]
        if match.empty:
            st.error("No customer found with that ID. Try one from the table below.")
        else:
            st.session_state.selected_customer = customer_id.strip()

    st.markdown("---")
    st.caption("Recent / sample lookups")
    sample = df.sample(5, random_state=1)[["customer_id", "risk_bucket", "risk_score"]]
    st.dataframe(sample, hide_index=True, use_container_width=True)

    # ---- Screen 2: risk detail ----
    if st.session_state.selected_customer:
        cust_id = st.session_state.selected_customer
        row = df[df["customer_id"] == cust_id]
        if not row.empty:
            row = row.iloc[0]
            st.markdown("---")
            st.subheader(cust_id)

            score = int(row["risk_score"])
            bucket = row["risk_bucket"]
            color = "red" if bucket == "High risk" else ("orange" if bucket == "Medium risk" else "green")
            st.markdown(f"**Churn risk:** :{color}[{score}% -- {bucket}]")

            st.caption("Top drivers")
            st.write(f"Days since last service: **{int(row['days_since_last_service'])}**")
            st.progress(min(int(row["days_since_last_service"]) / 400, 1.0))

            st.write(f"Total visits on record: **{int(row['total_visits'])}**")
            st.progress(min(int(row["total_visits"]) / 12, 1.0))

            warranty_txt = "Expired" if row["warranty_expired"] else "Active"
            st.write(f"Warranty status: **{warranty_txt}**")
            st.progress(1.0 if row["warranty_expired"] else 0.2)

            if st.button("Send reminder"):
                st.session_state.reminder_sent[cust_id] = True

            if st.session_state.reminder_sent.get(cust_id):
                st.success(f"Reminder sent to {cust_id} (simulated -- no live SMS/email integration in this prototype, per Week 2 scope).")

# =========================================================
# SCREEN 3: Manager dashboard
# =========================================================
elif page == "Manager dashboard":
    st.title("At-risk customers")

    counts = df["risk_bucket"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("High risk", int(counts.get("High risk", 0)))
    c2.metric("Medium risk", int(counts.get("Medium risk", 0)))
    c3.metric("Low risk", int(counts.get("Low risk", 0)))

    st.markdown("---")

    make_filter = st.multiselect("Filter by make", sorted(df["car_make"].unique()), default=[])
    bucket_filter = st.multiselect(
        "Filter by risk level", ["High risk", "Medium risk", "Low risk"], default=[]
    )

    view = df.copy()
    if make_filter:
        view = view[view["car_make"].isin(make_filter)]
    if bucket_filter:
        view = view[view["risk_bucket"].isin(bucket_filter)]

    view = view.sort_values("risk_score", ascending=False)
    st.dataframe(
        view[["customer_id", "car_make", "days_since_last_service", "risk_score", "risk_bucket"]]
        .rename(columns={
            "customer_id": "Customer",
            "car_make": "Make",
            "days_since_last_service": "Days since last visit",
            "risk_score": "Risk score",
            "risk_bucket": "Risk level",
        }),
        hide_index=True,
        use_container_width=True,
        height=400,
    )

    st.caption(
        "Select a customer ID above, then use Customer lookup in the sidebar "
        "to view their full risk breakdown and send a reminder."
    )

# =========================================================
# SCREEN 4: Manage Records (CRUD against Week 4 schema)
# =========================================================
else:
    st.title("Manage records")
    st.caption("Create, read, update, and delete against the normalized Week 4 schema "
               "(customers_raw.csv, service_visits.csv). Changes here do not retrain the "
               "model automatically -- see the note at the bottom of this page.")

    entity = st.radio("Entity", ["Customer", "Service Visit"], horizontal=True)

    if entity == "Customer":
        tab_create, tab_view, tab_update, tab_delete = st.tabs(
            ["Create", "View", "Update warranty", "Delete"]
        )

        with tab_create:
            st.subheader("Create customer")
            new_id = st.text_input("New customer ID", key="c_create_id")
            new_make = st.selectbox("Car make", ["Honda", "Toyota", "Ford", "Chevrolet", "Nissan"])
            new_purchase = st.date_input("Purchase date", key="c_create_date")
            if st.button("Create customer"):
                # Server-side input validation (OWASP Foundation, 2010): reject
                # malformed IDs before they ever reach the CSV, rather than
                # relying on the UI alone to prevent bad data.
                if not new_id or not new_id.strip():
                    st.error("Customer ID cannot be empty.")
                elif not new_id.strip().upper().startswith("CUST-"):
                    st.error("Customer ID must follow the format CUST-##### (e.g., CUST-10432).")
                else:
                    try:
                        row = db.create_customer(new_id.strip(), new_make, str(new_purchase))
                        st.success(f"Created {new_id}. Warranty expires {row['warranty_expiry']}.")
                    except ValueError as e:
                        st.error(str(e))

        with tab_view:
            st.subheader("View customer")
            view_id = st.text_input("Customer ID to view", key="c_view_id")
            if st.button("Look up"):
                row = db.read_customer(view_id)
                if row is None:
                    st.error("Not found.")
                else:
                    st.write(row)
                    st.dataframe(db.read_visits(view_id), hide_index=True)

        with tab_update:
            st.subheader("Update warranty expiry")
            upd_id = st.text_input("Customer ID to update", key="c_upd_id")
            new_expiry = st.date_input("New warranty expiry date", key="c_upd_date")
            if st.button("Update warranty"):
                try:
                    row = db.update_customer_warranty(upd_id, str(new_expiry))
                    st.success(f"Updated {upd_id}. New warranty_expiry: {row['warranty_expiry']}.")
                except ValueError as e:
                    st.error(str(e))

        with tab_delete:
            st.subheader("Delete customer")
            st.caption("This cascades to delete all of this customer's service visits.")
            del_id = st.text_input("Customer ID to delete", key="c_del_id")
            confirm = st.checkbox("I understand this cannot be undone")
            if st.button("Delete customer", disabled=not confirm):
                try:
                    n = db.delete_customer(del_id)
                    st.success(f"Deleted {del_id} and {n} associated visit(s).")
                except ValueError as e:
                    st.error(str(e))

    else:
        tab_create, tab_view, tab_update, tab_delete = st.tabs(
            ["Create", "View", "Update", "Delete"]
        )

        with tab_create:
            st.subheader("Create service visit")
            v_cust = st.text_input("Customer ID", key="v_create_cust")
            v_date = st.date_input("Visit date", key="v_create_date")
            v_amount = st.number_input("Amount ($)", min_value=0.0, step=5.0)
            v_type = st.selectbox("Service type", ["Oil Change", "Tire Rotation", "Brake Service", "Inspection", "General Repair"])
            if st.button("Create visit"):
                if not v_cust or not v_cust.strip():
                    st.error("Customer ID cannot be empty.")
                elif v_amount <= 0:
                    st.error("Amount must be greater than $0.")
                else:
                    try:
                        row = db.create_visit(v_cust.strip(), str(v_date), v_amount, v_type)
                        st.success(f"Created visit {row['visit_id']} for {v_cust}.")
                    except ValueError as e:
                        st.error(str(e))

        with tab_view:
            st.subheader("View visits for a customer")
            view_cust = st.text_input("Customer ID", key="v_view_cust")
            if st.button("Show visits"):
                st.dataframe(db.read_visits(view_cust), hide_index=True)

        with tab_update:
            st.subheader("Update a visit")
            upd_visit_id = st.text_input("Visit ID (e.g., V-000123)", key="v_upd_id")
            upd_amount = st.number_input("New amount ($)", min_value=0.0, step=5.0, key="v_upd_amount")
            if st.button("Update visit"):
                try:
                    row = db.update_visit(upd_visit_id, amount=upd_amount)
                    st.success(f"Updated {upd_visit_id}. New amount: ${row['amount']}.")
                except ValueError as e:
                    st.error(str(e))

        with tab_delete:
            st.subheader("Delete a visit")
            st.caption("Use this to correct duplicate or erroneous entries.")
            del_visit_id = st.text_input("Visit ID to delete", key="v_del_id")
            if st.button("Delete visit"):
                try:
                    db.delete_visit(del_visit_id)
                    st.success(f"Deleted {del_visit_id}.")
                except ValueError as e:
                    st.error(str(e))

    st.divider()
    st.info(
        "Note: risk scores shown on the Customer Lookup and Manager Dashboard screens "
        "are computed from customers.csv, which is refreshed by re-running "
        "aggregate_features.py after data changes. This prototype does not auto-recompute "
        "on every edit -- documented as a known limitation in the Prototype v1 build-vs-design "
        "comparison."
    )