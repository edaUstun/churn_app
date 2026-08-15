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

st.set_page_config(page_title="Dealership Churn Risk", page_icon=None, layout="centered")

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
page = st.sidebar.radio("Go to", ["Customer lookup", "Manager dashboard"])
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
else:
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
