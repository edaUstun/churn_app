"""
Trains the churn-risk classification model (Week 2 Objective: Model
Performance -- target >=75% recall) and saves it for the Streamlit app.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, accuracy_score

df = pd.read_csv("customers.csv")

# Feature engineering (mirrors the Week 2 Scope Definition acceptance criteria:
# at least 3 engineered churn-risk features)
df["warranty_expired"] = df["warranty_expired"].astype(int)
features = ["days_since_last_service", "total_visits", "avg_spend", "warranty_expired"]
X = df[features]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, max_depth=6, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

# Lower the decision threshold below the default 0.5 to prioritize recall over
# precision, per the Week 2 rationale: a missed churner (false negative) is more
# costly than an unnecessary reminder (false positive).
probs = model.predict_proba(X_test)[:, 1]
threshold = 0.35
y_pred = (probs >= threshold).astype(int)

recall = recall_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print(f"Decision threshold: {threshold}")
print(f"Recall:    {recall:.2%}  (Week 2 target: >= 75%)")
print(f"Precision: {precision:.2%}")
print(f"Accuracy:  {accuracy:.2%}")

importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importances:")
print(importances)

with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "features": features, "threshold": threshold,
                 "recall": recall, "precision": precision,
                 "importances": importances.to_dict()}, f)

print("\nSaved model.pkl")
