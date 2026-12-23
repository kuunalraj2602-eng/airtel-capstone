import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("outputs/subscriber_features.csv")

# drop id and leakage columns
drop_cols = ["subscriber_id", "cancellation_reason", "retention_offer_declined", "churned"]
X = df.drop(columns=drop_cols)
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cat_cols = ["line", "contract"]
num_cols = [c for c in X.columns if c not in cat_cols]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
])

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)
}

comp_rows = []
best_name = None
best_auc = -1
best_probs = None

for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    comp_rows.append({
        "model": name,
        "roc_auc": round(float(auc), 4),
        "precision_0_5": round(float(prec), 4),
        "recall_0_5": round(float(rec), 4),
        "f1_0_5": round(float(f1), 4)
    })

    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_probs = probs

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv("outputs/model_comparison.csv", index=False)
print(comp_df)

# find best threshold for business cost (FN = 2500, FP = 300)
thresh_rows = []
best_th = 0.5
min_cost = 1e18

for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
    p_th = (best_probs >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p_th).ravel()
    cost = int(fn * 2500 + fp * 300)
    prec = precision_score(y_test, p_th, zero_division=0)
    rec = recall_score(y_test, p_th, zero_division=0)
    f1 = f1_score(y_test, p_th, zero_division=0)
    thresh_rows.append({
        "threshold": float(th),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "total_cost_inr": cost
    })
    if cost < min_cost:
        min_cost = cost
        best_th = float(th)

th_df = pd.DataFrame(thresh_rows)
th_df.to_csv("outputs/threshold_analysis.csv", index=False)

# save test predictions with best model
test_out = df.loc[X_test.index, ["subscriber_id", "churned"]].copy()
test_out["churn_prob"] = np.round(best_probs, 4)
test_out["predicted_churn"] = (best_probs >= best_th).astype(int)
test_out.to_csv("outputs/churn_predictions.csv", index=False)

summary = {
    "best_model": best_name,
    "best_roc_auc": round(float(best_auc), 4),
    "optimal_threshold": best_th,
    "min_business_cost_inr": int(min_cost),
    "test_size": int(len(y_test))
}
with open("outputs/model_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("best:", summary)
