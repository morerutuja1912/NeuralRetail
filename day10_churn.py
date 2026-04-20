import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import xgboost as xgb
import lightgbm as lgb

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("C:/NeuralRetail/data/processed/silver_data.csv")

# ======================
# BASIC CLEANING
# ======================
df = df.dropna()

# Ensure date column
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
elif "InvoiceDate" in df.columns:
    df["date"] = pd.to_datetime(df["InvoiceDate"])

# ======================
# FEATURE ENGINEERING (RFM)
# ======================
df = df.sort_values("date")

df["Recency"] = (df["date"].max() - df["date"]).dt.days
df["Frequency"] = df.groupby("CustomerID")["Quantity"].transform("count") if "CustomerID" in df.columns else 1
df["Monetary"] = df.groupby("CustomerID")["Quantity"].transform("sum") if "CustomerID" in df.columns else df["Quantity"]

# Additional features
df["rolling_mean"] = df["Quantity"].rolling(5).mean().fillna(0)
df["rolling_std"] = df["Quantity"].rolling(5).std().fillna(0)

# ======================
# CREATE TARGET (CHURN)
# ======================
# Simple logic: high recency = churn
df["churn"] = (df["Recency"] > df["Recency"].median()).astype(int)

# ======================
# FINAL FEATURES
# ======================
features = ["Recency", "Frequency", "Monetary", "rolling_mean", "rolling_std"]

X = df[features]
y = df["churn"]

# ======================
# TRAIN TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# CLASS IMBALANCE HANDLING
# ======================
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

# ======================
# MODEL 1: XGBOOST
# ======================
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

# ======================
# MODEL 2: LIGHTGBM
# ======================
lgb_model = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1
)

lgb_model.fit(X_train, y_train)

# ======================
# MODEL 3: RANDOM FOREST
# ======================
rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)

# ======================
# GET PREDICTIONS (OOF STYLE SIMPLIFIED)
# ======================
xgb_pred = xgb_model.predict_proba(X_test)[:, 1]
lgb_pred = lgb_model.predict_proba(X_test)[:, 1]
rf_pred = rf_model.predict_proba(X_test)[:, 1]

# ======================
# STACKING (META MODEL)
# ======================
stack_X = np.column_stack((xgb_pred, lgb_pred, rf_pred))

meta_model = LogisticRegression()
meta_model.fit(stack_X, y_test)

final_pred_prob = meta_model.predict_proba(stack_X)[:, 1]

# ======================
# EVALUATION
# ======================
auc = roc_auc_score(y_test, final_pred_prob)

print("\nAUC-ROC:", auc)

# Apply threshold = 0.35
final_pred = (final_pred_prob > 0.35).astype(int)

print("\n Classification Report:")
print(classification_report(y_test, final_pred))

# ======================
# SAVE OUTPUT
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

output = pd.DataFrame({
    "actual": y_test.values,
    "churn_prob": final_pred_prob,
    "churn_pred": final_pred
})

output.to_csv("C:/NeuralRetail/outputs/day10_churn_predictions.csv", index=False)

print("\nFile saved: day10_churn_predictions.csv")
