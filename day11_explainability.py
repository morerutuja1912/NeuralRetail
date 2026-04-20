import pandas as pd
import numpy as np
import shap
import xgboost as xgb
import os

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("C:/NeuralRetail/data/processed/silver_data.csv")

df = df.dropna()

# ======================
# DATE FIX
# ======================
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
elif "InvoiceDate" in df.columns:
    df["date"] = pd.to_datetime(df["InvoiceDate"])

# ======================
# FEATURE ENGINEERING (RFM)
# ======================
df = df.sort_values("date")

df["Recency"] = (df["date"].max() - df["date"]).dt.days
df["Frequency"] = df["Quantity"].rolling(3).count().fillna(1)
df["Monetary"] = df["Quantity"].rolling(3).sum().fillna(0)

df["rolling_mean"] = df["Quantity"].rolling(5).mean().fillna(0)
df["rolling_std"] = df["Quantity"].rolling(5).std().fillna(0)

# ======================
# TARGET
# ======================
df["churn"] = (df["Recency"] > df["Recency"].median()).astype(int)

features = ["Recency", "Frequency", "Monetary", "rolling_mean", "rolling_std"]

X = df[features]
y = df["churn"]

# ======================
# TRAIN XGBOOST
# ======================
model = xgb.XGBClassifier(n_estimators=50, max_depth=3)
model.fit(X, y)

print(" Model trained")

# ======================
# SHAP EXPLAINER
# ======================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# ======================
# GLOBAL IMPORTANCE
# ======================
importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": features,
    "importance": importance
}).sort_values(by="importance", ascending=False)

print("\n Feature Importance:")
print(importance_df)

# ======================
# LOCAL EXPLANATION (1 SAMPLE)
# ======================
sample_index = 0
sample_shap = shap_values[sample_index]

local_df = pd.DataFrame({
    "feature": features,
    "shap_value": sample_shap
}).sort_values(by="shap_value", ascending=False)

print("\n Local Explanation (Sample 0):")
print(local_df)

# ======================
# SAVE OUTPUTS
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

importance_df.to_csv("C:/NeuralRetail/outputs/shap_feature_importance.csv", index=False)
local_df.to_csv("C:/NeuralRetail/outputs/shap_local_explanation.csv", index=False)

print("\n SHAP files saved successfully")
