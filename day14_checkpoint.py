import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_percentage_error, roc_auc_score

# ======================
# LOAD FILES
# ======================
forecast_file = "C:/NeuralRetail/outputs/day9_ensemble.csv"
churn_file = "C:/NeuralRetail/outputs/day10_churn_predictions.csv"

# Check existence
if not os.path.exists(forecast_file):
    raise FileNotFoundError("Run Day 9 first")

if not os.path.exists(churn_file):
    raise FileNotFoundError("Run Day 10 first")

forecast_df = pd.read_csv(forecast_file)
churn_df = pd.read_csv(churn_file)

# ======================
# VALIDATION METRICS
# ======================
mape = mean_absolute_percentage_error(
    forecast_df["actual"], forecast_df["ensemble"]
)

auc = roc_auc_score(
    churn_df["actual"], churn_df["churn_prob"]
)

print("\n MODEL METRICS")
print("MAPE:", mape)
print("AUC:", auc)

# ======================
# VALIDATION GATE
# ======================
mape_pass = mape <= 0.10
auc_pass = auc >= 0.90

print("\n VALIDATION STATUS")
print("Forecast Model (MAPE ≤ 10%):", mape_pass)
print("Churn Model (AUC ≥ 0.90):", auc_pass)

# ======================
# CHAMPION vs CHALLENGER
# ======================
# Simulate old model performance
old_mape = 0.15
old_auc = 0.85

improvement_mape = (old_mape - mape) / old_mape
improvement_auc = (auc - old_auc) / old_auc

print("\n IMPROVEMENT")
print("MAPE Improvement:", improvement_mape)
print("AUC Improvement:", improvement_auc)

champion = False

if improvement_mape >= 0.05 and improvement_auc >= 0.05:
    champion = True

print("\n Champion Model Selected:", champion)

# ======================
# "MODEL REGISTRY" SIMULATION
# ======================
status = "Staging"

if champion and mape_pass and auc_pass:
    status = "Production"

print("\n Model Status:", status)

# ======================
# WEEKLY REPORT
# ======================
report = pd.DataFrame({
    "MAPE": [mape],
    "AUC": [auc],
    "MAPE_pass": [mape_pass],
    "AUC_pass": [auc_pass],
    "Improvement_MAPE": [improvement_mape],
    "Improvement_AUC": [improvement_auc],
    "Final_Status": [status]
})

# ======================
# SAVE REPORT
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

report.to_csv("C:/NeuralRetail/outputs/week2_model_report.csv", index=False)

print("\n Weekly report saved")
