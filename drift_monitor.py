import pandas as pd
import numpy as np
import os
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon

# ===============================
# CREATE SAMPLE DATA (AUTO)
# ===============================
os.makedirs("outputs", exist_ok=True)

train = pd.DataFrame({
    "feature1": np.random.normal(50, 10, 500),
    "feature2": np.random.normal(100, 20, 500),
    "target": np.random.randint(50, 200, 500)
})

prod = pd.DataFrame({
    "feature1": np.random.normal(65, 15, 500),
    "feature2": np.random.normal(120, 25, 500),
    "target": np.random.randint(60, 220, 500)
})

# ===============================
# 1. DATA DRIFT (KS + PSI)
# ===============================
def calculate_psi(expected, actual, bins=10):
    expected_percents, _ = np.histogram(expected, bins=bins)
    actual_percents, _ = np.histogram(actual, bins=bins)

    expected_percents = expected_percents / len(expected)
    actual_percents = actual_percents / len(actual)

    psi = np.sum((expected_percents - actual_percents) *
                 np.log((expected_percents + 1e-6) / (actual_percents + 1e-6)))
    return psi

print("\n DATA DRIFT RESULTS")

drift_results = []

for col in ["feature1", "feature2"]:
    ks_stat, p_value = ks_2samp(train[col], prod[col])
    psi = calculate_psi(train[col], prod[col])

    drift_flag = "YES" if psi > 0.2 else "NO"

    drift_results.append({
        "feature": col,
        "KS_p_value": round(p_value, 4),
        "PSI": round(psi, 4),
        "Drift": drift_flag
    })

drift_df = pd.DataFrame(drift_results)
print(drift_df)

# ===============================
# 2. PREDICTION DRIFT (JS)
# ===============================
print("\n PREDICTION DRIFT")

train_pred = np.random.normal(100, 20, 500)
prod_pred = np.random.normal(130, 30, 500)

# Normalize distributions
train_hist, _ = np.histogram(train_pred, bins=20, density=True)
prod_hist, _ = np.histogram(prod_pred, bins=20, density=True)

js_div = jensenshannon(train_hist, prod_hist)

print("JS Divergence:", round(js_div, 4))

# ===============================
# 3. PERFORMANCE (MAPE)
# ===============================
print("\n MODEL PERFORMANCE")

actual = prod["target"]
pred = actual + np.random.normal(0, 15, len(actual))

mape = np.mean(np.abs((actual - pred) / actual)) * 100

print("MAPE:", round(mape, 2), "%")

# ===============================
# 4. SAVE HTML REPORT
# ===============================
html_content = f"""
<html>
<head><title>Drift Report</title></head>
<body>
<h1> Drift Monitoring Report</h1>

<h2>Data Drift</h2>
{drift_df.to_html(index=False)}

<h2>Prediction Drift</h2>
<p>JS Divergence: {round(js_div,4)}</p>

<h2>Model Performance</h2>
<p>MAPE: {round(mape,2)}%</p>

</body>
</html>
"""

report_path = "outputs/drift_report.html"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"\n HTML report saved: {report_path}")

# ===============================
# 5. SAVE METRICS (PROMETHEUS STYLE)
# ===============================
metrics = pd.DataFrame({
    "metric": ["MAPE", "JS_Divergence"],
    "value": [mape, js_div]
})

metrics_path = "outputs/metrics.csv"
metrics.to_csv(metrics_path, index=False)

print(f" Metrics saved: {metrics_path}")

# ===============================
# 6. ALERT LOGIC
# ===============================
print("\n ALERT CHECK")

for row in drift_results:
    if row["PSI"] > 0.2:
        print(f" Drift detected in {row['feature']}")

if mape > 10:
    print(" High MAPE → retraining required")

if js_div > 0.1:
    print(" Prediction drift detected")

print("\n Monitoring Complete")
