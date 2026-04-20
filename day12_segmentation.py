import pandas as pd
import numpy as np
import os

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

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
# CREATE CUSTOMER ID (if missing)
# ======================
if "CustomerID" not in df.columns:
    df["CustomerID"] = np.arange(len(df))

# ======================
# RFM FEATURES
# ======================
df = df.sort_values("date")

rfm = df.groupby("CustomerID").agg({
    "date": lambda x: (df["date"].max() - x.max()).days,
    "Quantity": ["count", "sum"]
})

rfm.columns = ["Recency", "Frequency", "Monetary"]
rfm = rfm.reset_index()

# ======================
# NORMALIZE (IMPORTANT)
# ======================
rfm_scaled = (rfm - rfm.mean()) / rfm.std()

# ======================
# K-MEANS (ELBOW + SILHOUETTE)
# ======================
best_k = 3
best_score = -1

for k in range(2, 6):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(rfm_scaled)

    score = silhouette_score(rfm_scaled, labels)

    print(f"K={k}, Silhouette Score={score}")

    if score > best_score:
        best_score = score
        best_k = k

print("\n Best K:", best_k)

kmeans = KMeans(n_clusters=best_k, random_state=42)
rfm["kmeans_cluster"] = kmeans.fit_predict(rfm_scaled)

# ======================
# DBSCAN (OUTLIER DETECTION)
# ======================
dbscan = DBSCAN(eps=0.5, min_samples=5)
rfm["dbscan_cluster"] = dbscan.fit_predict(rfm_scaled)

# ======================
# GMM (PROBABILISTIC)
# ======================
gmm = GaussianMixture(n_components=best_k, random_state=42)
rfm["gmm_cluster"] = gmm.fit_predict(rfm_scaled)

gmm_probs = gmm.predict_proba(rfm_scaled)

# ======================
# SEGMENT PROFILING
# ======================
profile = rfm.groupby("kmeans_cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean"
}).reset_index()

print("\n Segment Profile:")
print(profile)

# ======================
# CHURN RISK (SIMPLE RULE)
# ======================
rfm["churn_risk"] = (rfm["Recency"] > rfm["Recency"].median()).astype(int)

# ======================
# CRM EXPORT (HIGH RISK)
# ======================
high_risk = rfm[rfm["churn_risk"] == 1]

# Add simple action code
high_risk["action"] = "Offer Discount / Re-engagement"

# ======================
# SAVE FILES
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

rfm.to_csv("C:/NeuralRetail/outputs/customer_segments.csv", index=False)
profile.to_csv("C:/NeuralRetail/outputs/segment_profile.csv", index=False)
high_risk.to_csv("C:/NeuralRetail/outputs/high_risk_customers.csv", index=False)

print("\n Files saved successfully")
