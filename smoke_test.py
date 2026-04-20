import requests
import pandas as pd
import numpy as np
import time
import os

print("\n STARTING SMOKE TEST\n")

# ===============================
# STEP 1: DATA INGESTION
# ===============================
print(" Step 1: Data Ingestion")

os.makedirs("outputs", exist_ok=True)

data = pd.DataFrame({
    "sku": ["SKU1"],
    "values": [list(np.random.randint(10, 100, 30))]
})

data.to_csv("outputs/input.csv", index=False)

print(" Data created")

# ===============================
# STEP 2: FEATURE ENGINEERING
# ===============================
print("\n Step 2: Feature Engineering")

values = data["values"].iloc[0]
values = [int(x) for x in values]

print(" Features ready:", values[:5])

# ===============================
# STEP 3: API CALL
# ===============================
print("\n Step 3: API Prediction")

url = "http://127.0.0.1:8000/predict/demand"
headers = {"x-api-key": "secret123"}

payload = {
    "sku": "SKU1",
    "values": values[:28]
}

try:
    start = time.time()
    response = requests.post(url, json=payload, headers=headers)
    latency = time.time() - start

    print(" Status Code:", response.status_code)

    if response.status_code == 200:
        print(" API Prediction Success")
        print(" Response:", response.json())
    else:
        print(" API Error:", response.text)

    print("Latency:", round(latency, 3), "sec")

except Exception as e:
    print(" API not running:", e)

# ===============================
# STEP 4: DASHBOARD CHECK
# ===============================
print("\n Step 4: Dashboard Check")

try:
    dash = requests.get("http://localhost:8501")

    if dash.status_code == 200:
        print(" Dashboard running")
    else:
        print(" Dashboard issue")

except:
    print(" Dashboard not running")

# ===============================
# STEP 5: FILE CHECK
# ===============================
print("\n Step 5: Export Check")

files = os.listdir("outputs")
print(" Files in outputs:", files)

print("\n SMOKE TEST COMPLETE\n")
