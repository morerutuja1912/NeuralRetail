import requests
import time
import numpy as np

URL = "http://127.0.0.1:8000/predict/demand"
HEADERS = {"x-api-key": "secret123"}

print("\n STARTING PERFORMANCE TEST")

# ===============================
# Check API
# ===============================
try:
    r = requests.get("http://127.0.0.1:8000/health")
    if r.status_code != 200:
        print(" API NOT RUNNING")
        exit()
    print(" API is running")
except:
    print(" API NOT RUNNING")
    print(" Run: uvicorn src.api:app --reload")
    exit()

# ===============================
# Performance Test
# ===============================
latencies = []

for i in range(30):
    payload = {
        "sku": "SKU1",
        "values": [10]*28
    }

    start = time.time()
    res = requests.post(URL, json=payload, headers=HEADERS)

    if res.status_code == 200:
        latency = time.time() - start
        latencies.append(latency)
        print(f"Request {i+1}: {round(latency,3)} sec")
    else:
        print(f" Request {i+1} failed")

# ===============================
# Results
# ===============================
if len(latencies) == 0:
    print("\n No successful requests")
    exit()

p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)

print("\n PERFORMANCE SUMMARY")
print("Total Requests:", len(latencies))
print("P50:", round(p50,3), "sec")
print("P95:", round(p95,3), "sec")

if p95 < 1.5:
    print(" PASS")
else:
    print(" FAIL")
