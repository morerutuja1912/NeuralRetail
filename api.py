
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np

app = FastAPI()

API_KEY = "secret123"

# ===============================
# Request Schema
# ===============================
class DemandRequest(BaseModel):
    sku: str
    values: List[float]

# ===============================
# Health Check
# ===============================
@app.get("/health")
def health():
    return {"status": "ok"}

# ===============================
# Demand Prediction
# ===============================
@app.post("/predict/demand")
def predict_demand(req: DemandRequest, x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    values = np.array(req.values)
    forecast = list(np.round(values.mean(), 2) for _ in range(7))

    return {
        "sku": req.sku,
        "forecast": forecast
    }
