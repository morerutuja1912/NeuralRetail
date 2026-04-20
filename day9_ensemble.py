import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error
import os

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("C:/NeuralRetail/data/processed/silver_data.csv")

df = df.dropna()

# ======================
# PREPARE FOR PROPHET (FIXED)
# ======================
print("Columns in dataset:", df.columns)

# Adjust column names based on your dataset
if "date" in df.columns:
    prophet_df = df.rename(columns={"date": "ds", "Quantity": "y"})
elif "InvoiceDate" in df.columns:
    prophet_df = df.rename(columns={"InvoiceDate": "ds", "Quantity": "y"})
else:
    raise ValueError("No valid date column found!")

# Convert to datetime
prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

# Keep only required columns
prophet_df = prophet_df[["ds", "y"]]

print(prophet_df.head())

# ======================
# TRAIN PROPHET
# ======================
model_p = Prophet()
model_p.fit(prophet_df)

future = model_p.make_future_dataframe(periods=7)
forecast_p = model_p.predict(future)

prophet_pred = forecast_p["yhat"].tail(7).values

# ======================
# PREPARE FOR LSTM
# ======================
series = df["Quantity"].values[:1000]

LOOKBACK = 10

X = []
y = []

for i in range(len(series) - LOOKBACK - 7):
    X.append(series[i:i+LOOKBACK])
    y.append(series[i+LOOKBACK:i+LOOKBACK+7])

X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(np.array(y), dtype=torch.float32)

# ======================
# LSTM MODEL
# ======================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.fc = nn.Linear(32, 7)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

model_l = LSTMModel()

optimizer = torch.optim.Adam(model_l.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# ======================
# TRAIN LSTM
# ======================
for epoch in range(3):
    pred = model_l(X)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"LSTM Epoch {epoch}, Loss: {loss.item()}")

# ======================
# LSTM PREDICTION
# ======================
model_l.eval()

with torch.no_grad():
    lstm_pred = model_l(X[-1].unsqueeze(0)).numpy()[0]

# ======================
# ENSEMBLE (WEIGHTED)
# ======================
w1 = 0.5
w2 = 0.5

ensemble_pred = (w1 * prophet_pred) + (w2 * lstm_pred)

print("\nPredictions:")
print("Prophet:", prophet_pred)
print("LSTM:", lstm_pred)
print("Ensemble:", ensemble_pred)

# ======================
# EVALUATION (MAPE)
# ======================
actual = df["Quantity"].values[-7:]

mape = mean_absolute_percentage_error(actual, ensemble_pred)

print("\nMAPE:", mape)

# ======================
# SAVE OUTPUT
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

output_df = pd.DataFrame({
    "actual": actual,
    "prophet": prophet_pred,
    "lstm": lstm_pred,
    "ensemble": ensemble_pred
})

output_df.to_csv("C:/NeuralRetail/outputs/day9_ensemble.csv", index=False)

print("\nFile saved: day9_ensemble.csv")
