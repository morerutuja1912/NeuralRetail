import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
import mlflow
import os

# ======================
# STEP 0: FIX PATH ISSUE
# ======================
DATA_PATH = "data/processed/silver_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"File not found: {DATA_PATH}")

# ======================
# STEP 1: LOAD DATA
# ======================
df = pd.read_csv(DATA_PATH)

series = df['Quantity'].values

# ======================
# STEP 2: CREATE SEQUENCE
# ======================
LOOKBACK = 14 # reduced (memory safe)
OUTPUT = 7 # reduced

X, y = [], []

for i in range(len(series) - LOOKBACK - OUTPUT):
    X.append(series[i:i+LOOKBACK])
    y.append(series[i+LOOKBACK:i+LOOKBACK+OUTPUT])

X = np.array(X)
y = np.array(y)

# LIMIT DATA (for safety)
X = X[:5000]
y = y[:5000]

# ======================
# STEP 3: TENSOR DATA
# ======================
X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
y_tensor = torch.tensor(y, dtype=torch.float32)

dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# ======================
# STEP 4: MODEL
# ======================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.fc = nn.Linear(32, OUTPUT)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

model = LSTMModel()

# ======================
# STEP 5: TRAIN SETUP
# ======================
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5)
loss_fn = nn.MSELoss()

# ======================
# STEP 6: TRAIN LOOP
# ======================
mlflow.set_experiment("LSTM_Forecast")

with mlflow.start_run():

    for epoch in range(5):
        total_loss = 0

        for xb, yb in loader:
            preds = model(xb)
            loss = loss_fn(preds, yb)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss}")
        mlflow.log_metric("loss", total_loss, step=epoch)

    # Save model in MLflow
    mlflow.pytorch.log_model(model, "lstm_model")

# ======================
# STEP 7: SAFE PREDICTION (FIXED)
# ======================
model.eval()
preds_list = []

with torch.no_grad():
    for i in range(0, len(X_tensor), 32): # batch prediction
        batch = X_tensor[i:i+32]
        output = model(batch)
        preds_list.append(output)

preds = torch.cat(preds_list).numpy()

# ======================
# STEP 8: SAMPLE OUTPUT
# ======================
print("\n Sample Forecast:")
print("Day 1:", preds[0][0])
print("Day 3:", preds[0][2])
print("Day 7:", preds[0][6])

# ======================
# STEP 9: QUANTILES
# ======================
q10 = np.percentile(preds, 10)
q50 = np.percentile(preds, 50)
q90 = np.percentile(preds, 90)

print("\n Quantiles:")
print("q10:", q10)
print("q50:", q50)
print("q90:", q90)

mlflow.log_metric("q10", q10)
mlflow.log_metric("q50", q50)
mlflow.log_metric("q90", q90)

# ======================
# STEP 10: SAVE PREDICTIONS
# ======================
os.makedirs("outputs", exist_ok=True)

pd.DataFrame(preds).to_csv("outputs/lstm_predictions.csv", index=False)

print("\nPredictions saved at: outputs/lstm_predictions.csv")
