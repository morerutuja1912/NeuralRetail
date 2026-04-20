import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ======================
# STEP 1: LOAD DATA
# ======================
DATA_PATH = "C:/NeuralRetail/data/processed/silver_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"File not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if "Quantity" not in df.columns:
    raise ValueError("Column 'Quantity' not found in CSV")

# TAKE SMALL DATA (VERY IMPORTANT FOR YOUR SYSTEM)
series = df["Quantity"].values[:2000]

# ======================
# STEP 2: CREATE SEQUENCES
# ======================
LOOKBACK = 10
HORIZON = 3

X, y = [], []

for i in range(len(series) - LOOKBACK - HORIZON):
    X.append(series[i:i+LOOKBACK])
    y.append(series[i+LOOKBACK:i+LOOKBACK+HORIZON])

X = np.array(X)
y = np.array(y)

# ======================
# STEP 3: CONVERT TO TENSOR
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
        self.fc = nn.Linear(32, HORIZON)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

model = LSTMModel()

# ======================
# STEP 5: TRAIN SETUP
# ======================
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# ======================
# STEP 6: TRAIN LOOP
# ======================
print(" Training started...")

for epoch in range(5):
    total_loss = 0

    for xb, yb in loader:
        preds = model(xb)
        loss = loss_fn(preds, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

print("Training completed")

# ======================
# STEP 7: SAFE PREDICTION
# ======================
model.eval()
preds_list = []

with torch.no_grad():
    for i in range(0, len(X_tensor), 32):
        batch = X_tensor[i:i+32]
        output = model(batch)
        preds_list.append(output)

preds = torch.cat(preds_list).numpy()

# ======================
# STEP 8: SAMPLE OUTPUT
# ======================
print("\n Sample Prediction:")
print(preds[0])

# ======================
# STEP 9: SAVE OUTPUT
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

pd.DataFrame(preds).to_csv("C:/NeuralRetail/outputs/lstm_predictions.csv", index=False)

print("\nPredictions saved at:")
print("C:/NeuralRetail/outputs/lstm_predictions.csv")

# ======================
# CREATE FOLDER (IMPORTANT)
# ======================
import os
os.makedirs("C:/NeuralRetail/data/processed", exist_ok=True)

# ======================
# FORECAST FILE
# ======================
# Take first prediction sample
sample_pred = preds[0]

forecast_df = pd.DataFrame({
    "day_1": [sample_pred[0]],
    "day_2": [sample_pred[1]],
    "day_3": [sample_pred[2]]
})

forecast_df.to_csv(
    "C:/NeuralRetail/data/processed/lstm_forecast.csv",
    index=False
)

print("lstm_forecast.csv created")

# ======================
# QUANTILES FILE
# ======================
import numpy as np

q10 = np.percentile(preds, 10)
q50 = np.percentile(preds, 50)
q90 = np.percentile(preds, 90)

quantile_df = pd.DataFrame({
    "q10": [q10],
    "q50": [q50],
    "q90": [q90]
})

quantile_df.to_csv(
    "C:/NeuralRetail/data/processed/lstm_quantiles.csv",
    index=False
)

print("lstm_quantiles.csv created")

