import pandas as pd
import numpy as np
import os
import statsmodels.api as sm

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("C:/NeuralRetail/data/processed/silver_data.csv")

df = df.dropna()

# ======================
# BASIC FEATURE CREATION
# ======================
# Create fake price if not exists
if "Price" not in df.columns:
    df["Price"] = np.random.uniform(10, 100, size=len(df))

# Promotion flag (dummy)
df["Promotion"] = np.random.choice([0, 1], size=len(df))

# ======================
# LOG TRANSFORM
# ======================
df["log_price"] = np.log(df["Price"])
df["log_demand"] = np.log(df["Quantity"] + 1)

# ======================
# OLS REGRESSION (PRICE ELASTICITY)
# ======================
X = df[["log_price", "Promotion"]]
X = sm.add_constant(X)

y = df["log_demand"]

model = sm.OLS(y, X).fit()

print("\n Price Elasticity Model Summary:")
print(model.summary())

elasticity = model.params["log_price"]

print("\n Price Elasticity:", elasticity)

# ======================
# PROMOTION LIFT ANALYSIS
# ======================
promo_group = df[df["Promotion"] == 1]["Quantity"].mean()
non_promo_group = df[df["Promotion"] == 0]["Quantity"].mean()

lift = promo_group - non_promo_group

print("\n Promotion Lift:", lift)

# ======================
# SIMPLE CAUSAL IDEA (SIMPLIFIED)
# ======================
# Adjusting for confounder: Promotion
adjusted_effect = model.params["log_price"]

print("\n Adjusted Price Effect:", adjusted_effect)

# ======================
# WHAT-IF SIMULATOR
# ======================
def revenue_simulator(price_change_percent):
    new_price = df["Price"] * (1 + price_change_percent / 100)
    
    # Demand adjustment using elasticity
    demand_change = (1 + price_change_percent / 100) ** elasticity
    new_demand = df["Quantity"] * demand_change
    
    revenue = (new_price * new_demand).sum()
    
    return revenue

# Test scenarios
scenario_1 = revenue_simulator(-10) # price decrease
scenario_2 = revenue_simulator(10) # price increase

print("\n Revenue Simulation:")
print("Price -10%:", scenario_1)
print("Price +10%:", scenario_2)

# ======================
# SAVE OUTPUT
# ======================
os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

output = pd.DataFrame({
    "elasticity": [elasticity],
    "promotion_lift": [lift],
    "revenue_price_-10%": [scenario_1],
    "revenue_price_+10%": [scenario_2]
})

output.to_csv("C:/NeuralRetail/outputs/day13_price_analysis.csv", index=False)

print("\n File saved: day13_price_analysis.csv")
