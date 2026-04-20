import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px

st.title(" Inventory Optimization Module")

# ===============================
# LOAD / CREATE DATA
# ===============================
path = "inventory_data.csv"

if not os.path.exists(path):
    data = pd.DataFrame({
        "sku": [f"SKU{i}" for i in range(1, 101)],
        "demand": np.random.randint(50, 500, 100),
        "stock": np.random.randint(0, 300, 100),
        "lead_time": np.random.randint(1, 15, 100),
        "holding_cost": np.random.uniform(1, 10, 100),
        "supplier": np.random.choice(["A", "B", "C"], 100)
    })
    data.to_csv(path, index=False)
else:
    data = pd.read_csv(path)

# ===============================
# 1. ABC-XYZ CLASSIFICATION
# ===============================
st.subheader(" Inventory Health Scorecard")

data["ABC"] = pd.qcut(data["demand"], 3, labels=["A", "B", "C"])
data["XYZ"] = pd.qcut(data["demand"].rank(), 3, labels=["X", "Y", "Z"])

heatmap = data.groupby(["ABC", "XYZ"]).size().reset_index(name="count")

fig = px.density_heatmap(
    heatmap,
    x="XYZ",
    y="ABC",
    z="count",
    title="ABC-XYZ Matrix"
)

st.plotly_chart(fig, width="stretch")

# Stockout risk
data["stockout_risk"] = data["stock"] < data["demand"] * 0.3

# Dead stock
data["dead_stock"] = data["demand"] < 60

st.write(" Inventory Flags")
st.dataframe(data[["sku", "stock", "demand", "stockout_risk", "dead_stock"]], width="stretch")

# ===============================
# 2. EOQ CALCULATOR
# ===============================
st.subheader(" EOQ Calculator")

demand = st.number_input("Annual Demand", value=1000)
order_cost = st.number_input("Order Cost", value=50)
holding_cost = st.number_input("Holding Cost", value=5)
lead_time = st.number_input("Lead Time (days)", value=5)

EOQ = np.sqrt((2 * demand * order_cost) / holding_cost)
safety_stock = lead_time * (demand / 365)

st.success(f" EOQ: {round(EOQ,2)}")
st.success(f" Safety Stock: {round(safety_stock,2)}")

# ===============================
# 3. REORDER ALERT
# ===============================
st.subheader(" Reorder Alerts")

data["safety_stock"] = data["lead_time"] * (data["demand"] / 365)
data["reorder_flag"] = data["stock"] < data["safety_stock"]

alerts = data[data["reorder_flag"] == True].copy()
alerts["urgency"] = alerts["safety_stock"] - alerts["stock"]

st.dataframe(alerts[["sku","stock","safety_stock","urgency","supplier"]], width="stretch")

# ===============================
# 4. OVERSTOCK PANEL
# ===============================
st.subheader(" Overstock Risk")

capacity = 300

data["overstock"] = data["stock"] > capacity

overstock_items = data[data["overstock"] == True].copy()

overstock_items["action"] = "Apply Discount / Liquidate"

st.dataframe(overstock_items[["sku","stock","action"]], width="stretch")

# ===============================
# 5. SUPPLIER LEAD TIME ANALYSIS
# ===============================
st.subheader(" Supplier Lead Time Tracker")

supplier_stats = data.groupby("supplier")["lead_time"].agg(["mean","std"]).reset_index()

supplier_stats["buffer_stock"] = supplier_stats["mean"] + supplier_stats["std"]

st.dataframe(supplier_stats, width="stretch")

fig2 = px.bar(
    supplier_stats,
    x="supplier",
    y="buffer_stock",
    title="Supplier Buffer Stock Recommendation"
)

st.plotly_chart(fig2, width="stretch")

import os

if st.button("📥 Export Alerts CSV"):

    try:
        # 👉 Get actual running folder
        base_path = os.getcwd()

        # 👉 Create outputs folder inside project
        output_dir = os.path.join(base_path, "outputs")
        os.makedirs(output_dir, exist_ok=True)

        file_path = os.path.join(output_dir, "reorder_alerts.csv")

        # 👉 Save file
        alerts.to_csv(file_path, index=False)

        st.success("✅ File created successfully!")

        # 👉 SHOW EXACT LOCATION
        st.write("📁 Saved at:")
        st.code(file_path)

        # 👉 DOWNLOAD BUTTON (MOST IMPORTANT)
        with open(file_path, "rb") as f:
            st.download_button(
                label="⬇️ Download File",
                data=f,
                file_name="reorder_alerts.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"❌ Error: {e}")

