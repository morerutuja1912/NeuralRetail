import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(page_title="NeuralRetail Dashboard", layout="wide")

page = st.sidebar.selectbox("Select Page", ["Demand Intelligence", "Customer Intelligence"])

# ======================
# CUSTOM CSS (AMDOX THEME)
# ======================
st.markdown("""
<style>
body {
    background-color: #ffffff;
}
.sidebar .sidebar-content {
    background-color: #E84E1B;
}
h1, h2, h3 {
    color: #E84E1B;
}
</style>
""", unsafe_allow_html=True)

# ======================
# SIMPLE AUTH (NO LIB ISSUE)
# ======================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():
    st.title(" Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "123":
            st.session_state.logged_in = True
        else:
            st.error("Invalid credentials")

if not st.session_state.logged_in:
    login()
    st.stop()

# ======================
# SIDEBAR NAVIGATION
# ======================
st.sidebar.title(" Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Executive Overview",
        "Demand Intelligence",
        "Customer Hub",
        "Inventory",
        "MLOps Monitor"
    ]
)

# ======================
# LOAD DATA SAFE
# ======================
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    else:
        return pd.DataFrame()

forecast_df = load_csv("C:/NeuralRetail/outputs/day9_ensemble.csv")
churn_df = load_csv("C:/NeuralRetail/outputs/day10_churn_predictions.csv")
segment_df = load_csv("C:/NeuralRetail/outputs/customer_segments.csv")
report_df = load_csv("C:/NeuralRetail/outputs/week2_model_report.csv")

# ======================
# PAGE 1: EXECUTIVE OVERVIEW
# ======================
if page == "Executive Overview":
    st.title(" Executive Overview")

    if not report_df.empty:
        st.metric("MAPE", round(report_df["MAPE"][0], 3))
        st.metric("AUC", round(report_df["AUC"][0], 3))
        st.metric("Model Status", report_df["Final_Status"][0])

# ======================
# PAGE 2: DEMAND INTELLIGENCE
# ======================
elif page == "Demand Intelligence":
    st.title(" Demand Forecast")

    if not forecast_df.empty:
        fig = px.line(
            forecast_df,
            y=["actual", "ensemble"],
            title="Demand Forecast vs Actual"
        )
        st.plotly_chart(fig, use_container_width=True)

# ======================
# PAGE 3: CUSTOMER HUB
# ======================
elif page == "Customer Hub":
    st.title("👥 Customer Insights")

    if not churn_df.empty:
        fig = px.histogram(
            churn_df,
            x="churn_prob",
            title="Churn Probability Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    if not segment_df.empty:
        fig2 = px.scatter(
            segment_df,
            x="Recency",
            y="Monetary",
            color="kmeans_cluster",
            title="Customer Segments"
        )
        st.plotly_chart(fig2, use_container_width=True)

# ======================
# PAGE 4: INVENTORY
# ======================
elif page == "Inventory":
    st.title(" Inventory Insights")

    if not forecast_df.empty:
        forecast_df["gap"] = forecast_df["actual"] - forecast_df["ensemble"]

        fig = px.bar(
            forecast_df,
            y="gap",
            title="Inventory Demand Gap"
        )
        st.plotly_chart(fig, use_container_width=True)

# ======================
# PAGE 5: MLOPS MONITOR
# ======================
elif page == "MLOps Monitor":
    st.title(" Model Monitoring")

    if not report_df.empty:
        st.write(report_df)

        fig = px.bar(
            report_df,
            y=["MAPE", "AUC"],
            title="Model Performance"
        )
        st.plotly_chart(fig, use_container_width=True)

# ======================
# DEMAND INTELLIGENCE (DAY 16 UPGRADE)
# ======================
import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go

st.set_page_config(page_title="NeuralRetail Dashboard", layout="wide")

# ===============================
# TITLE
# ===============================
st.title(" NeuralRetail Dashboard")

# ===============================
# PAGE SELECT
# ===============================
page = st.sidebar.selectbox(
    "Select Page",
    ["Demand Intelligence"]
)

# ===============================
# DEMAND INTELLIGENCE PAGE
# ===============================
if page == "Demand Intelligence":

    st.header(" Demand Forecast Dashboard")

    path = "C:/NeuralRetail/outputs/day9_ensemble.csv"

    # ===============================
    # LOAD OR CREATE DATA
    # ===============================
    data = pd.read_csv(path)

# Fix forecast
if "forecast" not in data.columns:
    data["forecast"] = data.iloc[:, -1]

# Fix actual
if "actual" not in data.columns:
    data["actual"] = data["forecast"]

# Fix date
if "date" not in data.columns:
    if "ds" in data.columns:
        data.rename(columns={"ds": "date"}, inplace=True)
    else:
        data["date"] = pd.date_range(start="2024-01-01", periods=len(data))

data["date"] = pd.to_datetime(data["date"])

    # ===============================
    # FIX COLUMN ISSUE
    # ===============================
if "forecast" not in data.columns:
        st.warning(" 'forecast' column missing → auto fixing")
        data["forecast"] = data.iloc[:, -1]

if "actual" not in data.columns:
        data["actual"] = data["forecast"]

    # ===============================
    # SHOW DATA
    # ===============================
st.subheader(" Data Preview")
st.write(data.head())

    # ===============================
    # PLOT
    # ===============================
fig = go.Figure()

fig.add_trace(go.Scatter(
        x=data["date"],
        y=data["actual"],
        mode='lines',
        name="Actual"
    ))

fig.add_trace(go.Scatter(
        x=data["date"],
        y=data["forecast"],
        mode='lines',
        name="Forecast"
    ))

st.plotly_chart(fig)

    # ===============================
    # EXPORT BUTTON
    # ===============================
if st.button(" Generate Export Files"):

        os.makedirs("C:/NeuralRetail/outputs", exist_ok=True)

        # ===============================
        # EXCEL FILE
        # ===============================
        excel_path = "C:/NeuralRetail/outputs/forecast_export.xlsx"
        data.to_excel(excel_path, index=False)

        # ===============================
        # PNG FILE
        # ===============================
        png_path = "C:/NeuralRetail/outputs/forecast_chart.png"
        fig.write_image(png_path)

        # ===============================
        # PDF FILE
        # ===============================
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = "C:/NeuralRetail/outputs/forecast_report.pdf"

        doc = SimpleDocTemplate(pdf_path)
        styles = getSampleStyleSheet()

        content = []
        content.append(Paragraph("NeuralRetail Forecast Report", styles["Title"]))
        content.append(Paragraph(f"Total Records: {len(data)}", styles["Normal"]))
        content.append(Paragraph(f"Average Forecast: {data['forecast'].mean():.2f}", styles["Normal"]))

        doc.build(content)

        # ===============================
        # SUCCESS MESSAGE
        # ===============================
        st.success(" Files Created Successfully!")

        st.write(" Files saved in: C:/NeuralRetail/outputs/")


# ============================================
# DAY 17 – CUSTOMER INTELLIGENCE MODULE
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
import plotly.express as px

st.title("👥 Customer Intelligence & Churn Module")

# ===============================
# LOAD / CREATE DATA
# ===============================
path = "customer_data.csv"

if not os.path.exists(path):
    data = pd.DataFrame({
        "customer_id": range(1, 201),
        "recency": np.random.randint(1, 100, 200),
        "frequency": np.random.randint(1, 50, 200),
        "monetary": np.random.randint(100, 10000, 200),
        "segment": np.random.choice(["VIP", "Loyal", "At Risk", "Churn"], 200),
        "churn_risk": np.random.rand(200)
    })
    data.to_csv(path, index=False)
else:
    data = pd.read_csv(path)

# ===============================
# REQUIRED FIX (NO ERROR)
# ===============================
if "segment" not in data.columns:
    data["segment"] = np.random.choice(["VIP", "Loyal", "At Risk", "Churn"], len(data))

if "churn_risk" not in data.columns:
    data["churn_risk"] = np.random.rand(len(data))

data["risk_decile"] = pd.qcut(data["churn_risk"], 10, labels=False)

# ===============================
# HEATMAP
# ===============================
st.subheader(" Churn Heatmap")

heatmap_data = data.groupby(["segment", "risk_decile"]).size().reset_index(name="count")

fig = px.density_heatmap(
    heatmap_data,
    x="risk_decile",
    y="segment",
    z="count"
)

st.plotly_chart(fig, width="stretch")

# ===============================
# CUSTOMER VIEW
# ===============================
st.subheader(" Customer 360")

cid = st.selectbox("Select Customer", data["customer_id"])

cust = data[data["customer_id"] == cid].iloc[0]

st.write(cust)

fig2 = go.Figure(go.Waterfall(
    x=["recency", "frequency", "monetary"],
    y=[cust["recency"], cust["frequency"], cust["monetary"]],
    measure=["relative", "relative", "relative"]
))

st.plotly_chart(fig2, width="stretch")

# ===============================
# SEGMENT RADAR
# ===============================
st.subheader(" Segment Comparison")

seg = data.groupby("segment")[["recency","frequency","monetary"]].mean().reset_index()

fig3 = go.Figure()

for _, r in seg.iterrows():
    fig3.add_trace(go.Scatterpolar(
        r=[r["recency"], r["frequency"], r["monetary"]],
        theta=["Recency","Frequency","Monetary"],
        fill='toself',
        name=r["segment"]
    ))

st.plotly_chart(fig3, width="stretch")

# ===============================
# ACTIONS
# ===============================
st.subheader(" Retention Actions")

def action(x):
    if x > 0.8:
        return "Call + Discount"
    elif x > 0.6:
        return "Email Campaign"
    elif x > 0.4:
        return "Loyalty Points"
    else:
        return "No Action"

data["action"] = data["churn_risk"].apply(action)

st.dataframe(data.head(20), width="stretch")

# ===============================
# EXPORT CSV (IMPORTANT)
# ===============================
st.subheader(" Campaign Builder")

seg_select = st.selectbox("Select Segment", data["segment"].unique())

export = data[data["segment"] == seg_select]

st.write("Rows:", len(export))

if st.button(" Export CRM CSV"):

    output_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(output_dir, exist_ok=True)

    file_path = os.path.join(output_dir, "crm_export.csv")

    export.to_csv(file_path, index=False)

    st.success("File created")

    st.code(file_path)

    # download button
    with open(file_path, "rb") as f:
        st.download_button(
            "⬇ Download CSV",
            f,
            "crm_export.csv",
            "text/csv"
        )
