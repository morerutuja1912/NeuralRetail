import pandas as pd
import mlflow
import mlflow.prophet
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import numpy as np

# Load data
df = pd.read_csv(r"C:\NeuralRetail\data\processed\silver_data.csv")

# Prepare data for Prophet
df = df[['InvoiceDate', 'Quantity']]
df.columns = ['ds', 'y']

df['ds'] = pd.to_datetime(df['ds'])

# Train-test split
train = df[:-30]
test = df[-30:]

# MLflow start
mlflow.set_experiment("Demand Forecasting")

with mlflow.start_run():

    model = Prophet()
    model.fit(train)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    preds = forecast[['ds', 'yhat']].tail(30)
    
    # Metrics
    mape = mean_absolute_percentage_error(test['y'], preds['yhat'])
    rmse = np.sqrt(mean_squared_error(test['y'], preds['yhat']))

    # Log metrics
    mlflow.log_metric("MAPE", mape)
    mlflow.log_metric("RMSE", rmse)

    # Log model
    mlflow.prophet.log_model(model, "prophet_model")

    print("Demand model logged to MLflow")
