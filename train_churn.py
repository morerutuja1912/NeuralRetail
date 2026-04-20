import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

# Load data
df = pd.read_csv("data/processed/silver_data.csv")

# Example target (modify if needed)
df['churn'] = (df['Quantity'] < df['Quantity'].mean()).astype(int)

X = df[['Quantity']] # Add more features later
y = df['churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

mlflow.set_experiment("Churn Prediction")

with mlflow.start_run():

    model = LogisticRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    # Metrics
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    # Log metrics
    mlflow.log_metric("AUC", auc)
    mlflow.log_metric("F1", f1)

    # Log confusion matrix
    mlflow.log_text(str(cm), "confusion_matrix.txt")

    # Log model
    mlflow.sklearn.log_model(model, "churn_model")

    print("Churn model logged to MLflow")
