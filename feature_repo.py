import pandas as pd

def load_features():
    df = pd.read_csv("../data/processed/silver_data.csv")
    features = df[['CustomerID','Quantity','UnitPrice','TotalAmount']]
    return features