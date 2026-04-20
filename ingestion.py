import pandas as pd
import os

def ingest_data(input_path, output_path):
    print("Reading raw data...")

    df = pd.read_csv(input_path, encoding='ISO-8859-1')

    # DATA CLEANING START

    # Remove null values
    df = df.dropna()

    # Remove invalid Quantity
    df = df[df['Quantity'] > 0]

    # Remove invalid UnitPrice
    df = df[df['UnitPrice'] > 0]

    # DATA CLEANING END

    print("Saving to Bronze Layer...")

    os.makedirs(output_path, exist_ok=True)
    df.to_csv(f"{output_path}/bronze_data.csv", index=False)

    print("Ingestion complete!")

    return df
