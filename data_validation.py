import pandas as pd

def validate_data(df):
    print("Running data validation...")

    errors = []

    # Check nulls
    if df.isnull().sum().sum() > 0:
        errors.append("Null values found")

    # Check row count
    if len(df) < 100:
        errors.append("Too few rows")

    # Check value ranges
    if (df['Quantity'] <= 0).any():
        errors.append("Invalid Quantity values")

    if (df['UnitPrice'] <= 0).any():
        errors.append("Invalid UnitPrice values")

    if errors:
        print("Validation Failed:", errors)
        return False

    print("Validation Passed ")
    return True
