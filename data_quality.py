def validate_data(df):
    errors = []

    if df.isnull().sum().sum() > 0:
        errors.append("Null values found")

    if (df['Quantity'] <= 0).any():
        errors.append("Invalid Quantity")

    if (df['UnitPrice'] <= 0).any():
        errors.append("Invalid UnitPrice")

    return errors