import pandas as pd


def remove_duplicate_rows(df):
    return df.drop_duplicates()


def fill_missing_values(df, numeric_method, categorical_method):

    df = df.copy()

    for col in df.select_dtypes(include="number").columns:

        if numeric_method == "Mean":
            df[col] = df[col].fillna(df[col].mean())

        elif numeric_method == "Median":
            df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object", "string", "category"]).columns:

        if categorical_method == "Mode":

            mode = df[col].mode()

            if not mode.empty:
                df[col] = df[col].fillna(mode.iloc[0])

    return df


def correct_numeric_type(df, column, suffix):

    df = df.copy()

    values = df[column].astype("string").str.strip()

    if suffix:
        values = values.str.removesuffix(suffix).str.strip()

    converted = pd.to_numeric(values, errors="coerce")

    invalid = values.notna() & converted.isna()

    if invalid.any():
        raise ValueError("Some values cannot be converted to numbers.")

    df[column] = converted

    return df
