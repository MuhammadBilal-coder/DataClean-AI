import pandas as pd


def get_summary(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def get_column_profile(df):
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Unique Values": df.nunique().values,
        }
    )


def get_statistics(df):
    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        return pd.DataFrame()

    return numeric.describe().T.round(2)
