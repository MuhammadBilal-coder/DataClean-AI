import pandas as pd

from sklearn.preprocessing import MinMaxScaler, StandardScaler


def transform_data(df, columns, method, categorical):

    result = df.copy()

    if columns:

        if method == "Normalization":
            scaler = MinMaxScaler()

        else:
            scaler = StandardScaler()

        result[columns] = scaler.fit_transform(result[columns])

    if categorical:

        result = pd.get_dummies(result, columns=categorical, dtype=int)

    return result
