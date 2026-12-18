import numpy as np
import pandas as pd
from time import perf_counter
from sklearn.ensemble import IsolationForest


def detect_outliers(df, columns, contamination=0.05):

    x = df[columns].replace([np.inf, -np.inf], np.nan).dropna()

    if len(x) < 3:
        raise ValueError("Insufficient complete numerical rows.")

    scores = pd.DataFrame(index=x.index)
    flags = pd.DataFrame(index=x.index)
    times = {}

    # IQR METHOD

    start = perf_counter()

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1

    distance = pd.DataFrame(index=x.index)

    for col in columns:

        if iqr[col] == 0:
            distance[col] = (x[col] != q1[col]).astype(float) * 2

        else:
            distance[col] = (
                np.maximum(q1[col] - x[col], x[col] - q3[col]).clip(lower=0) / iqr[col]
            )

    scores["IQR"] = distance.max(axis=1)
    flags["IQR"] = scores["IQR"] > 1.5

    times["IQR"] = perf_counter() - start

    # Z-SCORE METHOD

    start = perf_counter()

    std = x.std(ddof=0).replace(0, np.nan)

    z = ((x - x.mean()) / std).abs().fillna(0)

    scores["Z-score"] = z.max(axis=1)
    flags["Z-score"] = scores["Z-score"] > 3

    times["Z-score"] = perf_counter() - start

    # ISOLATION FOREST

    start = perf_counter()

    model = IsolationForest(contamination=contamination, random_state=42)

    model.fit(x)

    scores["Isolation Forest"] = -model.score_samples(x)
    flags["Isolation Forest"] = model.predict(x) == -1

    times["Isolation Forest"] = perf_counter() - start

    return flags, scores, times
