import hashlib
import re

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

# ==========================================
# COLUMN IDENTIFICATION
# ==========================================


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


LABEL_NAMES = {"promotionlabel", "actualoutlier", "actualanomaly", "target", "label"}

ID_NAMES = {
    "employeeid",
    "sampleid",
    "recordid",
    "patientid",
    "customerid",
    "rowid",
    "id",
    "transactionid",
}


def find_columns(df):

    ids = [c for c in df.columns if normalize_name(c) in ID_NAMES]

    labels = [c for c in df.columns if normalize_name(c) in LABEL_NAMES]

    id_col = ids[0] if len(ids) == 1 else None

    target_col = labels[0] if len(labels) == 1 else None

    return id_col, target_col


# ==========================================
# TRAIN TEST SPLIT
# ==========================================


def split_dataset(df):

    id_col, target_col = find_columns(df)

    if id_col is None or target_col is None:

        raise ValueError(
            "Evaluation requires one stable ID column and "
            "one recognized binary label column."
        )

    if df[id_col].isna().any():

        raise ValueError("Employee/record IDs cannot be missing.")

    ids = df[id_col].astype(str).str.strip()

    if ids.eq("").any():

        raise ValueError("Employee/record IDs cannot be empty.")

    labels = pd.to_numeric(df[target_col], errors="coerce")

    if not labels.isin([0, 1]).all():

        raise ValueError("Actual labels must be 0 or 1, " "without missing values.")

    identity = pd.DataFrame({"ID": ids, "Label": labels.astype(int)})

    if identity.groupby("ID")["Label"].nunique().gt(1).any():

        raise ValueError("The same ID has conflicting actual labels.")

    unique = identity.drop_duplicates("ID").sort_values("ID").reset_index(drop=True)

    if unique["Label"].nunique() != 2:

        raise ValueError("Both classes (0 and 1) are required.")

    train_ids, test_ids = train_test_split(
        unique["ID"], test_size=0.25, random_state=42, stratify=unique["Label"]
    )

    train = df.loc[ids.isin(train_ids)].copy()

    test = df.loc[ids.isin(test_ids)].copy()

    test = test.loc[~test[id_col].astype(str).str.strip().duplicated()]

    split_id = hashlib.sha256("|".join(sorted(test_ids)).encode()).hexdigest()[:12]

    return train, test, id_col, target_col, split_id


# ==========================================
# MISSING VALUE IMPUTATION WITHOUT LEAKAGE
# ==========================================


def fill_training_missing(df, numeric_method, categorical_method):

    train, _, id_col, target_col, _ = split_dataset(df)

    result = df.copy()

    for col in result.columns:

        if col in [id_col, target_col]:
            continue

        if pd.api.types.is_numeric_dtype(result[col]):

            if numeric_method == "Mean":

                value = train[col].mean()

            elif numeric_method == "Median":

                value = train[col].median()

            else:

                continue

        elif categorical_method == "Mode":

            mode = train[col].mode(dropna=True)

            if mode.empty:
                continue

            value = mode.iloc[0]

        else:

            continue

        if pd.notna(value):

            result[col] = result[col].fillna(value)

    return result


# ==========================================
# MODEL TRAINING AND EVALUATION
# ==========================================


def evaluate_uploaded_dataset(data):

    train, test, id_col, target_col, split_id = split_dataset(data)

    excluded = (
        ID_NAMES
        | LABEL_NAMES
        | {
            "employeename",
            "patientname",
            "name",
            "index",
            "prediction",
            "predictedlabel",
            "outlierflag",
        }
    )

    # Automatically select suitable features

    features = [
        col
        for col in train.columns
        if col not in [id_col, target_col]
        and normalize_name(col) not in excluded
        and not normalize_name(col).startswith("predicted")
        and train[col].nunique(dropna=True) > 1
    ]

    if not features:

        raise ValueError("No suitable input features found.")

    X_train = train[features].copy()

    X_test = test[features].copy()

    numeric = []

    categorical = []

    # Numerical and categorical identification

    for col in features:

        converted = pd.to_numeric(X_train[col], errors="coerce")

        observed = X_train[col].notna().sum()

        if observed and converted.notna().sum() / observed >= 0.60:

            numeric.append(col)

            X_train[col] = converted.replace([np.inf, -np.inf], np.nan)

            X_test[col] = pd.to_numeric(X_test[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )

        else:

            categorical.append(col)

            for X in (X_train, X_test):

                X[col] = X[col].map(
                    lambda value: str(value) if pd.notna(value) else np.nan
                )

    # Minimum preprocessing required by model

    transformers = []

    if numeric:

        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))

    if categorical:

        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputation", SimpleImputer(strategy="most_frequent")),
                        ("encoding", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )

    # Decision Tree Model

    model = Pipeline(
        [
            ("preprocessing", ColumnTransformer(transformers)),
            ("classifier", DecisionTreeClassifier(max_depth=4, random_state=42)),
        ]
    )

    y_train = train[target_col].astype(int)

    y_test = test[target_col].astype(int)

    # Model Training

    model.fit(X_train, y_train)

    # Unseen Data Prediction

    predicted = model.predict(X_test)

    probability = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix

    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])

    tn, fp, fn, tp = matrix.ravel()

    # Evaluation Metrics

    results = pd.DataFrame(
        [
            {
                "Model": "Decision Tree",
                "Training Rows": len(train),
                "Testing Rows": len(test),
                "Accuracy": accuracy_score(y_test, predicted),
                "Precision": precision_score(y_test, predicted, zero_division=0),
                "Recall": recall_score(y_test, predicted, zero_division=0),
                "Specificity": (tn / (tn + fp) if tn + fp else np.nan),
                "F1-score": f1_score(y_test, predicted, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probability),
            }
        ]
    ).round(4)

    # ROC Curve

    fpr, tpr, _ = roc_curve(y_test, probability)

    # Actual vs Predicted Results

    predictions = pd.DataFrame(
        {
            "Record ID": test[id_col].astype(str).values,
            "Actual": y_test.values,
            "Predicted": predicted,
            "Positive Score": probability.round(4),
        }
    )

    return {
        "results": results,
        "matrix": matrix,
        "fpr": fpr,
        "tpr": tpr,
        "predictions": predictions,
        "features": features,
        "label": target_col,
        "split_id": split_id,
    }
