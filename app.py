import streamlit as st
import pandas as pd

from io import BytesIO

import plotly.express as px
import plotly.graph_objects as go

from dashboard_style import apply_dashboard_style

from profiling_calculations import get_summary, get_column_profile, get_statistics

from cleaning_operations import (
    remove_duplicate_rows,
    fill_missing_values,
    correct_numeric_type,
)

from outlier_detection import detect_outliers

from data_transformations import transform_data

from classification_evaluation import (
    find_columns,
    fill_training_missing,
    evaluate_uploaded_dataset,
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(page_title="DataClean AI by Bilal", layout="wide")

apply_dashboard_style()


# ==========================================
# DATA LOADING FUNCTIONS
# ==========================================


@st.cache_data
def load_data(file_bytes, filename):

    if filename.lower().endswith(".csv"):

        return pd.read_csv(BytesIO(file_bytes))

    return pd.read_excel(BytesIO(file_bytes))


def sample_dataset():

    return pd.DataFrame(
        {
            "Name": ["Ali", "Ahmed", "Usman", "Bilal", "Hamza", "Umar", "Saad", "Ali"],
            "Age": [22, None, 24, 23, 25, 26, 21, 22],
            "Salary": [50000, 60000, 55000, None, 65000, 9000000, 45000, 50000],
            "City": [
                "Islamabad",
                "Lahore",
                "Abbottabad",
                None,
                "Peshawar",
                "Lahore",
                "Karachi",
                "Islamabad",
            ],
        }
    )


cached_detection = st.cache_data(detect_outliers)


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("DataClean AI")

st.caption("Intelligent Data Preprocessing & Exploratory Analysis")

st.divider()


# ==========================================
# DATASET SELECTION
# ==========================================

source = st.radio(
    "Dataset source", ["Upload Dataset", "Sample Dataset"], horizontal=True
)


if source == "Upload Dataset":

    uploaded_file = st.file_uploader(
        "Upload your CSV or Excel dataset", type=["csv", "xlsx"]
    )

    if uploaded_file is None:

        st.info("Upload a dataset to begin analysis.")

        st.stop()

    try:

        file_bytes = uploaded_file.getvalue()

        df = load_data(file_bytes, uploaded_file.name)

        dataset_key = (uploaded_file.name, hash(file_bytes))

    except Exception as error:

        st.error(f"Unable to read dataset: {error}")

        st.stop()

else:

    df = sample_dataset()

    dataset_key = "sample"


if df.empty:

    st.warning("The dataset is empty.")

    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if st.session_state.get("dataset_key") != dataset_key:

    st.session_state.dataset_key = dataset_key

    st.session_state.cleaned_df = None

    st.session_state.model_eval_result = None


# ==========================================
# ORIGINAL DATASET METRICS
# ==========================================

summary = get_summary(df)

st.caption("Original Dataset Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Rows", f"{summary['rows']:,}")

c2.metric("Total Columns", summary["columns"])

c3.metric("Missing Values", summary["missing"])

c4.metric("Duplicate Rows", summary["duplicates"])

st.divider()


# ==========================================
# NAVIGATION TABS
# ==========================================

overview, profile, statistics, cleaning, outliers, transformation, evaluation = st.tabs(
    [
        "Overview",
        "Column Profile",
        "Statistics & EDA",
        "Data Cleaning",
        "Outlier Detection",
        "Transformation",
        "Evaluation",
    ]
)


# ==========================================
# TAB 1: DATASET OVERVIEW
# ==========================================

with overview:

    st.subheader("Dataset Preview")

    st.dataframe(df.head(100))

    st.subheader("Missing Values by Column")

    missing_counts = df.isna().sum()

    if missing_counts.sum() == 0:

        st.success("No missing values found in the dataset.")

    else:

        st.bar_chart(missing_counts)


# ==========================================
# TAB 2: COLUMN PROFILE
# ==========================================

with profile:

    st.subheader("Column Analysis")

    st.dataframe(get_column_profile(df), hide_index=True)


# ==========================================
# TAB 4: DATA CLEANING
# ==========================================

with cleaning:

    st.subheader("Data Cleaning")

    col1, col2, col3 = st.columns(3)

    with col1:

        numeric_method = st.selectbox(
            "Numerical Missing Values", ["Mean", "Median", "Keep unchanged"]
        )

    with col2:

        categorical_method = st.selectbox(
            "Categorical Missing Values", ["Mode", "Keep unchanged"]
        )

    with col3:

        remove_duplicates = st.checkbox("Remove Duplicate Rows", value=True)

    # Data Type Correction

    st.subheader("Data Type Correction")

    column = st.selectbox(
        "Select Column to Convert into Numeric",
        ["None"] + list(df.select_dtypes(exclude="number").columns),
    )

    suffix = st.text_input("Text suffix to remove (optional)")

    # Apply Cleaning

    if st.button("Apply Cleaning", type="primary"):

        try:

            cleaned = df.copy()

            # Data Type Correction

            if column != "None":

                cleaned = correct_numeric_type(cleaned, column, suffix)

            # Duplicate Removal

            if remove_duplicates:

                cleaned = remove_duplicate_rows(cleaned)

            # Identify Actual Label and Record ID

            model_id, model_label = find_columns(cleaned)

            # Missing Value Imputation

            if model_id is not None and model_label is not None:

                cleaned = fill_training_missing(
                    cleaned, numeric_method, categorical_method
                )

            else:

                cleaned = fill_missing_values(
                    cleaned, numeric_method, categorical_method
                )

            st.session_state.cleaned_df = cleaned

            st.success("Data cleaning completed.")

        except ValueError as error:

            st.session_state.cleaned_df = None

            st.error(str(error))

    # Cleaned Dataset Preview

    cleaned = st.session_state.get("cleaned_df")

    if cleaned is not None:

        st.subheader("Before vs After")

        comparison = pd.DataFrame(
            {"Before": get_summary(df), "After": get_summary(cleaned)}
        )

        st.dataframe(comparison)

        st.subheader("Cleaned Dataset")

        st.dataframe(cleaned.head(100))

        st.download_button(
            "Download Cleaned CSV",
            cleaned.to_csv(index=False),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )


# ==========================================
# WORKING DATASET SELECTION
# ==========================================

working_df = st.session_state.get("cleaned_df")

if working_df is None:

    working_df = df

    working_source = "Original Dataset"

else:

    working_source = "Cleaned Dataset"


numeric_cols = list(working_df.select_dtypes(include="number").columns)

categorical_cols = list(
    working_df.select_dtypes(include=["object", "string", "category"]).columns
)


# ==========================================
# TAB 3: STATISTICS AND ADVANCED EDA
# ==========================================

with statistics:

    st.caption(f"Analyzing: {working_source}")

    # Descriptive Statistics

    st.subheader("Descriptive Statistics")

    stats = get_statistics(working_df)

    if stats.empty:

        st.info("No numerical columns found.")

    else:

        st.dataframe(stats)

    # Histogram and Box Plot

    if numeric_cols:

        st.subheader("Feature Visualization")

        selected = st.selectbox("Select Feature for Visualization", numeric_cols)

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                working_df,
                x=selected,
                title="Distribution",
                color_discrete_sequence=["#3451D1"],
            )

            st.plotly_chart(fig, key="histogram")

        with right:

            fig = px.box(
                working_df,
                y=selected,
                title="Box Plot",
                color_discrete_sequence=["#3451D1"],
            )

            st.plotly_chart(fig, key="box_plot")

    # Correlation Analysis

    if len(numeric_cols) >= 2:

        st.subheader("Correlation Analysis")

        correlation = working_df[numeric_cols].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap",
        )

        st.plotly_chart(fig, key="correlation_heatmap")


# ==========================================
# TAB 5: OUTLIER DETECTION
# ==========================================

with outliers:

    st.subheader("Anomaly Detection")

    st.caption(f"Analyzing: {working_source}")

    features = st.multiselect(
        "Select Numerical Features", numeric_cols, key="outlier_features"
    )

    contamination = st.slider(
        "Isolation Forest Expected Anomaly Proportion", 0.01, 0.25, 0.05
    )

    run_detection = st.checkbox("Run Outlier Detection")

    if features and run_detection:

        try:

            flags, scores, times = cached_detection(working_df, features, contamination)

            st.caption(
                f"Rows analyzed: {len(flags)} | "
                f"Rows excluded: {len(working_df) - len(flags)}"
            )

            # Detected Outliers

            st.subheader("Detected Outliers")

            m1, m2, m3 = st.columns(3)

            m1.metric("IQR", int(flags["IQR"].sum()))

            m2.metric("Z-score", int(flags["Z-score"].sum()))

            m3.metric("Isolation Forest", int(flags["Isolation Forest"].sum()))

            # Algorithm Comparison Chart

            st.bar_chart(flags.sum())

            # Inspect Individual Algorithm

            method = st.selectbox("Inspect Algorithm", list(flags.columns))

            detected = flags.index[flags[method]]

            st.metric("Detected Anomalous Rows", len(detected))

            st.dataframe(working_df.loc[detected])

            # Execution Time

            st.subheader("Execution Time")

            st.dataframe(
                pd.DataFrame(
                    {
                        "Algorithm": list(times.keys()),
                        "Time (seconds)": list(times.values()),
                    }
                ),
                hide_index=True,
            )

        except ValueError as error:

            st.error(str(error))


# ==========================================
# TAB 6: DATA TRANSFORMATION
# ==========================================

with transformation:

    st.subheader("Feature Transformation")

    st.caption(f"Processing: {working_source}")

    # Numerical Feature Selection

    selected_numeric = st.multiselect(
        "Select Numerical Columns", numeric_cols, key="transform_numeric"
    )

    # Scaling Method

    method = st.radio(
        "Scaling Method", ["Normalization", "Standardization"], horizontal=True
    )

    # Categorical Feature Selection

    selected_categorical = st.multiselect(
        "Select Categorical Columns for One-Hot Encoding", categorical_cols
    )

    # Perform Transformation

    if st.checkbox("Preview Transformed Dataset"):

        try:

            transformed = transform_data(
                working_df, selected_numeric, method, selected_categorical
            )

            st.subheader("Transformed Dataset")

            st.dataframe(transformed.head(100))

            st.subheader("Transformed Statistics")

            st.dataframe(get_statistics(transformed))

            st.download_button(
                "Download Transformed Dataset",
                transformed.to_csv(index=False),
                file_name="transformed_data.csv",
                mime="text/csv",
            )

        except ValueError as error:

            st.error(str(error))


# ==========================================
# TAB 7: CLASSIFICATION EVALUATION
# ==========================================

with evaluation:

    st.subheader("Decision Tree Evaluation")

    st.caption("75% Training Data / 25% Unseen Testing Data")

    # Automatically Identify ID and Actual Label

    id_col, target_col = find_columns(df)

    if id_col is None or target_col is None:

        st.info(
            "Upload a dataset with a stable record ID "
            "and a recognized binary label column. "
            "Example: Employee ID and Promotion Label."
        )

    else:

        st.caption(f"Actual label: {target_col} (0 or 1)")

        # Reset Evaluation When Dataset Changes

        if st.session_state.get("model_eval_key") != dataset_key:

            st.session_state.model_eval_key = dataset_key

            st.session_state.model_eval_result = None

        # Single Evaluation Button

        if st.button("Run Evaluation", type="primary", key="run_uploaded_model"):

            try:

                with st.spinner("Training and evaluating Decision Tree..."):

                    st.session_state.model_eval_result = evaluate_uploaded_dataset(df)

            except ValueError as error:

                st.session_state.model_eval_result = None

                st.error(str(error))

        output = st.session_state.get("model_eval_result")

        if output is not None:

            # Automatically Selected Features

            st.caption("Selected Features: " + ", ".join(map(str, output["features"])))

            st.caption(f"Test Split ID: {output['split_id']}")

            # Evaluation Metrics

            st.subheader("Model Performance")

            st.dataframe(output["results"], hide_index=True)

            # Confusion Matrix

            st.subheader("Confusion Matrix")

            matrix = output["matrix"][::-1, ::-1]

            fig = px.imshow(
                matrix,
                x=["Pred +", "Pred -"],
                y=["Actual +", "Actual -"],
                color_continuous_scale="Blues",
                origin="upper",
            )

            fig.update_traces(
                text=[["TP", "FN"], ["FP", "TN"]],
                texttemplate="%{text}<br>%{z}",
                textfont_size=20,
            )

            fig.update_xaxes(side="top")

            st.plotly_chart(fig, key="uploaded_model_matrix")

            # ROC Curve

            st.subheader("ROC Curve")

            fig = go.Figure()

            auc = output["results"]["ROC-AUC"].iloc[0]

            fig.add_scatter(
                x=output["fpr"],
                y=output["tpr"],
                mode="lines",
                name=f"Decision Tree (AUC={auc:.4f})",
                line=dict(color="#3451D1", width=3),
            )

            fig.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(dash="dash", color="gray"),
            )

            fig.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1]),
            )

            st.plotly_chart(fig, key="uploaded_model_roc")

            # Actual vs Predicted Values

            st.subheader("Actual vs Predicted (Unseen Test Records)")

            st.dataframe(output["predictions"], hide_index=True)

            st.caption(
                "Minimum numeric conversion, train-fitted "
                "imputation and categorical encoding are "
                "applied to make both raw and cleaned "
                "uploaded files usable by the model."
            )
