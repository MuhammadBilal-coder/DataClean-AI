# DataClean AI

An interactive Data Science application for dataset profiling,
preprocessing, exploratory data analysis, anomaly detection,
feature transformation and machine learning evaluation.

## Features

- CSV and Excel dataset support
- Automated data profiling
- Missing value imputation
- Duplicate removal
- Data type correction
- Statistical analysis and visualization
- IQR, Z-score and Isolation Forest
- Normalization and standardization
- One-Hot Encoding
- Decision Tree classification
- Confusion Matrix and ROC-AUC analysis

## Project Structure

| File | Purpose |
|---|---|
| app.py | Main Streamlit application |
| profiling_calculations.py | Dataset profiling and statistics |
| cleaning_operations.py | Data preprocessing |
| outlier_detection.py | Anomaly detection algorithms |
| data_transformations.py | Feature scaling and encoding |
| classification_evaluation.py | Model training and evaluation |
| dashboard_style.py | Dashboard styling |
| DATASETS/ | Demonstration datasets |

## Installation

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Demonstration

1. Upload a CSV or Excel dataset.
2. Explore the dataset and identify quality issues.
3. Run evaluation on the labeled dirty dataset.
4. Clean the dataset and download the cleaned CSV.
5. Upload the cleaned dataset and run evaluation again.
6. Compare the experimental results.

## Experimental Evaluation

Decision Tree classification uses a fixed 75% training
and 25% unseen testing split by employee ID.

| Metric | Dirty Data | Cleaned Data |
|---|---:|---:|
| Accuracy | 71% | 67% |
| Precision | 68.75% | 71.74% |
| Recall | 83.02% | 62.26% |
| Specificity | 57.45% | 72.34% |
| F1-score | 0.7521 | 0.6667 |
| ROC-AUC | 0.7660 | 0.7435 |

The experiment demonstrates that preprocessing can affect
different evaluation metrics differently. Cleaning does not
guarantee improvement in every metric.

The demonstration datasets contain synthetic employee records.

## Technology Stack

Python | Pandas | NumPy | Scikit-learn | Plotly | Streamlit

## Academic Project

Data Science Fundamentals - Semester 7