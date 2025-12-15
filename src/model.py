from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np

def run_isolation_forest(df):
    # Select only numeric columns for Isolation Forest
    numeric_df = df.select_dtypes(include=[np.number])

    model = IsolationForest(
        n_estimators=100,
        max_samples=5000,
        contamination=0.02,
        random_state=42,
        n_jobs=-1
    )

    # Fit on numeric data only
    df["anomaly"] = model.fit_predict(numeric_df)

    # Map to human-readable labels
    df["anomaly_label"] = df["anomaly"].map({-1: "Anomaly", 1: "Normal"})

    # Quality score (scaled between 0 and 1)
    scores = model.decision_function(numeric_df)
    df["quality_score"] = (scores - scores.min()) / (scores.max() - scores.min())

    return df
