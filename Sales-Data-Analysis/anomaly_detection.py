
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_sales_anomalies(df):

    data = df.copy()

    if len(data) < 10:
        raise ValueError(
            "At least 10 transactions are required."
        )

    model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    data["Anomaly"] = model.fit_predict(
        data[["Total Spent"]]
    )

    data["Anomaly Status"] = data["Anomaly"].map({
        1: "Normal",
        -1: "Unusual Transaction"
    })

    unusual = data[
        data["Anomaly"] == -1
    ].copy()

    return unusual.sort_values(
        "Total Spent",
        ascending=False
    )
