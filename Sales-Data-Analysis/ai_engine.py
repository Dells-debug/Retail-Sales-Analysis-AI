
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor


# ==========================================
# AI SALES FORECASTING ENGINE
# ==========================================

def predict_future_sales(df, months=3):

    # Prepare monthly sales data
    data = df.copy()

    data["Transaction Date"] = pd.to_datetime(
        data["Transaction Date"]
    )

    data["Month"] = (
        data["Transaction Date"].dt.to_period("M")
    )

    monthly = (
        data.groupby("Month")["Total Spent"]
        .sum()
        .reset_index()
    )

    monthly["Month"] = monthly["Month"].dt.to_timestamp()

    monthly = monthly.sort_values("Month").reset_index(drop=True)

    if len(monthly) < 6:
        raise ValueError(
            "At least 6 months of sales data are required."
        )

    # Create machine learning features
    monthly["Time"] = np.arange(len(monthly))

    monthly["Month_Number"] = monthly["Month"].dt.month

    monthly["Month_Sin"] = np.sin(
        2 * np.pi * monthly["Month_Number"] / 12
    )

    monthly["Month_Cos"] = np.cos(
        2 * np.pi * monthly["Month_Number"] / 12
    )

    features = [
        "Time",
        "Month_Sin",
        "Month_Cos"
    ]

    X = monthly[features]
    y = monthly["Total Spent"]

    # Train AI model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    # Generate future months
    last_month = monthly["Month"].max()

    future_dates = pd.date_range(
        start=last_month + pd.offsets.MonthBegin(1),
        periods=months,
        freq="MS"
    )

    future = pd.DataFrame({
        "Month": future_dates
    })

    future["Time"] = np.arange(
        len(monthly),
        len(monthly) + months
    )

    future["Month_Number"] = future["Month"].dt.month

    future["Month_Sin"] = np.sin(
        2 * np.pi * future["Month_Number"] / 12
    )

    future["Month_Cos"] = np.cos(
        2 * np.pi * future["Month_Number"] / 12
    )

    # Predict future sales
    future["Predicted Sales"] = model.predict(
        future[features]
    )

    future["Predicted Sales"] = (
        future["Predicted Sales"].clip(lower=0)
    )

    future["Month"] = future["Month"].dt.strftime("%b %Y")

    return future[["Month", "Predicted Sales"]]
