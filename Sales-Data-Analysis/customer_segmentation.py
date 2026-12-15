
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def segment_customers(df):

    data = df.copy()

    # Calculate customer purchasing behaviour
    customers = (
        data.groupby("Customer ID")
        .agg(
            Total_Spending=("Total Spent", "sum"),
            Total_Transactions=("Transaction ID", "nunique"),
            Average_Spending=("Total Spent", "mean")
        )
        .reset_index()
    )

    if len(customers) < 3:
        raise ValueError(
            "At least 3 customers are required."
        )

    # Prepare machine learning data
    features = [
        "Total_Spending",
        "Total_Transactions",
        "Average_Spending"
    ]

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        customers[features]
    )

    # Train K-Means model
    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customers["Cluster"] = model.fit_predict(
        scaled_data
    )

    # Identify customer groups by spending
    cluster_order = (
        customers.groupby("Cluster")["Total_Spending"]
        .mean()
        .sort_values()
    )

    cluster_names = {
        cluster_order.index[0]: "Low-Value Customers",
        cluster_order.index[1]: "Regular Customers",
        cluster_order.index[2]: "High-Value Customers"
    }

    customers["Customer Segment"] = (
        customers["Cluster"].map(cluster_names)
    )

    return customers
