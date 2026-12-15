
import pandas as pd


def generate_business_insights(df):

    if df.empty:
        return ["No sales data available for analysis."]

    insights = []

    # Category analysis
    category_sales = df.groupby(
        "Category"
    )["Total Spent"].sum()

    best_category = category_sales.idxmax()
    worst_category = category_sales.idxmin()

    insights.append(
        f"🏆 Best-performing category: {best_category}. "
        "Consider maintaining its product availability."
    )

    insights.append(
        f"📊 Lowest-revenue category: {worst_category}. "
        "Consider reviewing its pricing and marketing."
    )

    # Payment analysis
    payment_counts = df["Payment Method"].value_counts()

    popular_payment = payment_counts.idxmax()

    insights.append(
        f"💳 Most-used payment method: {popular_payment}. "
        "Continue supporting this payment option."
    )

    # Location analysis
    location_sales = df.groupby(
        "Location"
    )["Total Spent"].sum()

    best_location = location_sales.idxmax()

    insights.append(
        f"📍 Top-performing location: {best_location}. "
        "Study its sales practices for useful ideas."
    )

    # Customer analysis
    customer_sales = df.groupby(
        "Customer ID"
    )["Total Spent"].sum()

    repeat_customers = (
        df.groupby("Customer ID")["Transaction ID"]
        .nunique() > 1
    ).sum()

    insights.append(
        f"👥 {repeat_customers:,} customers made repeat purchases. "
        "Consider loyalty rewards to encourage retention."
    )

    # Revenue analysis
    revenue = df["Total Spent"].sum()

    insights.append(
        f"💰 Total analysed revenue: ₹{revenue:,.2f}. "
        "Use this as a baseline for future performance comparisons."
    )

    return insights
