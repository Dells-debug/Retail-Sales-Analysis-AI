import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("retail_store_sales.csv")

# Display first 5 rows
print("\nFIRST 5 RECORDS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Number of rows and columns
print("\nDATASET SIZE")
print(df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())
# DATA QUALITY CHECK

print("\nDUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

print("\nMISSING DATA PERCENTAGE")
print((df.isnull().mean() * 100).round(2))

print("\nCATEGORY-WISE TRANSACTIONS")
print(df["Category"].value_counts())

print("\nPAYMENT METHODS")
print(df["Payment Method"].value_counts())

print("\nDATE RANGE")
print(df["Transaction Date"].min())
print(df["Transaction Date"].max())
# STEP 9: DATA CLEANING

# Fill missing item names
df["Item"] = df["Item"].fillna("Unknown")

# Fill missing numerical values with median
numeric_columns = ["Price Per Unit", "Quantity", "Total Spent"]

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing discount values
df["Discount Applied"] = df["Discount Applied"].fillna("Unknown")

# Convert transaction date into datetime
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])

# Check missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("cleaned_sales_data.csv", index=False)

print("\nDATA CLEANING COMPLETED!")
print("Cleaned dataset saved successfully.")
print("Final Dataset Shape:", df.shape)
# STEP 10: EXPLORATORY DATA ANALYSIS

print("\n========== SALES ANALYSIS ==========")

# 1. Total Revenue
total_revenue = df["Total Spent"].sum()
print("\nTotal Revenue:", total_revenue)

# 2. Total Transactions
total_transactions = df["Transaction ID"].nunique()
print("Total Transactions:", total_transactions)

# 3. Average Sales
average_sales = df["Total Spent"].mean()
print("Average Transaction Value:", round(average_sales, 2))

# 4. Category-wise Sales
category_sales = df.groupby("Category")["Total Spent"].sum()
print("\nCATEGORY-WISE SALES")
print(category_sales.sort_values(ascending=False))

# 5. Payment Method Analysis
payment_analysis = df["Payment Method"].value_counts()
print("\nPAYMENT METHOD ANALYSIS")
print(payment_analysis)

# 6. Monthly Sales
df["Month"] = df["Transaction Date"].dt.to_period("M")

monthly_sales = df.groupby("Month")["Total Spent"].sum()

print("\nMONTHLY SALES")
print(monthly_sales)
# STEP 11: SALES VISUALIZATION

sns.set_theme(style="whitegrid")

# 1. Category-wise Sales
plt.figure(figsize=(10, 6))
category_sales.sort_values().plot(
    kind="barh", color="steelblue"
)
plt.title("Category-wise Sales")
plt.xlabel("Total Sales")
plt.ylabel("Category")
plt.tight_layout()
plt.savefig("category_sales.png")
plt.show()

# 2. Payment Method Distribution
plt.figure(figsize=(7, 7))
payment_analysis.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Payment Method Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig("payment_methods.png")
plt.show()

# 3. Monthly Sales Trend
plt.figure(figsize=(12, 6))
monthly_sales.plot(
    kind="line",
    marker="o",
    color="green"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_sales.png")
plt.show()

print("\nALL SALES CHARTS CREATED SUCCESSFULLY!")