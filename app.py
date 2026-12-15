from data_assistant import answer_sales_question
from business_ai import generate_business_insights
from customer_segmentation import segment_customers
from anomaly_detection import detect_sales_anomalies
from ai_engine import predict_future_sales
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Retail Sales Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #14243b);
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101d30;
    border-right: 1px solid #263b56;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

h1 {
    color: #ffffff !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #dbeafe !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1c3452, #24476b);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #365d83;
    box-shadow: 0 5px 20px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #bfdbfe !important;
    font-size: 14px;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 28px;
    font-weight: bold;
}

div[data-testid="stPlotlyChart"] {
    background: #172a43;
    padding: 12px;
    border-radius: 14px;
    border: 1px solid #2d4663;
}

.stButton button {
    background: #2563eb;
    color: white;
    border-radius: 9px;
    border: none;
}

hr {
    border-color: #2d4663;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():
    data = pd.read_csv(Path(__file__).resolve().parent / "cleaned_sales_data.csv")
    data["Transaction Date"] = pd.to_datetime(
        data["Transaction Date"]
    )
    return data

df = load_data()


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.title("🎯 Dashboard Controls")
st.sidebar.caption("Filter your sales data")

categories = st.sidebar.multiselect(
    "Product Category",
    sorted(df["Category"].dropna().unique()),
    default=sorted(df["Category"].dropna().unique())
)

payments = st.sidebar.multiselect(
    "Payment Method",
    sorted(df["Payment Method"].dropna().unique()),
    default=sorted(df["Payment Method"].dropna().unique())
)

locations = st.sidebar.multiselect(
    "Store Location",
    sorted(df["Location"].dropna().unique()),
    default=sorted(df["Location"].dropna().unique())
)

date_range = st.sidebar.date_input(
    "Transaction Date Range",
    value=(
        df["Transaction Date"].min().date(),
        df["Transaction Date"].max().date()
    ),
    min_value=df["Transaction Date"].min().date(),
    max_value=df["Transaction Date"].max().date()
)


# ==========================================
# FILTER DATA
# ==========================================

filtered_df = df[
    (df["Category"].isin(categories)) &
    (df["Payment Method"].isin(payments)) &
    (df["Location"].isin(locations))
].copy()

if len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["Transaction Date"].dt.date >= start_date) &
        (filtered_df["Transaction Date"].dt.date <= end_date)
    ]


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("📊 RETAIL SALES ANALYTICS")

st.markdown(
    "### Business Intelligence Dashboard"
)

st.caption(
    "Sales Performance | Customer Transactions | Business Insights"
)

st.divider()


# ==========================================
# KPI CARDS
# ==========================================

revenue = filtered_df["Total Spent"].sum()
transactions = filtered_df["Transaction ID"].nunique()
average_sales = (
    filtered_df["Total Spent"].mean()
    if not filtered_df.empty else 0
)
total_customers = filtered_df["Customer ID"].nunique()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "💰 Total Revenue",
    f"₹{revenue:,.0f}"
)

c2.metric(
    "🛒 Transactions",
    f"{transactions:,}"
)

c3.metric(
    "📈 Average Transaction",
    f"₹{average_sales:,.2f}"
)

c4.metric(
    "👥 Total Customers",
    f"{total_customers:,}"
)

st.divider()


# ==========================================
# CHART THEME
# ==========================================

chart_template = "plotly_dark"

chart_layout = dict(
    template=chart_template,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        family="Arial",
        color="#e2e8f0"
    ),
    margin=dict(l=20, r=20, t=60, b=30)
)


# ==========================================
# CATEGORY SALES ANALYSIS
# ==========================================

st.subheader("📦 Category-wise Sales Analysis")

if not filtered_df.empty:

    category_sales = (
        filtered_df.groupby("Category")["Total Spent"]
        .sum()
        .reset_index()
        .sort_values("Total Spent", ascending=True)
    )

    fig1 = px.bar(
        category_sales,
        x="Total Spent",
        y="Category",
        orientation="h",
        color="Total Spent",
        color_continuous_scale="Blues",
        title="Revenue by Product Category"
    )

    fig1.update_layout(**chart_layout)
    st.plotly_chart(fig1, use_container_width=True)


# ==========================================
# MONTHLY SALES TREND
# ==========================================

st.subheader("📈 Monthly Revenue Trend")

if not filtered_df.empty:

    monthly_df = filtered_df.copy()

    monthly_df["Month"] = (
        monthly_df["Transaction Date"].dt.to_period("M").astype(str)
    )

    monthly_sales = (
        monthly_df.groupby("Month")["Total Spent"]
        .sum()
        .reset_index()
    )

    fig2 = px.line(
        monthly_sales,
        x="Month",
        y="Total Spent",
        markers=True,
        title="Monthly Sales Performance"
    )

    fig2.update_traces(
        line=dict(width=3, color="#38bdf8"),
        marker=dict(size=8)
    )

    fig2.update_layout(**chart_layout)
    st.plotly_chart(fig2, use_container_width=True)


# ==========================================
# PAYMENT AND LOCATION ANALYSIS
# ==========================================

st.subheader("💳 Payment & Location Analysis")

left, right = st.columns(2)

if not filtered_df.empty:

    with left:

        payment_sales = (
            filtered_df.groupby("Payment Method")["Total Spent"]
            .sum()
            .reset_index()
        )

        fig3 = px.pie(
            payment_sales,
            names="Payment Method",
            values="Total Spent",
            hole=0.55,
            title="Revenue by Payment Method",
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        fig3.update_layout(**chart_layout)
        st.plotly_chart(fig3, use_container_width=True)

    with right:

        location_sales = (
            filtered_df.groupby("Location")["Total Spent"]
            .sum()
            .reset_index()
        )

        fig4 = px.bar(
            location_sales,
            x="Location",
            y="Total Spent",
            color="Location",
            title="Revenue by Store Location",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )

        fig4.update_layout(**chart_layout)
        st.plotly_chart(fig4, use_container_width=True)


# ==========================================
# TOP SELLING PRODUCTS
# ==========================================

st.subheader("🏆 Top Selling Products")

if not filtered_df.empty:

    top_products = (
        filtered_df.groupby("Item")["Total Spent"]
        .sum()
        .reset_index()
        .sort_values("Total Spent", ascending=False)
    )

    top_products = top_products[
        top_products["Item"] != "Unknown"
    ].head(10)

    fig5 = px.bar(
        top_products.sort_values("Total Spent"),
        x="Total Spent",
        y="Item",
        orientation="h",
        title="Top 10 Products by Revenue",
        color="Total Spent",
        color_continuous_scale="Teal"
    )

    fig5.update_layout(**chart_layout)
    st.plotly_chart(fig5, use_container_width=True)

    
# ==========================================
# CUSTOMER ANALYSIS
# ==========================================

st.subheader("👥 Customer Insights")

if not filtered_df.empty:

    customer_data = (
        filtered_df.groupby("Customer ID")
        .agg(
            Total_Spending=("Total Spent", "sum"),
            Total_Transactions=("Transaction ID", "nunique")
        )
        .reset_index()
    )

    # Top 10 customers
    st.markdown("### 🏆 Top 10 Customers")

    top_customers = customer_data.nlargest(
        10, "Total_Spending"
    )

    fig6 = px.bar(
        top_customers.sort_values("Total_Spending"),
        x="Total_Spending",
        y="Customer ID",
        orientation="h",
        color="Total_Spending",
        title="Top Customers by Spending",
        color_continuous_scale="Blues"
    )

    fig6.update_layout(**chart_layout)
    st.plotly_chart(fig6, use_container_width=True)

    # Customer purchase frequency
    st.markdown("### 🛍️ Customer Purchase Frequency")

    frequency = customer_data["Total_Transactions"].value_counts(
    ).reset_index()

    frequency.columns = [
        "Number of Transactions",
        "Number of Customers"
    ]

    fig7 = px.bar(
        frequency,
        x="Number of Transactions",
        y="Number of Customers",
        title="Customer Purchase Frequency",
        color="Number of Customers",
        color_continuous_scale="Teal"
    )

    fig7.update_layout(**chart_layout)
    st.plotly_chart(fig7, use_container_width=True)

    # New vs repeat customers
    st.markdown("### 🔄 New vs Repeat Customers")

    new_customers = (
        customer_data["Total_Transactions"] == 1
    ).sum()

    repeat_customers = (
        customer_data["Total_Transactions"] > 1
    ).sum()

    col1, col2 = st.columns(2)

    col1.metric("🆕 New Customers", f"{new_customers:,}")
    col2.metric("🔁 Repeat Customers", f"{repeat_customers:,}")

    customer_type = pd.DataFrame({
        "Customer Type": ["New Customers", "Repeat Customers"],
        "Count": [new_customers, repeat_customers]
    })

    fig8 = px.pie(
        customer_type,
        names="Customer Type",
        values="Count",
        hole=0.55,
        title="Customer Retention Analysis"
    )

    fig8.update_layout(**chart_layout)
    st.plotly_chart(fig8, use_container_width=True)


# ==========================================
# BUSINESS INSIGHTS & RECOMMENDATIONS
# ==========================================

st.subheader("💡 Business Insights & Recommendations")

if not filtered_df.empty:

    col1, col2 = st.columns(2)

    # Best performing category
    best_category = (
        filtered_df.groupby("Category")["Total Spent"]
        .sum().idxmax()
    )

    # Most popular payment method
    popular_payment = filtered_df["Payment Method"].mode()[0]

    # Best selling location
    best_location = (
        filtered_df.groupby("Location")["Total Spent"]
        .sum().idxmax()
    )

    # Highest revenue product
    product_revenue = (
        filtered_df.groupby("Item")["Total Spent"]
        .sum()
    )

    product_revenue = product_revenue.drop(
        labels=["Unknown"], errors="ignore"
    )

    best_product = (
        product_revenue.idxmax()
        if not product_revenue.empty else "Not available"
    )

    with col1:
        st.markdown("### 🏆 Key Findings")

        st.success(f"Best Sales Category: {best_category}")
        st.info(f"Popular Payment Method: {popular_payment}")
        st.success(f"Top Performing Location: {best_location}")
        st.info(f"Top Revenue Product: {best_product}")

    with col2:
        st.markdown("### 🎯 Business Recommendations")

        st.write(
            "1. Focus marketing efforts on the best-performing category."
        )

        st.write(
            "2. Improve customer experience for less-used payment methods."
        )

        st.write(
            "3. Study successful locations to improve other stores."
        )

        st.write(
            "4. Promote popular products to increase revenue."
        )

        st.write(
            "5. Encourage repeat purchases through customer loyalty offers."
        )

else:
    st.warning("No data available for the selected filters.")


# ==========================================
# 🤖 AI INTELLIGENCE LAB
# ==========================================

st.divider()

st.title("🤖 AI INTELLIGENCE LAB")

st.caption(
    "Machine Learning | Predictive Analytics | Smart Business Insights"
)

st.subheader("🔮 AI-Powered Sales Forecasting")

st.write(
    "Our Random Forest machine learning model predicts "
    "future retail sales using historical monthly sales data."
)

forecast_months = st.selectbox(
    "Select Prediction Period",
    [3, 6, 12],
    index=0,
    format_func=lambda x: f"Next {x} Months"
)

if st.button("🚀 Generate AI Sales Prediction", width="stretch"):

    try:
        predictions = predict_future_sales(
            filtered_df,
            months=forecast_months
        )

        total_prediction = predictions[
            "Predicted Sales"
        ].sum()

        st.success("AI Sales Forecast Generated Successfully!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Revenue",
            f"₹{total_prediction:,.2f}"
        )

        col2.metric(
            "Average Monthly Prediction",
            f"₹{predictions['Predicted Sales'].mean():,.2f}"
        )

        fig_ai = px.line(
            predictions,
            x="Month",
            y="Predicted Sales",
            markers=True,
            title="🤖 Future Sales Prediction",
            color_discrete_sequence=["#38bdf8"]
        )

        fig_ai.update_layout(**chart_layout)

        st.plotly_chart(
            fig_ai,
            width="stretch"
        )

        st.subheader("📊 AI Prediction Details")

        st.dataframe(
            predictions,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "⬇️ Download AI Forecast",
            predictions.to_csv(index=False),
            file_name="AI_Sales_Forecast.csv",
            mime="text/csv",
            width="stretch"
        )

    except ValueError as error:
        st.warning(str(error))

    except Exception as error:
        st.error(f"Prediction error: {error}")

# ==========================================
# 🚨 AI ANOMALY DETECTION
# ==========================================

st.divider()

st.title("🚨 AI ANOMALY DETECTION")

st.caption(
    "Isolation Forest | Unusual Transaction Detection"
)

st.write(
    "AI identifies transactions with unusual spending "
    "amounts that may require further investigation."
)

if st.button(
    "🔍 Detect Unusual Transactions",
    width="stretch"
):

    try:
        anomalies = detect_sales_anomalies(filtered_df)

        total_unusual = len(anomalies)

        st.metric(
            "Unusual Transactions Detected",
            f"{total_unusual:,}"
        )

        st.warning(
            "These transactions are flagged for review, "
            "not confirmed fraud."
        )

        if not anomalies.empty:

            fig_anomaly = px.scatter(
                anomalies,
                x="Transaction Date",
                y="Total Spent",
                color="Anomaly Status",
                hover_data=[
                    "Transaction ID",
                    "Customer ID",
                    "Category"
                ],
                title="AI-Detected Unusual Sales Transactions",
                color_discrete_map={
                    "Unusual Transaction": "#ef4444"
                }
            )

            fig_anomaly.update_layout(**chart_layout)

            st.plotly_chart(
                fig_anomaly,
                width="stretch"
            )

            st.dataframe(
                anomalies.drop(columns=["Anomaly"]),
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Anomaly Report",
                anomalies.to_csv(index=False),
                file_name="sales_anomaly_report.csv",
                mime="text/csv",
                width="stretch"
            )

        else:
            st.success("No unusual transactions detected.")

    except ValueError as error:
        st.warning(str(error))

    except Exception as error:
        st.error(f"Detection error: {error}")

# ==========================================
# 👥 AI CUSTOMER SEGMENTATION
# ==========================================

st.divider()

st.title("👥 AI CUSTOMER SEGMENTATION")

st.caption(
    "K-Means Clustering | Intelligent Customer Groups"
)

st.write(
    "AI automatically groups customers based on their "
    "spending habits and purchasing frequency."
)

if st.button(
    "🚀 Run Customer Segmentation",
    width="stretch"
):

    try:
        segments = segment_customers(filtered_df)

        st.success("Customer segmentation completed!")

        # Customer group summary
        segment_summary = (
            segments.groupby("Customer Segment")
            .agg(
                Customers=("Customer ID", "count"),
                Total_Revenue=("Total_Spending", "sum"),
                Average_Spending=("Total_Spending", "mean")
            )
            .reset_index()
        )

        col1, col2, col3 = st.columns(3)

        for col, segment_name in zip(
            [col1, col2, col3],
            [
                "High-Value Customers",
                "Regular Customers",
                "Low-Value Customers"
            ]
        ):
            row = segment_summary[
                segment_summary["Customer Segment"] == segment_name
            ]

            if not row.empty:
                col.metric(
                    segment_name,
                    f"{int(row.iloc[0]['Customers']):,} Customers"
                )
            else:
                col.metric(segment_name, "0 Customers")

        # Customer distribution
        fig_segment = px.pie(
            segment_summary,
            names="Customer Segment",
            values="Customers",
            hole=0.55,
            title="Customer Segment Distribution",
            color="Customer Segment",
            color_discrete_map={
                "High-Value Customers": "#22c55e",
                "Regular Customers": "#38bdf8",
                "Low-Value Customers": "#f59e0b"
            }
        )

        fig_segment.update_layout(**chart_layout)

        st.plotly_chart(
            fig_segment,
            width="stretch"
        )

        # Spending comparison
        fig_spending = px.bar(
            segment_summary,
            x="Customer Segment",
            y="Total_Revenue",
            color="Customer Segment",
            title="Revenue by Customer Segment"
        )

        fig_spending.update_layout(**chart_layout)

        st.plotly_chart(
            fig_spending,
            width="stretch"
        )

        # Customer records
        st.subheader("📋 Customer Segment Details")

        st.dataframe(
            segments.drop(columns=["Cluster"]),
            width="stretch",
            hide_index=True
        )

        # Download results
        st.download_button(
            "⬇️ Download Customer Segmentation Report",
            segments.to_csv(index=False),
            file_name="customer_segmentation_report.csv",
            mime="text/csv",
            width="stretch"
        )

    except ValueError as error:
        st.warning(str(error))

    except Exception as error:
        st.error(f"Segmentation error: {error}")
# ==========================================
# 🧠 AI BUSINESS RECOMMENDATION CENTER
# ==========================================

st.divider()
st.title("🧠 AI BUSINESS RECOMMENDATION CENTER")
st.caption("Automated business insights from your selected sales data")

if st.button("✨ Generate Business Insights", width="stretch"):
    insights = generate_business_insights(filtered_df)

    st.success("Business insights generated!")

    for i, insight in enumerate(insights, start=1):
        st.info(f"{i}. {insight}")
        # ==========================================
# 🤖 AI SALES DATA ASSISTANT
# ==========================================

st.divider()
st.title("🤖 AI SALES DATA ASSISTANT")
st.caption("Ask questions about your selected retail sales data.")

user_question = st.text_input(
    "Ask your sales question",
    placeholder="Example: What is the total revenue?"
)

if st.button("🔍 Get Answer", width="stretch"):
    if user_question.strip():
        answer = answer_sales_question(filtered_df, user_question)
        st.success(answer)
    else:
        st.warning("Please enter a question.")

        # ==========================================
# 🧠 MACHINE LEARNING MODEL INFORMATION
# ==========================================

st.divider()
st.title("🧠 MACHINE LEARNING MODEL LAB")

st.caption("Machine learning techniques used in this Retail Sales Analysis project.")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Sales Forecasting", "Random Forest")
    st.write("Predicts future monthly sales.")

with col2:
    st.metric("Anomaly Detection", "Isolation Forest")
    st.write("Identifies unusual sales transactions.")

with col3:
    st.metric("Customer Segmentation", "K-Means")
    st.write("Groups customers based on purchasing behaviour.")

st.info(
    "These models demonstrate predictive analytics, "
    "anomaly detection, and unsupervised machine learning."
)
# ==========================================
# 📊 PROJECT OVERVIEW
# ==========================================

st.divider()
st.title("📊 RETAIL SALES ANALYTICS PROJECT")

st.write("""
This project analyses retail sales data using Python,
Pandas, NumPy, Matplotlib, Plotly and Machine Learning.

### Project Objectives
- Analyse overall sales performance.
- Identify top-performing product categories.
- Understand customer purchasing behaviour.
- Study payment methods and store locations.
- Forecast future sales.
- Detect unusual transactions.
- Segment customers using machine learning.

### Technologies Used
Python | Pandas | NumPy | Matplotlib | Plotly |
Streamlit | Scikit-learn
""")
# ==========================================
# 📁 DATASET INFORMATION
# ==========================================

st.divider()
st.title("📁 DATASET INFORMATION")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", f"{len(filtered_df):,}")

with col2:
    st.metric("Total Columns", f"{len(filtered_df.columns)}")

with col3:
    st.metric("Missing Values", f"{filtered_df.isnull().sum().sum():,}")

st.subheader("Dataset Columns")

st.write(", ".join(filtered_df.columns))

st.subheader("Dataset Preview")

st.dataframe(filtered_df.head(10), width="stretch")
# ==========================================
# 📄 AI MODEL SUMMARY
# ==========================================

st.divider()
st.title("📄 AI MODEL SUMMARY")

st.write("### Models Implemented")

models = {
    "Random Forest": "Future Sales Prediction",
    "Isolation Forest": "Unusual Transaction Detection",
    "K-Means": "Customer Segmentation"
}

for model, purpose in models.items():
    st.write(f"✅ **{model}** — {purpose}")

st.write("### Project Outcome")
st.success(
    "The project combines retail sales analysis, "
    "predictive modelling, anomaly detection, "
    "and customer segmentation."
)
# ==========================================
# TRANSACTION DATA TABLE
# ==========================================

st.subheader("📋 Detailed Sales Records")

st.write(
    f"Showing {len(filtered_df):,} matching transactions"
)

st.dataframe(
    filtered_df,
    width="stretch",
    hide_index=True
)


# ==========================================
# PDF SALES REPORT
# ==========================================

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from io import BytesIO

def create_pdf_report(data):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        fontSize=22
    )

    story = []

    story.append(Paragraph(
        "RETAIL SALES ANALYSIS REPORT",
        title_style
    ))

    story.append(Spacer(1, 20))

    revenue = data["Total Spent"].sum()
    transactions = data["Transaction ID"].nunique()
    average = data["Total Spent"].mean() if not data.empty else 0

    story.append(Paragraph("Business Performance Summary", styles["Heading2"]))

    summary = [
        ["Metric", "Value"],
        ["Total Revenue", f"Rs. {revenue:,.2f}"],
        ["Total Transactions", f"{transactions:,}"],
        ["Average Transaction", f"Rs. {average:,.2f}"],
        ["Total Customers", f"{data['Customer ID'].nunique():,}"]
    ]

    table = Table(summary, colWidths=[3 * inch, 3 * inch])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#EFF6FF"))
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Category-wise Sales", styles["Heading2"]))

    category_data = data.groupby("Category")["Total Spent"].sum().reset_index()

    category_table = [["Category", "Revenue"]]

    for _, row in category_data.iterrows():
        category_table.append([
            str(row["Category"]),
            f"Rs. {row['Total Spent']:,.2f}"
        ])

    table2 = Table(category_table, colWidths=[3 * inch, 3 * inch])

    table2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(table2)

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Generated using Python, Pandas, Streamlit and ReportLab.",
        styles["Normal"]
    ))

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


pdf_data = create_pdf_report(filtered_df)

st.download_button(
    label="📄 Download PDF Sales Report",
    data=pdf_data,
    file_name="Retail_Sales_Analysis_Report.pdf",
    mime="application/pdf",
    width="stretch"
)

# ==========================================
# DOWNLOAD FILTERED DATA
# ==========================================

st.divider()

st.subheader("⬇️ Export Sales Data")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Sales Data",
    data=csv_data,
    file_name="sales_analysis_report.csv",
    mime="text/csv"
)


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center>Retail Sales Analytics Dashboard | "
    "Developed using Python, Pandas, Streamlit & Plotly</center>",
    unsafe_allow_html=True
)

