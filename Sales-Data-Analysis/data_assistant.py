def answer_sales_question(df, question):

    question = question.lower()

    if df.empty:
        return "No sales data available."

    if "total revenue" in question or "total sales" in question:
        revenue = df["Total Spent"].sum()
        return f"Total revenue is ₹{revenue:,.2f}."

    elif "transactions" in question:
        return f"Total transactions: {df['Transaction ID'].nunique():,}."

    elif "customers" in question:
        return f"Total customers: {df['Customer ID'].nunique():,}."

    elif "best category" in question or "top category" in question:
        category = df.groupby("Category")["Total Spent"].sum().idxmax()
        return f"Top-performing category: {category}."

    elif "payment" in question:
        payment = df["Payment Method"].value_counts().idxmax()
        return f"Most-used payment method: {payment}."

    elif "location" in question:
        location = df.groupby("Location")["Total Spent"].sum().idxmax()
        return f"Top-performing location: {location}."

    else:
        return "I cannot answer that yet. Try asking about revenue, transactions, customers, category, payment, or location."