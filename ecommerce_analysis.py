import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Dataset Loading
project_folder = Path(__file__).resolve().parent.parent

file_path = project_folder / "Dataset" / "Online_retail_II.xlsx"

analysis_folder = project_folder / "Analysis"
visual_folder = project_folder / "Visualization"

analysis_folder.mkdir(exist_ok=True)
visual_folder.mkdir(exist_ok=True)

print("Loading Dataset...")

df = pd.read_excel(file_path)

print("DATASET LOADED SUCCESSFULLY!")
print("Original Shape:", df.shape)

# 2. Data Cleaning
print("\nStarting Data Cleaning...")

df = df.drop_duplicates()

df = df.dropna(subset=["Customer ID", "Description"])

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

df = df.dropna(subset=["InvoiceDate"])

df = df[(df["Quantity"] != 0) & (df["Price"] > 0)]

print("Data Cleaning Completed!")
print("Cleaned Shape:", df.shape)
print("Remaining Duplicates:", df.duplicated().sum())

# 3. Calculate Total Sales
df["TotalSales"] = df["Quantity"] * df["Price"]

# 4. Sales Summary
total_revenue = df["TotalSales"].sum()

gross_sales = df.loc[
    df["TotalSales"] > 0, "TotalSales"
].sum()

returns = abs(df.loc[
    df["TotalSales"] < 0, "TotalSales"
].sum())

total_orders = df["Invoice"].nunique()
total_customers = df["Customer ID"].nunique()

print("\n========== BUSINESS SUMMARY ==========")
print("Net Revenue:", round(total_revenue, 2))
print("Gross Sales:", round(gross_sales, 2))
print("Returns:", round(returns, 2))
print("Total Orders:", total_orders)
print("Total Customers:", total_customers)

# 5. Monthly Sales Analysis
df["Month"] = df["InvoiceDate"].dt.to_period("M")

monthly_sales = df.groupby("Month")["TotalSales"].sum()

monthly_sales.to_csv(
    analysis_folder / "monthly_sales.csv"
)

# 6. Top 10 Products
top_products = df.groupby("Description")[
    "TotalSales"
].sum().sort_values(ascending=False).head(10)

top_products.to_csv(
    analysis_folder / "top_products.csv"
)

# 7. Country-wise Sales
country_sales = df.groupby("Country")[
    "TotalSales"
].sum().sort_values(ascending=False)

country_sales.to_csv(
    analysis_folder / "country_sales.csv"
)
# 7.1 Business Insights

best_month = monthly_sales.idxmax()
best_product = top_products.idxmax()
best_country = country_sales.idxmax()

print("\n========== BUSINESS INSIGHTS ==========")

print("Best Sales Month:", best_month)
print("Top Selling Product:", best_product)
print("Highest Revenue Country:", best_country)

# Save Business Insights
with open(analysis_folder / "business_insights.txt", "w", encoding="utf-8") as file:
    file.write("BUSINESS INSIGHTS\n")
    file.write("-----------------\n")
    file.write(f"Best Sales Month: {best_month}\n")
    file.write(f"Top Selling Product: {best_product}\n")
    file.write(f"Highest Revenue Country: {best_country}\n")

print("Business Insights Saved Successfully!")

# 8. Save Cleaned Dataset
df.to_csv(
    analysis_folder / "cleaned_retail_data.csv",
    index=False
)

print("\nAnalysis Files Saved Successfully!")

# 9. Monthly Sales Graph
plt.figure(figsize=(12, 6))
monthly_sales.plot(
    kind="line",
    marker="o",
    color="#FF4D6D",
    linewidth=3,
    markersize=7
)
plt.title("Monthly Sales Analysis", fontsize=16, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(visual_folder / "monthly_sales.png", dpi=300)
plt.close()

# 10. Top Products Graph
plt.figure(figsize=(12, 6))
top_products.sort_values().plot(
    kind="barh",
    color="#FF7A59",
    edgecolor="#8E44AD"
)
plt.title("Top 10 Products by Sales", fontsize=16, fontweight="bold")
plt.xlabel("Revenue")
plt.tight_layout()
plt.savefig(visual_folder / "top_products.png", dpi=300)
plt.close()

# 11. Country Sales Graph
plt.figure(figsize=(12, 6))
country_sales.head(10).sort_values().plot(
    kind="barh",
    color="#FFB703",
    edgecolor="#8E44AD"
)
plt.title("Top 10 Countries by Sales", fontsize=16, fontweight="bold")
plt.xlabel("Revenue")
plt.tight_layout()
plt.savefig(visual_folder / "country_sales.png", dpi=300)
plt.close()
# 12. Customer Analysis

customer_analysis = df.groupby("Customer ID").agg(
    Total_Spending=("TotalSales", "sum"),
    Total_Orders=("Invoice", "nunique"),
    Total_Quantity=("Quantity", "sum")
)

customer_analysis = customer_analysis.sort_values(
    by="Total_Spending", ascending=False
)

# Save Customer Analysis
customer_analysis.to_csv(
    analysis_folder / "customer_analysis.csv"
)

print("\n========== CUSTOMER ANALYSIS ==========")
print("Total Unique Customers:", len(customer_analysis))
print("\nTop 10 Customers:")
print(customer_analysis.head(10))

# Top 10 Customers Graph
plt.figure(figsize=(12, 6))

customer_analysis["Total_Spending"].head(10).sort_values().plot(
    kind="barh",
    color="#8E44AD"
)

plt.title("Top 10 Customers by Spending",
          fontsize=16, fontweight="bold")
plt.xlabel("Total Spending")
plt.tight_layout()

plt.savefig(
    visual_folder / "top_customers.png",
    dpi=300
)
plt.close()

print("Customer Analysis Completed Successfully!")

# 13. RFM Customer Segmentation

# Use only positive sales transactions
rfm_data = df[
    (df["Quantity"] > 0) &
    (~df["Invoice"].astype(str).str.startswith("C"))
].copy()

snapshot_date = rfm_data["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = rfm_data.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("TotalSales", "sum")
)

# RFM Scores
rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["RFM_Total"] = (
    rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
)

# Customer Segments
def customer_segment(score):
    if score >= 13:
        return "Champions"
    elif score >= 10:
        return "Loyal Customers"
    elif score >= 7:
        return "Potential Customers"
    else:
        return "Need Attention"

rfm["Segment"] = rfm["RFM_Total"].apply(customer_segment)

# Save RFM Analysis
rfm.to_csv(analysis_folder / "rfm_customer_segmentation.csv")

# Segment Summary
segment_summary = rfm["Segment"].value_counts()

segment_summary.to_csv(
    analysis_folder / "customer_segment_summary.csv"
)

# Customer Segmentation Graph
plt.figure(figsize=(10, 6))
segment_summary.plot(
    kind="bar",
    color=["#FF4D6D", "#FF7A59", "#FFB703", "#8E44AD"]
)

plt.title("Customer Segmentation Analysis",
          fontsize=16, fontweight="bold")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    visual_folder / "customer_segmentation.png",
    dpi=300
)
plt.close()

print("\nRFM CUSTOMER SEGMENTATION COMPLETED!")
print(segment_summary)

# 14. Product Returns Analysis

returns_data = df[df["Quantity"] < 0].copy()

returns_data["ReturnAmount"] = abs(
    returns_data["Quantity"] * returns_data["Price"]
)

total_return_transactions = returns_data["Invoice"].nunique()
total_return_quantity = abs(returns_data["Quantity"].sum())
total_return_amount = returns_data["ReturnAmount"].sum()

print("\n========== RETURNS ANALYSIS ==========")
print("Return Orders:", total_return_transactions)
print("Returned Quantity:", total_return_quantity)
print("Total Return Amount:", round(total_return_amount, 2))

# Top 10 Returned Products
top_returned_products = (
    returns_data.groupby("Description")["Quantity"]
    .sum()
    .abs()
    .sort_values(ascending=False)
    .head(10)
)

top_returned_products.to_csv(
    analysis_folder / "top_returned_products.csv"
)

# Returns Graph
plt.figure(figsize=(12, 6))

top_returned_products.sort_values().plot(
    kind="barh",
    color="#F72585"
)

plt.title("Top 10 Returned Products",
          fontsize=16, fontweight="bold")
plt.xlabel("Returned Quantity")
plt.tight_layout()

plt.savefig(
    visual_folder / "top_returned_products.png",
    dpi=300
)
plt.close()

print("Returns Analysis Completed Successfully!")

print("\nAll Graphs Created Successfully!")
print("PROJECT ANALYSIS COMPLETED!")


