"""
ecom_utils.py
-------------
Shared data-loading, feature-engineering and analytics helpers for the
E-Commerce Customer Segmentation & Sales Intelligence project. Both the
Jupyter notebook and the Streamlit app import from here.

Dataset: `data/Online_Sales.csv` — line-item online retail transactions
(Google merchandise store, calendar year 2019). Columns:
    CustomerID, Transaction_ID, Transaction_Date, Product_SKU,
    Product_Description, Product_Category, Quantity, Avg_Price,
    Delivery_Charges, Coupon_Status

Revenue is computed transparently as GMV = Quantity * Avg_Price (line level).
Coupon_Status takes values Used / Not Used / Clicked.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


def _find_data_file(path: str | None = None) -> str:
    if path and os.path.exists(path):
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    for c in [os.path.join(here, "data", "Online_Sales.csv"),
              os.path.join(here, "Online_Sales.csv"),
              "data/Online_Sales.csv", "Online_Sales.csv"]:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "Online_Sales.csv not found. Place it at data/Online_Sales.csv")


def load_sales(path: str | None = None) -> pd.DataFrame:
    """Load and clean the line-item sales data."""
    df = pd.read_csv(_find_data_file(path))
    df.columns = df.columns.str.strip()

    df["Transaction_Date"] = pd.to_datetime(
        df["Transaction_Date"], errors="coerce")
    for col in ["Quantity", "Avg_Price", "Delivery_Charges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows without the essentials
    df = df.dropna(subset=["CustomerID", "Transaction_Date",
                           "Quantity", "Avg_Price"])
    df = df[df["Quantity"] > 0]

    # Line-level revenue (GMV) and calendar helpers
    df["Revenue"] = df["Quantity"] * df["Avg_Price"]
    df["Month"] = df["Transaction_Date"].dt.to_period("M").astype(str)
    df["Month_Name"] = df["Transaction_Date"].dt.strftime("%b")
    df["CustomerID"] = df["CustomerID"].astype(int)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# RFM segmentation
# --------------------------------------------------------------------------
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency / Frequency / Monetary and assign value segments."""
    snapshot = df["Transaction_Date"].max() + pd.Timedelta(days=1)
    rfm = (df.groupby("CustomerID")
             .agg(Recency=("Transaction_Date", lambda x: (snapshot - x.max()).days),
                  Frequency=("Transaction_ID", "nunique"),
                  Monetary=("Revenue", "sum"))
             .reset_index())

    # Score 1-4 on each axis (higher = better). Recency reversed.
    rfm["R_Score"] = pd.qcut(rfm["Recency"], 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"),
                             4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"], 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_Total"] = rfm[["R_Score", "F_Score", "M_Score"]].sum(axis=1)

    def segment(total: int) -> str:
        if total >= 10:
            return "Premium"
        if total >= 8:
            return "Gold"
        if total >= 6:
            return "Silver"
        return "Standard"

    rfm["Segment"] = rfm["RFM_Total"].apply(segment)
    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    order = ["Premium", "Gold", "Silver", "Standard"]
    s = (rfm.groupby("Segment")
            .agg(Customers=("CustomerID", "count"),
                 Avg_Recency=("Recency", "mean"),
                 Avg_Frequency=("Frequency", "mean"),
                 Avg_Monetary=("Monetary", "mean"),
                 Total_Revenue=("Monetary", "sum"))
            .reindex(order))
    s["Revenue_Share"] = s["Total_Revenue"] / s["Total_Revenue"].sum()
    return s.reset_index()


# --------------------------------------------------------------------------
# Acquisition & retention
# --------------------------------------------------------------------------
def monthly_acquisition(df: pd.DataFrame) -> pd.Series:
    """Count of customers making their first-ever purchase in each month."""
    first = df.groupby("CustomerID")["Transaction_Date"].min()
    acq = first.dt.to_period("M").astype(str).value_counts().sort_index()
    acq.name = "New_Customers"
    return acq


def new_vs_existing_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue split into new vs existing customers."""
    d = df.copy()
    first = d.groupby("CustomerID")["Transaction_Date"].transform("min")
    d["Customer_Type"] = np.where(
        d["Transaction_Date"].dt.to_period("M") == first.dt.to_period("M"),
        "New", "Existing")
    return (d.groupby(["Month", "Customer_Type"])["Revenue"].sum()
             .unstack(fill_value=0))


def cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Cohort retention matrix: rows = acquisition month, cols = months since."""
    d = df.copy()
    d["Cohort"] = d.groupby("CustomerID")["Transaction_Date"].transform("min") \
                   .dt.to_period("M")
    d["Order_Period"] = d["Transaction_Date"].dt.to_period("M")
    d["Period_Number"] = (d["Order_Period"] - d["Cohort"]).apply(lambda x: x.n)

    cohort_data = (d.groupby(["Cohort", "Period_Number"])["CustomerID"]
                     .nunique().reset_index())
    matrix = cohort_data.pivot(index="Cohort", columns="Period_Number",
                               values="CustomerID")
    sizes = matrix.iloc[:, 0]
    retention = matrix.divide(sizes, axis=0)
    retention.index = retention.index.astype(str)
    return retention


# --------------------------------------------------------------------------
# Coupon impact (honest t-test)
# --------------------------------------------------------------------------
def coupon_ttest(df: pd.DataFrame):
    """
    Compare transaction value for coupon-used vs coupon-not-used transactions.
    Returns (summary_df, t_stat, p_value, verdict_string).
    Reports the real result honestly — does NOT assume significance.
    """
    from scipy import stats

    txn = (df.groupby(["Transaction_ID", "Coupon_Status"])["Revenue"]
             .sum().reset_index())
    used = txn.loc[txn["Coupon_Status"] == "Used", "Revenue"]
    not_used = txn.loc[txn["Coupon_Status"] == "Not Used", "Revenue"]

    t_stat, p_value = stats.ttest_ind(used, not_used, equal_var=False)
    summary = (txn.groupby("Coupon_Status")["Revenue"]
                 .agg(["count", "mean", "median", "sum"])
                 .rename(columns={"count": "Transactions", "mean": "Avg_Value",
                                  "median": "Median_Value", "sum": "Total_Revenue"}))
    sig = "statistically significant (p < 0.05)" if p_value < 0.05 \
        else "NOT statistically significant (p >= 0.05)"
    verdict = (f"t = {t_stat:.3f}, p = {p_value:.4f} -> the difference in "
               f"transaction value between coupon and non-coupon purchases is {sig}.")
    return summary.reset_index(), float(t_stat), float(p_value), verdict


# --------------------------------------------------------------------------
# Product / category performance
# --------------------------------------------------------------------------
def top_products(df: pd.DataFrame, by: str = "Revenue", n: int = 10) -> pd.DataFrame:
    metric = "Revenue" if by == "Revenue" else "Quantity"
    return (df.groupby("Product_Description")[metric].sum()
              .sort_values(ascending=False).head(n).reset_index())


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("Product_Category")
              .agg(Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum"),
                   Transactions=("Transaction_ID", "nunique"))
              .sort_values("Revenue", ascending=False).reset_index())


if __name__ == "__main__":
    s = load_sales()
    print(f"Rows: {len(s):,} | Customers: {s['CustomerID'].nunique():,} | "
          f"Transactions: {s['Transaction_ID'].nunique():,}")
    print(segment_summary(build_rfm(s)).round(2))
    _, t, p, v = coupon_ttest(s)
    print(v)
