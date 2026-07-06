"""
E-Commerce Analytics — interactive dashboard
============================================
RFM segment explorer, cohort retention heatmap, coupon hypothesis test, and
revenue/product intelligence over line-item online-store transactions (2019).

Run locally:  streamlit run app.py
Deployed free on Streamlit Community Cloud.
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import ecom_utils as U

st.set_page_config(page_title="E-Commerce Analytics", page_icon="🛒", layout="wide")


@st.cache_data
def get_data():
    return U.load_sales()


@st.cache_data
def get_rfm(_df):
    return U.build_rfm(_df)


try:
    sales = get_data()
except FileNotFoundError:
    st.error("`Online_Sales.csv` not found. Add it to the repo root and redeploy.")
    st.stop()

rfm = get_rfm(sales)
gmv = sales["Revenue"].sum()

st.title("🛒 E-Commerce Customer & Sales Intelligence")
st.caption(f"{len(sales):,} line items · {sales['CustomerID'].nunique():,} customers · "
           f"{sales['Transaction_ID'].nunique():,} transactions · "
           f"{sales['Transaction_Date'].min().date()} to {sales['Transaction_Date'].max().date()}. "
           "Built by Shubham Kumar. All numbers computed live from the dataset.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "👑 RFM segments", "🔁 Retention", "🎟️ Coupon test"])

# --- Overview -------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total GMV", f"${gmv:,.0f}")
    c2.metric("Customers", f"{sales['CustomerID'].nunique():,}")
    c3.metric("Transactions", f"{sales['Transaction_ID'].nunique():,}")
    c4.metric("Avg order value", f"${gmv / sales['Transaction_ID'].nunique():,.0f}")

    st.subheader("New customers acquired per month")
    st.bar_chart(U.monthly_acquisition(sales))

    st.subheader("Revenue by product category")
    cat = U.category_performance(sales).set_index("Product_Category")["Revenue"]
    st.bar_chart(cat)

    st.subheader("Top 10 products by revenue")
    tp = U.top_products(sales, by="Revenue", n=10).copy()
    tp["Revenue"] = tp["Revenue"].round(0)
    st.dataframe(tp, width="stretch")

# --- RFM segments ---------------------------------------------------------
with tab2:
    st.subheader("Customer value segments (RFM)")
    summ = U.segment_summary(rfm)
    disp = summ.copy()
    disp["Revenue_Share"] = (disp["Revenue_Share"] * 100).round(1).astype(str) + "%"
    for col in ["Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Total_Revenue"]:
        disp[col] = disp[col].round(0)
    st.dataframe(disp, width="stretch")

    colA, colB = st.columns(2)
    with colA:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(summ["Segment"], summ["Customers"], color="#4C72B0")
        ax.set_title("Customers per segment"); ax.set_ylabel("customers")
        st.pyplot(fig)
    with colB:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.bar(summ["Segment"], summ["Total_Revenue"], color="#55A868")
        ax2.set_title("Revenue per segment"); ax2.set_ylabel("revenue ($)")
        st.pyplot(fig2)

    seg = st.selectbox("Inspect a segment", summ["Segment"])
    members = rfm[rfm["Segment"] == seg].sort_values("Monetary", ascending=False)
    st.write(f"**{len(members):,}** customers in **{seg}**. Top by spend:")
    st.dataframe(members.head(15)[["CustomerID", "Recency", "Frequency",
                                   "Monetary", "RFM_Total"]].round(0), width="stretch")

# --- Retention ------------------------------------------------------------
with tab3:
    st.subheader("Cohort retention")
    st.caption("Each row is the cohort of customers acquired in that month; "
               "cells show the share still purchasing N months later.")
    retention = U.cohort_retention(sales)
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(retention.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(retention.shape[1])); ax.set_xticklabels(retention.columns)
    ax.set_yticks(range(retention.shape[0])); ax.set_yticklabels(retention.index)
    ax.set_xlabel("Months since first purchase"); ax.set_ylabel("Cohort")
    for i in range(retention.shape[0]):
        for j in range(retention.shape[1]):
            v = retention.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=7, color="black" if v < 0.5 else "white")
    fig.colorbar(im, label="retention")
    st.pyplot(fig)

    st.subheader("Monthly revenue: new vs existing")
    st.line_chart(U.new_vs_existing_revenue(sales))

# --- Coupon test ----------------------------------------------------------
with tab4:
    st.subheader("Do coupons change transaction value?")
    summary, t_stat, p_value, verdict = U.coupon_ttest(sales)
    disp = summary.copy()
    for col in ["Avg_Value", "Median_Value", "Total_Revenue"]:
        if col in disp: disp[col] = disp[col].round(2)
    st.dataframe(disp, width="stretch")

    c1, c2 = st.columns(2)
    c1.metric("t-statistic", f"{t_stat:.3f}")
    c2.metric("p-value", f"{p_value:.4f}")
    if p_value < 0.05:
        st.success(verdict)
    else:
        st.warning(verdict)
    st.caption("The verdict is generated from the computed statistic, so the "
               "conclusion always matches the data rather than a pre-written claim.")

st.divider()
st.caption("Course case study on line-item online-store data. Revenue is GMV "
           "(quantity x price); conclusions are reported straight from the numbers.")
