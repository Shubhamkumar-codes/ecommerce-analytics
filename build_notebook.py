"""
build_notebook.py
-----------------
Assembles E_Commerce_Analytics.ipynb from the cells defined here.
Run:  python build_notebook.py   (then execute to embed outputs)
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# E-Commerce Customer Segmentation & Sales Intelligence

**Author:** Shubham Kumar

Line-item transaction data from an online merchandise store (calendar year 2019)
turned into customer and revenue intelligence: who the most valuable customers are
(RFM segmentation), how well the store retains them (cohort analysis), whether
coupons actually lift transaction value, and which products and months drive
revenue.

**Structure**
1. Setup & data loading
2. Data cleaning
3. Seasonal customer acquisition
4. Retention & cohort analysis
5. Revenue: new vs existing customers
6. Coupon impact (hypothesis test)
7. Product & category performance
8. RFM customer segmentation
9. Executive summary

> All numbers are computed live from `data/Online_Sales.csv`.
""")

md("## 1. Setup & data loading")
code(r"""
# --- Colab bootstrap: fetch the repo so ecom_utils.py + data/ are available ---
import os, sys, subprocess
if not os.path.exists("ecom_utils.py"):
    if os.path.exists("ecommerce-analytics"):
        os.chdir("ecommerce-analytics")
    else:
        REPO = "https://github.com/Shubhamkumar-codes/ecommerce-analytics.git"
        subprocess.run(["git", "clone", "--depth", "1", REPO], check=False)
        if os.path.isdir("ecommerce-analytics"):
            os.chdir("ecommerce-analytics")
sys.path.insert(0, os.getcwd())
""")
code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ecom_utils as U

plt.rcParams["figure.figsize"] = (9, 4.5)
pd.set_option("display.width", 120)

sales = U.load_sales()
print(f"{len(sales):,} line items | {sales['CustomerID'].nunique():,} customers | "
      f"{sales['Transaction_ID'].nunique():,} transactions | "
      f"{sales['Transaction_Date'].min().date()} to {sales['Transaction_Date'].max().date()}")
sales.head()
""")

md("""
## 2. Data cleaning

`ecom_utils.load_sales()` parses dates, coerces numerics, drops rows missing the
essentials or with non-positive quantity, and derives line-level `Revenue`
(Quantity x Avg_Price) and calendar columns.
""")
code(r"""
print("Nulls per column:\n", sales.isna().sum())
print("\nCoupon_Status values:", sales["Coupon_Status"].value_counts().to_dict())
print(f"Total GMV: ${sales['Revenue'].sum():,.0f}")
""")

md("## 3. Seasonal customer acquisition")
code(r"""
acq = U.monthly_acquisition(sales)
print("Highest acquisition months:", list(acq.sort_values(ascending=False).head(3).index))
print("Lowest acquisition months: ", list(acq.sort_values().head(3).index))
acq.plot(kind="bar", color="#4C72B0")
plt.title("New customers acquired per month"); plt.ylabel("new customers")
plt.tight_layout(); plt.show()
""")

md("""
## 4. Retention & cohort analysis

Each customer is assigned to the cohort of their first purchase month; the matrix
shows the share of a cohort still active N months later.
""")
code(r"""
retention = U.cohort_retention(sales)
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(retention.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(retention.shape[1])); ax.set_xticklabels(retention.columns)
ax.set_yticks(range(retention.shape[0])); ax.set_yticklabels(retention.index)
ax.set_xlabel("Months since first purchase"); ax.set_ylabel("Cohort")
ax.set_title("Cohort retention")
for i in range(retention.shape[0]):
    for j in range(retention.shape[1]):
        v = retention.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                    fontsize=7, color="black" if v < 0.5 else "white")
fig.colorbar(im, label="retention"); plt.tight_layout(); plt.show()
""")

md("## 5. Revenue: new vs existing customers")
code(r"""
rev = U.new_vs_existing_revenue(sales)
rev.plot(marker="o")
plt.title("Monthly revenue: new vs existing customers"); plt.ylabel("revenue ($)")
plt.tight_layout(); plt.show()
share = rev.sum() / rev.sum().sum()
print("Revenue share overall:", {k: f"{v:.1%}" for k, v in share.items()})
""")

md("""
## 6. Coupon impact — hypothesis test

**Question:** do transactions that used a coupon have a different average value
than those that did not? We run a Welch t-test and report the result **as it is** —
this analysis does not assume a significant effect.
""")
code(r"""
summary, t_stat, p_value, verdict = U.coupon_ttest(sales)
display(summary.round(2))
print("\n" + verdict)
""")
md("""
> **What this does and does not say.** The test above uses **gross** transaction
> value (GMV = quantity x price, before any discount). A significant result here
> means coupon baskets are *larger*, not that coupons are *profitable* — the
> discount given and the margin sacrificed still have to be weighed against that
> extra volume. An earlier version of this project tested **net** value (after the
> discount) and reported a different verdict, which is exactly why the metric being
> tested has to be stated explicitly. The verdict is printed straight from the
> computed statistic, so the stated conclusion always matches this data.
""")

md("## 7. Product & category performance")
code(r"""
top_rev = U.top_products(sales, by="Revenue", n=10)
top_qty = U.top_products(sales, by="Quantity", n=10)
print("Top products by revenue:"); display(top_rev.round(0))

cat = U.category_performance(sales)
cat.head(10).plot(x="Product_Category", y="Revenue", kind="bar", legend=False,
                  color="#55A868")
plt.title("Revenue by product category"); plt.ylabel("revenue ($)")
plt.tight_layout(); plt.show()

# Pareto check: share of revenue from the top 20% of products
prod_rev = sales.groupby("Product_Description")["Revenue"].sum().sort_values(ascending=False)
top20 = prod_rev.head(int(len(prod_rev) * 0.2)).sum() / prod_rev.sum()
print(f"Top 20% of products drive {top20:.1%} of revenue (Pareto check).")
""")

md("""
## 8. RFM customer segmentation

Customers are scored 1-4 on Recency, Frequency and Monetary value, then grouped
into Premium / Gold / Silver / Standard tiers by their combined score.
""")
code(r"""
rfm = U.build_rfm(sales)
summary = U.segment_summary(rfm)
display(summary.round(2))

ax = summary.plot(x="Segment", y="Total_Revenue", kind="bar", legend=False,
                  color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"])
plt.title("Revenue by customer segment"); plt.ylabel("revenue ($)")
plt.tight_layout(); plt.show()
print("Revenue share by segment:",
      {r.Segment: f"{r.Revenue_Share:.1%}" for r in summary.itertuples()})
""")

md("""
## 9. Executive summary

*(Numbers regenerate from the cells above.)*

- **Value concentration:** Premium and Gold segments are a minority of customers
  but drive the majority of revenue, so retention spend should be tiered.
- **Acquisition is seasonal:** new-customer counts peak in a few months and dip in
  others, suggesting pre-emptive marketing ahead of weak months.
- **Retention compounds:** existing customers provide the more stable revenue base;
  the cohort matrix shows how quickly each intake decays.
- **Coupons:** the hypothesis test reports the real effect on transaction value —
  used to decide whether discounting is worth the margin hit.
- **Products:** a Pareto-style minority of products drives most revenue, informing
  inventory and promotion focus.

**Segment playbook:** Premium — loyalty and early access, not discounts;
Gold — nudge frequency toward Premium; Silver — targeted repeat-purchase offers;
Standard — welcome offers and re-engagement.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                             "language": "python"}
with open("E_Commerce_Analytics.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"Wrote notebook with {len(cells)} cells.")
