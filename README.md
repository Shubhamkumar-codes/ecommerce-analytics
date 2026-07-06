# 🛒 E-Commerce Customer Segmentation & Sales Intelligence

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shubhamkumar-codes/ecommerce-analytics/blob/main/E_Commerce_Analytics.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecommerce-analytics-shubham.streamlit.app)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Turns line-item transaction data from an online merchandise store (calendar year
2019) into customer and revenue intelligence: who the most valuable customers are,
how well the store retains each monthly cohort, whether coupons actually lift
transaction value, and which products and months drive revenue.

**👉 Live interactive dashboard:** https://ecommerce-analytics-shubham.streamlit.app
**👉 Full analysis notebook:** [`E_Commerce_Analytics.ipynb`](E_Commerce_Analytics.ipynb) (one-click *Open in Colab* above)

---

## What's inside

| Module | Technique | Question answered |
|---|---|---|
| Data cleaning & GMV | pandas | Parse, validate, derive line-level revenue |
| Seasonal acquisition | Time-series counts | Which months bring the most new customers? |
| Cohort retention | Cohort matrix | How fast does each monthly intake decay? |
| New vs existing revenue | Segmented aggregation | Is growth driven by acquisition or retention? |
| Coupon impact | **Welch t-test** | Do coupons change transaction value? (reported honestly) |
| Product & category | Pareto analysis | Which products/categories concentrate revenue? |
| Customer value tiers | **RFM segmentation** | Premium / Gold / Silver / Standard, by value |

## Tech stack
`Python` · `pandas` · `NumPy` · `SciPy` (hypothesis testing) · `matplotlib` · `Streamlit`

## Run it yourself

```bash
git clone https://github.com/Shubhamkumar-codes/ecommerce-analytics.git
cd ecommerce-analytics
pip install -r requirements.txt

# interactive dashboard
streamlit run app.py

# or open the notebook
jupyter notebook E_Commerce_Analytics.ipynb
```

## Repository layout

```
ecommerce-analytics/
├── app.py                      # Streamlit dashboard
├── ecom_utils.py               # shared data-loading, RFM, cohort, coupon-test helpers
├── build_notebook.py           # regenerates the notebook from plain Python
├── E_Commerce_Analytics.ipynb  # full analysis (renders on GitHub / Colab)
├── Online_Sales.csv            # line-item transactions, 2019 (52,924 rows)
├── requirements.txt
└── README.md
```

## Honesty note
Revenue is reported as GMV (quantity x price, before discount). The coupon test
prints its verdict straight from the computed t-statistic, so the conclusion
always matches the data. Note the metric matters: on gross basket value coupon
transactions test as larger, but that is not the same as coupons being
profitable — the discount and margin still have to be weighed. Stating the metric
explicitly is the point.

---
*Built by [Shubham Kumar](https://www.linkedin.com/in/shubhamkumar13911/) · [GitHub](https://github.com/Shubhamkumar-codes)*
