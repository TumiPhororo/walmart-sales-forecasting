# Walmart Weekly Sales Forecasting — Regression & Tree-Based Models

Independent analytics engagement forecasting weekly store-department sales using
Python, scikit-learn, and time-aware feature engineering. Compares a linear
regression baseline against tree-based models (Random Forest / XGBoost) and
evaluates using Weighted Mean Absolute Error (WMAE), the metric used in the
original Walmart Recruiting Kaggle competition, which weights holiday weeks 5x.

## Dataset

Source: [Walmart Recruiting - Store Sales Forecasting (Kaggle)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data)

Three files, merged on Store / Date (and Dept where applicable):
- `train.csv` — weekly sales by Store, Dept, Date (2010–2012), IsHoliday flag
- `features.csv` — Temperature, Fuel_Price, CPI, Unemployment, MarkDown1–5, IsHoliday
- `stores.csv` — Store Type (A/B/C) and Size

> Download the three CSVs from Kaggle and place them in `data/` before running
> the notebook (not redistributed here due to Kaggle's terms of use).

## Methodology

1. **Data Cleaning** — merge train + features + stores, handle NaN markdown
   values (mostly pre-Nov 2011, filled as 0 = "no promotion"), fix date types,
   dedupe IsHoliday columns from the merge.
2. **Exploratory Data Analysis** — sales trends by store type, holiday vs
   non-holiday sales uplift, seasonality by month and week-of-year.
3. **Feature Engineering** — lag features (t-1, t-52 week), week-of-year,
   days-to-nearest-holiday, store type/size encoding.
4. **Modelling** — Linear Regression baseline vs Random Forest vs XGBoost,
   time-based train/test split (no shuffling, to avoid leakage).
5. **Evaluation** — MAE and WMAE (holiday weeks weighted 5x) per model,
   actual-vs-predicted plots on the holdout period.
6. **Reporting layer** — Power BI dashboard (optional) comparing actual vs
   forecast sales by store/dept, built from the notebook's exported predictions.

## Key Findings

*(To be filled in once the notebook has been run against the real dataset —
placeholders below show the shape of what will go here.)*

- Best-performing model: **[TBD]**, WMAE of **[TBD]** vs **[TBD]** for the
  linear regression baseline
- Holiday weeks show a **[TBD]%** average sales uplift vs non-holiday weeks
- Store Type **[TBD]** shows the strongest/most volatile seasonal pattern
- Top predictive features: **[TBD]**

## Repository Structure

```
walmart-sales-forecasting/
├── README.md
├── data/                     # raw CSVs (not committed — see .gitignore)
├── notebook/
│   └── sales_forecasting.ipynb
└── charts/                   # exported PNGs for README / LinkedIn
```

## Tools & Technologies

Python (pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost) | Jupyter |
Power BI (optional reporting layer) | Git/GitHub

## Author

Reitumetsi Calvin Phororo
[GitHub](https://github.com/TumiPhororo) | [LinkedIn](https://linkedin.com/in/tumi-phororo-587640271)
