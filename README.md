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

| Model | MAE | WMAE |
|---|---|---|
| Linear Regression | 1,451 | 1,496 |
| Random Forest | **1,278** | **1,316** |

- **Random Forest outperformed the linear baseline by ~12%** on WMAE (1,316
  vs 1,496), the holiday-weighted metric used in the original Kaggle
  competition.
- **Holiday weeks show a 7.1% average sales uplift** vs non-holiday weeks.
- **Prior-year seasonal history dominates the model** — `Sales_Lag52` (same
  store/dept, same week one year prior) is by far the strongest predictor,
  followed by `Sales_Lag1` (previous week). Together these two lag features
  account for the large majority of feature importance, while macroeconomic
  inputs (CPI, unemployment, fuel price, temperature) contribute comparatively
  little.
- **Interpretation:** this indicates the model is primarily capturing
  recurring seasonal/holiday patterns rather than macroeconomic drivers of
  demand — a realistic and common finding in retail forecasting, and a
  reasonable basis for short-horizon (next-quarter) forecasting where recent
  history is the strongest signal available.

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
