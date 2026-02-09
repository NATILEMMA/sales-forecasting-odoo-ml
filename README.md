# Sales Forecasting for Odoo 17 Using Machine Learning

Predicts future revenue and quantities using regression ML models
trained on live Odoo sale order data.

## What This Module Does

| Feature | Detail |
|---|---|
| **Data source** | `sale.order` + `sale.order.line` (confirmed only) |
| **Granularity** | Monthly or Weekly |
| **ML models** | Linear Regression, Random Forest, Auto-select |
| **Forecast window** | Configurable (next N months/weeks) |
| **Filters** | By product, customer, date range |
| **Output** | Actual vs Predicted chart, variance table, RMSE/MAE/R2 |

## ML Pipeline

```
sale.order.line
    -> Aggregate by period
    -> Feature engineering (lag, rolling mean, sin/cos seasonality)
    -> Temporal train/val split (80/20)
    -> StandardScaler (fit on train only)
    -> Train: Linear Regression + Random Forest
    -> Auto-select by RMSE
    -> Iterative recursive forecast
    -> Write results to sale.forecast.line
```

## Module Structure

```
sales_forecasting/
├── __manifest__.py
├── __init__.py
├── models/
│   ├── __init__.py
│   └── sale_forecast.py
├── views/
│   ├── sale_forecast_views.xml
│   └── menu_views.xml
└── security/
    └── ir.model.access.csv
```

## ML Metrics

| Metric | Target |
|---|---|
| RMSE | Lower is better |
| MAE | Lower is better |
| R2 | >= 0.80 |

## Installation

```bash
pip install numpy pandas scikit-learn
```

Copy module to addons path, restart Odoo, install from Apps.

```
Sales > Forecasting > Sales Forecasts > New
```

## Dependencies

- Python 3.11+, Odoo 17.0
- numpy, pandas, scikit-learn
