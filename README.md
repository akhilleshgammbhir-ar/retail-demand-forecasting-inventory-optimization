# Retail Demand Forecasting & Inventory Optimization

A Streamlit data science app using UCI Online Retail II. It cleans transaction data, aggregates weekly demand, evaluates a Holt-Winters time-series model on a chronological holdout, forecasts future weekly demand, and demonstrates safety-stock/reorder-point calculations.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The app retrieves the dataset from the UCI repository on first run; internet access is required.

## Dataset
UCI Online Retail II (Daqing Chen, 2012), 1,067,371 transactions from a UK-based online retailer.
https://archive.ics.uci.edu/dataset/502/online+retail+ii
DOI: https://doi.org/10.24432/C5CG6D
License: CC BY 4.0

## Methods
- Cleaning: parse dates, remove missing required fields, exclude cancelled invoices and non-positive quantities.
- Time series: weekly aggregation, chronological holdout of the final eight weeks.
- Forecasting: Holt-Winters Exponential Smoothing with additive trend and 13-week seasonality; linear-trend fallback if seasonal fitting fails.
- Evaluation: MAE, RMSE and MAPE on non-zero actual weeks.
- Inventory: illustrative safety stock and reorder point for ten highest-volume products.

## Inventory assumptions
Lead time and service-level factor are configurable in the app. The defaults are assumptions, not dataset facts. Replace them with real supplier lead times and business service-level targets before operational decisions.

## Limitations
The forecast aggregates overall weekly quantity; product-level inventory recommendations are a separate descriptive calculation. This is a demonstration on historical data from one retailer, not a production replenishment system.
