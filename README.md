
# Retail Demand Forecasting & Inventory Optimization

An end-to-end Data Science project that analyzes historical retail transactions, forecasts future product demand, evaluates forecasting performance, and demonstrates inventory replenishment planning.

## Live Application

**Streamlit App:** [Open Retail Demand Forecasting Dashboard](https://akhilleshgammbhir-ar-retail-demand-forecasting-inven-app-sucynu.streamlit.app/)

## Project Objective

Retail businesses need to estimate future demand to plan inventory, reduce stockout risks, and make better replenishment decisions.

This project uses historical retail transaction data to:
- Analyze historical sales demand.
- Forecast demand for upcoming weeks.
- Evaluate forecasting performance using error metrics.
- Calculate illustrative safety stock and reorder points.
- Export forecast and inventory recommendations as CSV files.

## Dataset

**Source:** UCI Machine Learning Repository — Online Retail II

- Author: Daqing Chen (2012)
- Records: 1,067,371 original transactions
- Data source: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- DOI: https://doi.org/10.24432/C5CG6D
- License: CC BY 4.0

The dataset contains historical transactions from a UK-based online retailer.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Statsmodels
- Scikit-learn
- Streamlit
- Excel / CSV

## Project Workflow

1. Data collection from the UCI repository.
2. Data cleaning and preprocessing.
3. Removal of cancelled invoices and non-positive quantities.
4. Weekly demand aggregation.
5. Time-series model training and evaluation.
6. Future demand forecasting.
7. Inventory planning calculations.
8. Interactive dashboard and CSV exports.

## Forecasting Methodology

**Model:** Holt-Winters Exponential Smoothing

- Additive trend.
- Additive seasonality.
- 13-week seasonal period.
- Chronological train-test split.
- Final eight weeks reserved for testing.
- Holt linear trend fallback if seasonal model fitting fails.

The final forecasting model is fitted on the available weekly history to generate future demand estimates.

## Model Evaluation

Forecast performance is assessed using:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Penalizes larger prediction errors |
| MAPE | Measures percentage prediction error on non-zero actual demand |

The actual evaluation values are generated dynamically by the application and depend on the dataset and model execution.

## Inventory Optimization

The application demonstrates inventory planning for the ten highest-volume stock codes.

It calculates:

**Average Daily Demand**

Average quantity sold per day over the recent 90-day period.

**Safety Stock**

Safety Stock = Z × Daily Demand Standard Deviation × √Lead Time

**Reorder Point**

Reorder Point = (Average Daily Demand × Lead Time) + Safety Stock

Users can adjust:
- Supplier lead time.
- Service-level factor (Z).

These calculations are illustrative. Real business use requires actual supplier lead times, demand variability, and service-level targets.

## Dashboard Features

- Historical weekly demand visualization.
- Actual vs. predicted demand comparison.
- Future demand forecast.
- MAE, RMSE, and MAPE evaluation.
- Inventory recommendations.
- Forecast CSV download.
- Inventory recommendations CSV download.

## Limitations

- Forecasting is performed on aggregate weekly quantity, not separately trained for every product.
- Product-level inventory calculations are descriptive and separate from the aggregate forecast.
- The dataset represents one retailer's historical transactions.
- The inventory assumptions are illustrative, not verified operational settings.
- Historical demand does not guarantee future demand.

## Run Locally

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

An internet connection is required to retrieve the dataset from UCI on the first run.

## Author

**Akhilesh Gambhir**

Data Science | Data Analytics | Python | Machine Learning | Forecasting
