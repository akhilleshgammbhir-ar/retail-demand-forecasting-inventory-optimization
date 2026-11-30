import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📈", layout="wide")
st.title("📈 Retail Demand Forecasting & Inventory Optimization")
st.write("A practical analytics app that forecasts retail demand and demonstrates inventory reorder planning.")




@st.cache_data(show_spinner="Downloading and loading retail dataset...")
def load_weekly_data():
    import io
    import zipfile
    import urllib.request

    url = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

    with st.spinner("Downloading the official UCI retail dataset..."):
        with urllib.request.urlopen(url, timeout=300) as response:
            zip_data = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:
        excel_file = next(
            (name for name in archive.namelist()
             if name.lower().endswith(".xlsx")),
            None
        )

        if excel_file is None:
            raise FileNotFoundError("No Excel workbook found in the UCI dataset.")

        workbook = io.BytesIO(archive.read(excel_file))
        sheets = pd.read_excel(workbook, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)


    df.columns = [
        str(c).strip().lower().replace(" ", "").replace("_", "")
        for c in df.columns
    ]

    df = df.rename(columns={
        "invoiceno": "invoice",
        "invoice": "invoice",
        "stockcode": "stock_code",
        "invoicedate": "invoice_date"
    })

    required = ["invoice", "stock_code", "quantity", "invoice_date"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"], errors="coerce"
    )
    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    df = df.dropna(subset=required).copy()
    df["invoice"] = df["invoice"].astype(str)

    df = df[
        ~df["invoice"].str.upper().str.startswith("C")
    ]
    df = df[df["quantity"] > 0].copy()

    weekly = (
        df.set_index("invoice_date")["quantity"]
        .resample("W-MON")
        .sum()
        .asfreq("W-MON", fill_value=0)
    )

    return df, weekly

    weekly = df.set_index("invoice_date")["quantity"].resample("W-MON").sum().asfreq("W-MON", fill_value=0)
    return df, weekly

st.sidebar.header("Forecast settings")
horizon = st.sidebar.slider("Forecast horizon (weeks)", 4, 16, 8)
lead_days = st.sidebar.number_input("Assumed supplier lead time (days)", min_value=1, max_value=120, value=30)
z_value = st.sidebar.select_slider("Service-level factor (Z)", options=[1.28, 1.65, 1.96, 2.33], value=1.65)

if st.button("Load data and generate forecast", type="primary"):
    st.session_state["run"] = True

if st.session_state.get("run", False):
    try:
        df, weekly = load_weekly_data()
        if len(weekly) < 30:
            st.error("Not enough history for the selected forecasting workflow.")
            st.stop()

        train, test = weekly.iloc[:-8], weekly.iloc[-8:]
        with st.spinner("Training and evaluating the forecasting model..."):
            try:
                fit = ExponentialSmoothing(train, trend="add", seasonal="add",
                                           seasonal_periods=13,
                                           initialization_method="estimated").fit(optimized=True)
                pred = fit.forecast(len(test))
                model_label = "Holt-Winters Exponential Smoothing (13-week seasonality)"
            except Exception:
                fit = ExponentialSmoothing(train, trend="add",
                                           initialization_method="estimated").fit(optimized=True)
                pred = fit.forecast(len(test))
                model_label = "Holt Linear Exponential Smoothing (fallback)"

            mae = mean_absolute_error(test, pred)
            rmse = np.sqrt(mean_squared_error(test, pred))
            actual = test.to_numpy()
            mask = actual != 0
            mape = np.mean(np.abs((actual[mask] - np.asarray(pred)[mask]) / actual[mask])) * 100 if mask.any() else np.nan

            final_fit = ExponentialSmoothing(weekly, trend="add", seasonal="add",
                                             seasonal_periods=13,
                                             initialization_method="estimated").fit(optimized=True)
            future = final_fit.forecast(horizon).clip(lower=0)

        a,b,c = st.columns(3)
        a.metric("Clean transactions", f"{len(df):,}")
        b.metric("Test MAE", f"{mae:,.1f}")
        c.metric("Test RMSE", f"{rmse:,.1f}")
        st.caption(f"Model: {model_label} · Test set: final 8 weeks · MAPE: {mape:.2f}% (where actual demand is non-zero)")
        st.subheader("Historical weekly demand")
        fig, ax = plt.subplots(figsize=(11,4))
        ax.plot(weekly.index, weekly.values)
        ax.set_xlabel("Week"); ax.set_ylabel("Units sold"); ax.grid(alpha=.2)
        st.pyplot(fig); plt.close(fig)

        st.subheader("Actual vs predicted — held-out test period")
        fig, ax = plt.subplots(figsize=(11,4))
        ax.plot(train.index[-26:], train.values[-26:], label="Recent training history")
        ax.plot(test.index, test.values, marker="o", label="Actual")
        ax.plot(test.index, pred, marker="o", label="Predicted")
        ax.legend(); ax.set_ylabel("Units sold"); ax.grid(alpha=.2)
        st.pyplot(fig); plt.close(fig)

        st.subheader(f"Next {horizon} weeks demand forecast")
        forecast_df = future.rename("Forecast units").to_frame()
        st.line_chart(forecast_df)
        st.dataframe(forecast_df.round(0), use_container_width=True)
        st.download_button("Download forecast CSV", forecast_df.to_csv().encode("utf-8"),
                           "demand_forecast.csv", "text/csv")

        st.subheader("Illustrative inventory planning")
        latest = df["invoice_date"].max()
        recent = df[df["invoice_date"] >= latest - pd.Timedelta(days=90)]
        top_codes = df.groupby("stock_code")["quantity"].sum().nlargest(10).index
        rows = []
        for code in top_codes:
            p = recent[recent["stock_code"] == code]
            daily = p.set_index("invoice_date")["quantity"].resample("D").sum().asfreq("D", fill_value=0)
            avg = float(daily.mean()) if len(daily) else 0.0
            std = float(daily.std()) if len(daily) > 1 else 0.0
            safety = z_value * std * np.sqrt(lead_days)
            reorder = avg * lead_days + safety
            desc = p["description"].dropna().mode().iloc[0] if "description" in p and not p["description"].dropna().empty else ""
            rows.append({"Stock code": str(code), "Description": desc,
                         "Avg daily demand": round(avg,2),
                         "Safety stock (units)": int(np.ceil(safety)),
                         "Reorder point (units)": int(np.ceil(reorder))})
        inventory = pd.DataFrame(rows)
        st.dataframe(inventory, use_container_width=True)
        st.download_button("Download inventory recommendations CSV",
                           inventory.to_csv(index=False).encode("utf-8"),
                           "inventory_recommendations.csv", "text/csv")
        st.info("Inventory assumptions are illustrative. Replace lead time and service-level settings with actual supplier and business data before operational use.")
        st.success("Analysis completed. Metrics and recommendations above are generated from the selected dataset.")
    except Exception as e:
        st.error(f"Could not complete the analysis: {e}")
        st.info("If this is a deployment, check the app logs. The first data download may take a few minutes.")

st.markdown("---")
st.caption("Dataset: UCI Online Retail II (Daqing Chen, 2012). Positive quantities and cancelled invoices are handled during cleaning. Historical data does not guarantee future demand.")
