
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import zipfile
import urllib.request

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Retail Demand Forecasting & Inventory Optimization")

st.write(
    "A practical analytics app that forecasts retail demand "
    "and demonstrates inventory reorder planning."
)


# --------------------------------------------------
# DATA LOADING AND CLEANING
# --------------------------------------------------

@st.cache_data(show_spinner="Downloading and loading retail dataset...")
def load_weekly_data():

    url = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

    with urllib.request.urlopen(url, timeout=300) as response:
        zip_data = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:

        excel_file = next(
            (
                name for name in archive.namelist()
                if name.lower().endswith(".xlsx")
            ),
            None
        )

        if excel_file is None:
            raise FileNotFoundError(
                "No Excel workbook found in the UCI dataset."
            )

        workbook = io.BytesIO(archive.read(excel_file))
        sheets = pd.read_excel(workbook, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)

    # Standardize column names
    df.columns = [
        str(col).strip().lower().replace(" ", "").replace("_", "")
        for col in df.columns
    ]

    df = df.rename(columns={
        "invoiceno": "invoice",
        "invoice": "invoice",
        "stockcode": "stock_code",
        "invoicedate": "invoice_date"
    })

    required = [
        "invoice",
        "stock_code",
        "quantity",
        "invoice_date"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Convert data types
    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"], errors="coerce"
    )

    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    # Remove missing values
    df = df.dropna(subset=required).copy()

    df["invoice"] = df["invoice"].astype(str)

    # Remove cancelled invoices
    df = df[
        ~df["invoice"].str.upper().str.startswith("C")
    ]

    # Retain positive sales quantities
    df = df[df["quantity"] > 0].copy()

    # Aggregate weekly demand
    weekly = (
        df.set_index("invoice_date")["quantity"]
        .resample("W-MON")
        .sum()
        .asfreq("W-MON", fill_value=0)
    )

    return df, weekly


# --------------------------------------------------
# FORECAST SETTINGS
# --------------------------------------------------

st.sidebar.header("Forecast settings")

horizon = st.sidebar.slider(
    "Forecast horizon (weeks)",
    min_value=4,
    max_value=16,
    value=8
)

lead_days = st.sidebar.number_input(
    "Assumed supplier lead time (days)",
    min_value=1,
    max_value=120,
    value=30
)

z_value = st.sidebar.select_slider(
    "Service-level factor (Z)",
    options=[1.28, 1.65, 1.96, 2.33],
    value=1.65
)


# --------------------------------------------------
# FORECAST BUTTON
# --------------------------------------------------

if st.button("Load data and generate forecast", type="primary"):
    st.session_state["run"] = True


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

if st.session_state.get("run", False):

    try:

        df, weekly = load_weekly_data()

        if len(weekly) < 30:
            st.error(
                "Not enough historical data for forecasting."
            )
            st.stop()

        train = weekly.iloc[:-8]
        test = weekly.iloc[-8:]

        # ------------------------------------------
        # MODEL TRAINING AND TESTING
        # ------------------------------------------

        with st.spinner("Training and evaluating forecasting model..."):

            try:

                fit = ExponentialSmoothing(
                    train,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=13,
                    initialization_method="estimated"
                ).fit(optimized=True)

                pred = fit.forecast(len(test))

                model_label = (
                    "Holt-Winters Exponential Smoothing "
                    "(13-week seasonality)"
                )

            except Exception:

                fit = ExponentialSmoothing(
                    train,
                    trend="add",
                    initialization_method="estimated"
                ).fit(optimized=True)

                pred = fit.forecast(len(test))

                model_label = (
                    "Holt Linear Exponential Smoothing (fallback)"
                )

            # Evaluation metrics
            mae = mean_absolute_error(test, pred)

            rmse = np.sqrt(
                mean_squared_error(test, pred)
            )

            actual = test.to_numpy()
            predicted = np.asarray(pred)

            non_zero = actual != 0

            mape = (
                np.mean(
                    np.abs(
                        (actual[non_zero] - predicted[non_zero])
                        / actual[non_zero]
                    )
                ) * 100
                if non_zero.any()
                else np.nan
            )

            # --------------------------------------
            # FINAL MODEL AND FUTURE FORECAST
            # --------------------------------------

            try:

                final_fit = ExponentialSmoothing(
                    weekly,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=13,
                    initialization_method="estimated"
                ).fit(optimized=True)

                future = final_fit.forecast(horizon)

            except Exception:

                final_fit = ExponentialSmoothing(
                    weekly,
                    trend="add",
                    initialization_method="estimated"
                ).fit(optimized=True)

                future = final_fit.forecast(horizon)

            future = future.clip(lower=0)

        # ------------------------------------------
        # KEY PERFORMANCE METRICS
        # ------------------------------------------

        a, b, c = st.columns(3)

        a.metric(
            "Clean transactions",
            f"{len(df):,}"
        )

        b.metric(
            "Test MAE",
            f"{mae:,.1f}"
        )

        c.metric(
            "Test RMSE",
            f"{rmse:,.1f}"
        )

        st.caption(
            f"Model: {model_label} | "
            f"Test set: final 8 weeks | "
            f"MAPE: {mape:.2f}% "
            "(calculated on non-zero actual demand)"
            if not np.isnan(mape)
            else f"Model: {model_label} | MAPE unavailable"
        )

        # ------------------------------------------
        # HISTORICAL DEMAND
        # ------------------------------------------

        st.subheader("Historical weekly demand")

        fig, ax = plt.subplots(figsize=(11, 4))

        ax.plot(weekly.index, weekly.values)

        ax.set_xlabel("Week")
        ax.set_ylabel("Units sold")
        ax.grid(alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        # ------------------------------------------
        # ACTUAL VS PREDICTED
        # ------------------------------------------

        st.subheader("Actual vs predicted — held-out test period")

        fig, ax = plt.subplots(figsize=(11, 4))

        ax.plot(
            train.index[-26:],
            train.values[-26:],
            label="Recent training history"
        )

        ax.plot(
            test.index,
            test.values,
            marker="o",
            label="Actual"
        )

        ax.plot(
            test.index,
            pred,
            marker="o",
            label="Predicted"
        )

        ax.legend()
        ax.set_ylabel("Units sold")
        ax.grid(alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        # ------------------------------------------
        # FUTURE DEMAND FORECAST
        # ------------------------------------------

        st.subheader(
            f"Next {horizon} weeks demand forecast"
        )

        forecast_df = future.rename(
            "Forecast units"
        ).to_frame()

        st.line_chart(forecast_df)

        st.dataframe(
            forecast_df.round(0),
            use_container_width=True
        )

        st.download_button(
            "Download forecast CSV",
            forecast_df.to_csv().encode("utf-8"),
            "demand_forecast.csv",
            "text/csv"
        )

        # ------------------------------------------
        # INVENTORY PLANNING
        # ------------------------------------------

        st.subheader("Illustrative inventory planning")

        latest = df["invoice_date"].max()

        recent = df[
            df["invoice_date"] >=
            latest - pd.Timedelta(days=90)
        ]

        top_codes = (
            df.groupby("stock_code")["quantity"]
            .sum()
            .nlargest(10)
            .index
        )

        rows = []

        for code in top_codes:

            product = recent[
                recent["stock_code"] == code
            ]

            daily = (
                product.set_index("invoice_date")["quantity"]
                .resample("D")
                .sum()
                .asfreq("D", fill_value=0)
            )

            avg = (
                float(daily.mean())
                if len(daily)
                else 0.0
            )

            std = (
                float(daily.std())
                if len(daily) > 1
                else 0.0
            )

            safety = (
                z_value * std * np.sqrt(lead_days)
            )

            reorder = (
                avg * lead_days + safety
            )

            description = ""

            if (
                "description" in product.columns
                and not product["description"].dropna().empty
            ):
                description = (
                    product["description"]
                    .dropna()
                    .mode()
                    .iloc[0]
                )

            rows.append({
                "Stock code": str(code),
                "Description": description,
                "Avg daily demand": round(avg, 2),
                "Safety stock (units)": int(np.ceil(safety)),
                "Reorder point (units)": int(np.ceil(reorder))
            })

        inventory = pd.DataFrame(rows)

        st.dataframe(
            inventory,
            use_container_width=True
        )

        st.download_button(
            "Download inventory recommendations CSV",
            inventory.to_csv(index=False).encode("utf-8"),
            "inventory_recommendations.csv",
            "text/csv"
        )

        st.info(
            "Inventory assumptions are illustrative. "
            "Replace lead time and service-level settings "
            "with actual supplier and business data."
        )

        st.success(
            "Analysis completed successfully."
        )

    except Exception as e:

        st.error(
            f"Could not complete the analysis: {e}"
        )

        st.info(
            "Check the app logs if the analysis fails. "
            "The first dataset download may take a few minutes."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Dataset: UCI Online Retail II (Daqing Chen, 2012). "
    "Positive quantities and cancelled invoices are handled "
    "during cleaning. Historical data does not guarantee "
    "future demand."
)
