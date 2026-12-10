
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta

from src.data_loader import get_stock_data
from src.predictor import predict_stock, forecast_future
from src.model_manager import get_stock_model


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Stock Predictions",
    page_icon="📈",
    layout="wide"
)

st.title("AI Stock Predictions")
st.caption(
    "LSTM-powered historical analysis and experimental future forecasts."
)


# ==================================================
# USER INPUT
# ==================================================

col1, col2 = st.columns([2, 1])

with col1:
    ticker = st.text_input(
        "Enter Stock Ticker",
        value="RELIANCE.NS"
    ).strip().upper()

with col2:
    forecast_days = st.selectbox(
        "Forecast Period",
        options=[7, 30],
        format_func=lambda x: f"{x} Trading Days"
    )

generate = st.button(
    "Generate AI Prediction",
    type="primary",
    use_container_width=True
)


# ==================================================
# GENERATE PREDICTIONS
# ==================================================

if generate:

    if not ticker:
        st.error("Please enter a valid stock ticker.")

    else:

        try:

            # ------------------------------------------
            # DOWNLOAD STOCK DATA
            # ------------------------------------------

            with st.spinner(
                f"Downloading data and preparing the {ticker} model..."
            ):

                end_date = date.today() + timedelta(days=1)
                start_date = end_date - timedelta(days=365 * 10)

                data = get_stock_data(
                    ticker,
                    start_date.strftime("%Y-%m-%d"),
                    end_date.strftime("%Y-%m-%d")
                )

                # Check whether data exists
                if data is None or data.empty:
                    st.error(
                        "No stock data found. Check the ticker symbol."
                    )
                    st.stop()

                # --------------------------------------
                # NORMALIZE YAHOO FINANCE DATA
                # --------------------------------------

                if isinstance(data.columns, pd.MultiIndex):

                    close_columns = [
                        col for col in data.columns
                        if "Close" in col
                    ]

                    if not close_columns:
                        raise ValueError(
                            "Close price column not found."
                        )

                    data = data.loc[
                        :, close_columns[0]
                    ].to_frame(name="Close")

                elif "Close" in data.columns:

                    data = data[["Close"]].copy()

                else:

                    raise ValueError(
                        "Close price column not found."
                    )

                # Ensure Close is numeric
                data["Close"] = pd.to_numeric(
                    data["Close"],
                    errors="coerce"
                )

                data = data.dropna(
                    subset=["Close"]
                )

                if len(data) < 101:
                    raise ValueError(
                        "At least 101 valid closing prices are required."
                    )

                # Load existing model or train a new one
                model, scaler, training_info = get_stock_model(
                    ticker
                )

            # ------------------------------------------
            # GENERATE HISTORICAL AND FUTURE PREDICTIONS
            # ------------------------------------------

            with st.spinner("Generating AI predictions..."):

                historical = predict_stock(
                    data,
                    ticker
                )

                forecast = forecast_future(
                    data,
                    ticker,
                    days=forecast_days
                )

            # ------------------------------------------
            # CALCULATE PRICE METRICS
            # ------------------------------------------

            current_price = float(
                data["Close"].iloc[-1]
            )

            predicted_price = float(
                forecast["Predicted"].iloc[-1]
            )

            expected_change = (
                predicted_price - current_price
            )

            expected_change_pct = (
                expected_change / current_price * 100
                if current_price != 0 else 0
            )

            st.success(
                f"Predictions generated successfully for {ticker}."
            )

            # ------------------------------------------
            # MARKET PREDICTION SUMMARY
            # ------------------------------------------

            st.subheader("Market Prediction Summary")

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric(
                "Latest Closing Price",
                f"{current_price:,.2f}"
            )

            metric2.metric(
                f"{forecast_days}-Day Estimated Price",
                f"{predicted_price:,.2f}"
            )

            metric3.metric(
                "Estimated Price Change",
                f"{expected_change:+,.2f}"
            )

            metric4.metric(
                "Estimated Change (%)",
                f"{expected_change_pct:+.2f}%"
            )

            # ------------------------------------------
            # FUTURE FORECAST CHART
            # ------------------------------------------

            st.subheader(
                f"{forecast_days}-Trading-Day Forecast"
            )

            forecast_chart = forecast.rename(
                columns={
                    "Predicted": "Estimated Price"
                }
            )

            st.line_chart(
                forecast_chart,
                use_container_width=True
            )

            st.dataframe(
                forecast.style.format(
                    {"Predicted": "{:,.2f}"}
                ),
                use_container_width=True
            )

            
            # ------------------------------------------
            # HISTORICAL ACTUAL VS PREDICTED
            # ------------------------------------------

            st.subheader(
                "Historical Actual vs AI Predicted Prices"
            )

            # Determine the test-period boundary
            test_rows = int(
                training_info.get("testing_rows", 0)
            )

            if test_rows <= 0 or test_rows > len(historical):
                raise ValueError(
                    "Invalid test observations in training information."
                )

            # Separate training and testing predictions
            training_predictions = historical.iloc[:-test_rows]
            testing_predictions = historical.iloc[-test_rows:]

            test_start_date = testing_predictions.index[0]
            last_date = historical.index[-1]

            # Build interactive chart
            fig = go.Figure()

            # Actual closing prices
            fig.add_trace(
                go.Scatter(
                    x=historical.index,
                    y=historical["Actual"],
                    mode="lines",
                    name="Actual Price",
                    line=dict(
                        color="#38bdf8",
                        width=1.8
                    )
                )
            )

            # Predictions during training period
            fig.add_trace(
                go.Scatter(
                    x=training_predictions.index,
                    y=training_predictions["Predicted"],
                    mode="lines",
                    name="Training Predictions",
                    line=dict(
                        color="#a78bfa",
                        width=1.5
                    )
                )
            )

            # Predictions on unseen test period
            fig.add_trace(
                go.Scatter(
                    x=testing_predictions.index,
                    y=testing_predictions["Predicted"],
                    mode="lines",
                    name="Test Predictions",
                    line=dict(
                        color="#22c55e",
                        width=2
                    )
                )
            )

            # Highlight the test period
            fig.add_vrect(
                x0=test_start_date,
                x1=last_date,
                fillcolor="#22c55e",
                opacity=0.07,
                layer="below",
                line_width=0
            )

            # Mark the beginning of the test period
            fig.add_vline(
                x=test_start_date,
                line_dash="dash",
                line_color="#f59e0b",
                line_width=1.5,
                annotation_text="Test Period Begins",
                annotation_position="top left"
            )

            fig.update_layout(
                template="plotly_dark",
                height=550,
                hovermode="x unified",
                xaxis_title="Date",
                yaxis_title="Stock Price",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0
                ),
                margin=dict(
                    l=20,
                    r=20,
                    t=70,
                    b=20
                )
            )

            fig.update_xaxes(
                showgrid=False
            )

            fig.update_yaxes(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.15)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            
            # ------------------------------------------
            # MODEL EVALUATION
            # ------------------------------------------

            st.subheader("Model Evaluation")

            # Get the number of observations used for testing
            test_rows = int(
                training_info.get("testing_rows", 0)
            )

            # Evaluate only the held-out test observations
            evaluation_data = (
                historical.tail(test_rows)
                if test_rows > 0
                else historical.iloc[0:0]
            )

            if not evaluation_data.empty:

                actual = evaluation_data[
                    "Actual"
                ].to_numpy()

                predicted = evaluation_data[
                    "Predicted"
                ].to_numpy()

                # Mean Absolute Error
                mae = float(
                    np.mean(
                        np.abs(actual - predicted)
                    )
                )

                # Root Mean Squared Error
                rmse = float(
                    np.sqrt(
                        np.mean(
                            (actual - predicted) ** 2
                        )
                    )
                )

                eval1, eval2, eval3 = st.columns(3)

                eval1.metric(
                    "Test MAE",
                    f"{mae:,.2f}"
                )

                eval2.metric(
                    "Test RMSE",
                    f"{rmse:,.2f}"
                )

                eval3.metric(
                    "Test Observations",
                    f"{len(evaluation_data):,}"
                )

            else:

                st.warning(
                    "Unable to calculate test metrics for this dataset."
                )

            # ------------------------------------------
            # TRAINING INFORMATION
            # ------------------------------------------

            with st.expander("Model Training Information"):

                st.write(
                    f"**Ticker:** "
                    f"{training_info.get('ticker', ticker)}"
                )

                st.write(
                    f"**Training observations:** "
                    f"{training_info.get('training_rows', 'N/A')}"
                )

                st.write(
                    f"**Testing observations:** "
                    f"{training_info.get('testing_rows', 'N/A')}"
                )

                st.write(
                    f"**Training data start:** "
                    f"{training_info.get('data_start', 'N/A')}"
                )

                st.write(
                    f"**Training data end:** "
                    f"{training_info.get('data_end', 'N/A')}"
                )

            # ------------------------------------------
            # DISCLAIMER
            # ------------------------------------------

            st.warning(
                "AI forecasts are experimental model estimates, "
                "not guaranteed future market prices or investment "
                "advice. Forecasts are generated recursively, so "
                "uncertainty can increase with each predicted "
                "trading day."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.info(
                "Check your ticker, internet connection, model files, "
                "and terminal output for additional details."
            )


# ==================================================
# INITIAL PAGE MESSAGE
# ==================================================

else:

    st.info(
        "Enter a stock ticker, select a forecast period, "
        "and click Generate AI Prediction."
    )
