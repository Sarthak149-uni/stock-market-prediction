
import numpy as np
import pandas as pd

from src.model_manager import get_stock_model


SEQUENCE_LENGTH = 100


# --------------------------------------------------
# HISTORICAL TEST PREDICTIONS
# --------------------------------------------------

def predict_stock(data, ticker):

    if data is None or data.empty:
        raise ValueError("No stock data available.")

    if "Close" not in data.columns:
        raise ValueError("Close price column is missing.")

    close = pd.to_numeric(
        data["Close"],
        errors="coerce"
    ).dropna()

    if len(close) <= SEQUENCE_LENGTH:
        raise ValueError(
            "Insufficient closing-price history."
        )

    # Load model, scaler and training information.
    model, scaler, training_info = get_stock_model(ticker)

    # Require exact test-period metadata.
    if "test_start_date" not in training_info:
        raise ValueError(
            "Training metadata is outdated. "
            "Please retrain this ticker's model."
        )

    if "test_end_date" not in training_info:
        raise ValueError(
            "Test-period end date is missing. "
            "Please retrain this ticker's model."
        )

    test_start = pd.Timestamp(
        training_info["test_start_date"]
    )

    test_end = pd.Timestamp(
        training_info["test_end_date"]
    )

    # Scale using the original training scaler.
    scaled = scaler.transform(
        close.to_numpy().reshape(-1, 1)
    )

    # Find exact test-period positions.
    test_positions = np.flatnonzero(
        (close.index >= test_start)
        & (close.index <= test_end)
    )

    if len(test_positions) == 0:
        raise ValueError(
            "The model's test dates are not present "
            "in the downloaded stock data."
        )

    predictions_input = []

    for position in test_positions:

        if position < SEQUENCE_LENGTH:
            continue

        sequence = scaled[
            position - SEQUENCE_LENGTH:position
        ]

        predictions_input.append(sequence)

    if not predictions_input:
        raise ValueError(
            "Not enough historical observations "
            "before the test period."
        )

    x_test = np.asarray(
        predictions_input,
        dtype=np.float32
    )

    predictions = model.predict(
        x_test,
        verbose=0
    )

    predictions = scaler.inverse_transform(
        predictions.reshape(-1, 1)
    ).flatten()

    actual_positions = test_positions[
        test_positions >= SEQUENCE_LENGTH
    ]

    result = pd.DataFrame(
        {
            "Actual": close.iloc[
                actual_positions
            ].to_numpy(),

            "Predicted": predictions
        },
        index=close.index[actual_positions]
    )

    return result


# --------------------------------------------------
# FUTURE PRICE FORECASTING
# --------------------------------------------------

def forecast_future(data, ticker, days=7):

    if days < 1:
        raise ValueError(
            "Forecast days must be at least 1."
        )

    if data is None or data.empty:
        raise ValueError("No stock data available.")

    close = pd.to_numeric(
        data["Close"],
        errors="coerce"
    ).dropna()

    if len(close) < SEQUENCE_LENGTH:
        raise ValueError(
            "At least 100 valid closing prices are required."
        )

    model, scaler, training_info = get_stock_model(ticker)

    recent_prices = close.tail(
        SEQUENCE_LENGTH
    ).to_numpy().reshape(-1, 1)

    current_sequence = scaler.transform(
        recent_prices
    ).reshape(1, SEQUENCE_LENGTH, 1)

    future_predictions = []

    for _ in range(days):

        next_scaled = model.predict(
            current_sequence,
            verbose=0
        )

        next_scaled_value = float(
            next_scaled[0, 0]
        )

        future_predictions.append(
            next_scaled_value
        )

        next_step = np.array(
            [[[next_scaled_value]]],
            dtype=np.float32
        )

        current_sequence = np.concatenate(
            [
                current_sequence[:, 1:, :],
                next_step
            ],
            axis=1
        )

    future_prices = scaler.inverse_transform(
        np.array(
            future_predictions
        ).reshape(-1, 1)
    ).flatten()

    last_date = pd.Timestamp(
        close.index[-1]
    )

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days
    )

    forecast = pd.DataFrame(
        {
            "Predicted": future_prices
        },
        index=future_dates
    )

    return forecast
