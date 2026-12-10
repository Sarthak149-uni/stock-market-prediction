
import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

SEQUENCE_LENGTH = 100
EPOCHS = 30
BATCH_SIZE = 32


# --------------------------------------------------
# TICKER UTILITIES
# --------------------------------------------------

def get_model_folder(ticker):

    safe_ticker = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        ticker.upper()
    )

    return MODEL_DIR / safe_ticker


# --------------------------------------------------
# DOWNLOAD STOCK DATA
# --------------------------------------------------


def download_stock_data(ticker):

    data = yf.download(
        ticker,
        period="10y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            f"No historical data found for {ticker}."
        )

    # Handle yfinance MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):

        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns:
        raise ValueError(
            "Downloaded data does not contain Close prices."
        )

    data = data[["Close"]].copy()

    data["Close"] = pd.to_numeric(
        data["Close"],
        errors="coerce"
    )

    data = data.dropna()

    if len(data) <= SEQUENCE_LENGTH + 30:
        raise ValueError(
            "Insufficient historical data to train this model."
        )

    return data



# --------------------------------------------------
# BUILD LSTM MODEL
# --------------------------------------------------

def build_model():

    model = Sequential()

    model.add(
        LSTM(
            50,
            return_sequences=True,
            input_shape=(SEQUENCE_LENGTH, 1)
        )
    )

    model.add(Dropout(0.2))

    model.add(
        LSTM(
            60,
            return_sequences=True
        )
    )

    model.add(Dropout(0.3))

    model.add(LSTM(80))

    model.add(Dropout(0.4))

    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    return model


# --------------------------------------------------
# TRAIN MODEL FOR SELECTED TICKER
# --------------------------------------------------

def train_ticker_model(ticker, force_retrain=False):

    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Please enter a valid stock ticker.")

    folder = get_model_folder(ticker)

    model_path = folder / "stock_lstm_model.keras"
    scaler_path = folder / "scaler.pkl"
    info_path = folder / "training_info.json"

    if (
        not force_retrain
        and model_path.exists()
        and scaler_path.exists()
        and info_path.exists()
    ):
        return {
            "status": "already_trained",
            "ticker": ticker,
            "model_path": str(model_path)
        }

    print(f"Downloading historical data for {ticker}...")

    data = download_stock_data(ticker)

    close_prices = data["Close"].to_numpy().reshape(-1, 1)

    # Chronological 80/20 split.
    train_size = int(len(close_prices) * 0.80)

    train_prices = close_prices[:train_size]

    # Fit scaler only on training data.
    scaler = MinMaxScaler()

    scaler.fit(train_prices)

    scaled_prices = scaler.transform(close_prices)

    x_train = []
    y_train = []

    x_test = []
    y_test = []

    # Create sequences without mixing training and test targets.
    for i in range(SEQUENCE_LENGTH, len(scaled_prices)):

        sequence = scaled_prices[
            i - SEQUENCE_LENGTH:i
        ]

        target = scaled_prices[i]

        if i < train_size:

            x_train.append(sequence)
            y_train.append(target)

        else:

            x_test.append(sequence)
            y_test.append(target)

    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)

    x_test = np.asarray(x_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError(
            "Not enough data to create training and test sequences."
        )

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    model = build_model()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    print(f"Training LSTM model for {ticker}...")

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.10,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=1
    )

    # Evaluate on unseen chronological test data.
    scaled_predictions = model.predict(
        x_test,
        verbose=0
    )

    predicted_prices = scaler.inverse_transform(
        scaled_predictions
    ).flatten()

    actual_prices = scaler.inverse_transform(
        y_test
    ).flatten()

    mae = float(
        mean_absolute_error(
            actual_prices,
            predicted_prices
        )
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual_prices,
                predicted_prices
            )
        )
    )

    # Save model and matching scaler.
    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(model_path)

    joblib.dump(
        scaler,
        scaler_path
    )

    
    training_info = {
        "ticker": ticker,
        "sequence_length": SEQUENCE_LENGTH,
        "training_rows": int(train_size),
        "testing_rows": int(len(x_test)),
        "epochs_completed": len(history.history["loss"]),
        "mae": mae,
        "rmse": rmse,
        "data_start": str(data.index[0]),
        "data_end": str(data.index[-1]),
        "test_start_date": str(data.index[train_size]),
        "test_end_date": str(data.index[-1])
    }


    with open(info_path, "w", encoding="utf-8") as file:
        json.dump(
            training_info,
            file,
            indent=4
        )

    print("\nTraining completed.")
    print(f"Ticker: {ticker}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    return {
        "status": "trained",
        "ticker": ticker,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "mae": mae,
        "rmse": rmse
    }


# --------------------------------------------------
# COMMAND-LINE EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train an LSTM stock prediction model."
    )

    parser.add_argument(
        "ticker",
        nargs="?",
        default="AAPL",
        help="Stock ticker, for example RELIANCE.NS"
    )

    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain even if a saved model already exists."
    )

    args = parser.parse_args()

    result = train_ticker_model(
        args.ticker,
        force_retrain=args.retrain
    )

    print("\nResult:")
    print(result)
