
import json
import joblib

from pathlib import Path
from tensorflow.keras.models import load_model

from train_model import (
    get_model_folder,
    train_ticker_model
)


# --------------------------------------------------
# GET MODEL FILES
# --------------------------------------------------

def get_model_files(ticker):

    folder = get_model_folder(ticker)

    return {
        "folder": folder,
        "model": folder / "stock_lstm_model.keras",
        "scaler": folder / "scaler.pkl",
        "info": folder / "training_info.json"
    }


# --------------------------------------------------
# CHECK MODEL AVAILABILITY
# --------------------------------------------------

def model_exists(ticker):

    files = get_model_files(ticker)

    return all(
        files[key].exists()
        for key in ["model", "scaler", "info"]
    )


# --------------------------------------------------
# TRAIN MODEL IF REQUIRED
# --------------------------------------------------

def ensure_stock_model(ticker, force_retrain=False):

    files = get_model_files(ticker)

    if force_retrain or not model_exists(ticker):

        result = train_ticker_model(
            ticker,
            force_retrain=force_retrain
        )

    else:

        result = {
            "status": "already_trained",
            "ticker": ticker,
            "model_path": str(files["model"])
        }

    return result


# --------------------------------------------------
# LOAD MODEL AND SCALER
# --------------------------------------------------

def load_stock_model(ticker):

    files = get_model_files(ticker)

    if not model_exists(ticker):
        raise FileNotFoundError(
            f"No trained model found for {ticker}."
        )

    model = load_model(files["model"])

    scaler = joblib.load(files["scaler"])

    with open(
        files["info"],
        "r",
        encoding="utf-8"
    ) as file:

        training_info = json.load(file)

    return model, scaler, training_info


# --------------------------------------------------
# GET OR TRAIN STOCK MODEL
# --------------------------------------------------

def get_stock_model(ticker):

    ensure_stock_model(ticker)

    return load_stock_model(ticker)
