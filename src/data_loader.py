
import yfinance as yf
import pandas as pd


def get_stock_data(ticker, start, end):

    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            f"No stock data found for {ticker}."
        )

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Required columns for dashboard charts
    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required stock columns: {missing_columns}"
        )

    # Keep only required columns
    data = data[required_columns].copy()

    # Convert columns to numeric values
    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Remove invalid rows
    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    if data.empty:
        raise ValueError("No valid stock records available.")

    return data
