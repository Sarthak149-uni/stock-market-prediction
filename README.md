# 📈 AI Stock & Crypto Market Analysis Platform

An interactive **Streamlit market-analysis dashboard** built with Python. It combines market data from Yahoo Finance, Plotly visualizations, technical indicators, an experimental LSTM forecasting workflow, and a financial-news feed in a dark trading-terminal interface.

> **Project status:** Personal learning / portfolio project. Market data availability depends on Yahoo Finance. Forecasts are experimental model outputs and must not be treated as investment recommendations.

<p align="center">
  <img src="assets/logo.png" alt="Project logo" width="110" />
</p>

## ✨ Features

### Market dashboard
- Market selection for NSE, BSE, US equities, and supported cryptocurrencies.
- Searchable/custom ticker symbol input.
- Intraday and historical intervals, with selectable date ranges for supported historical views.
- Optional automatic refresh with configurable intervals.
- Latest price and market summary components.

### Interactive price charts
- Candlestick, line, and area chart styles.
- Volume bars and VWAP overlay where data is available.
- Interactive Plotly charts.

### Technical analysis
- Moving averages: MA50, MA100, and MA200.
- Relative Strength Index (RSI, 14-period).
- MACD (12, 26, 9), including signal line and histogram.
- Bollinger Bands (20-period SMA with two standard deviations).

### LSTM prediction experiments
- Loads a Keras LSTM model from `model/stock_lstm_model.keras`.
- Compares model predictions with historical values.
- Displays a next-day estimate and recursive 7- and 30-business-day forecast visualizations.
- Uses a 100-observation input window for the prediction sequence.

### News and comparison
- Retrieves market-related headlines through a Google News RSS query.
- Compares two selected assets using normalized price charts and summary values.
- Includes a raw market-data view.

## 🧰 Tech stack

| Area | Technologies |
|---|---|
| App / UI | Python, Streamlit, custom CSS |
| Market data | yfinance (Yahoo Finance data) |
| Data processing | Pandas, NumPy |
| Charts | Plotly |
| Machine learning | TensorFlow / Keras, LSTM |
| Preprocessing | scikit-learn (MinMaxScaler) |
| News feed | feedparser (Google News RSS) |
| Refresh | streamlit-autorefresh |

## 🗂️ Repository structure

```text
stock-market-prediction/
├── app.py                       # Main live market dashboard
├── assets/
│   └── logo.png                 # Application logo
├── model/
│   └── stock_lstm_model.keras   # Saved Keras model
├── pages/
│   ├── 1_Dashboard.py           # Additional dashboard page
│   ├── 2_Predictions.py         # Additional prediction page
│   └── 3_News.py                # Additional news page
├── src/
│   ├── charts.py                # Candlestick chart helper
│   ├── data_loader.py           # Yahoo Finance data loader
│   ├── indicators.py            # Indicator helper functions
│   ├── news.py                  # RSS news helper
│   └── predictor.py             # LSTM prediction helper
├── .streamlit/
│   └── config.toml              # Streamlit theme and server config
├── .gitignore
├── .python-version              # Python 3.10
├── requirements.txt
├── train_model.py               # LSTM model training script
└── README.md
```

## 🚀 Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Sarthak149-uni/stock-market-prediction.git
cd stock-market-prediction
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) in the terminal. Open it in your browser.

## 🧠 Model training

The repository includes `train_model.py`, which downloads historical AAPL closing-price data through yfinance, scales the series, builds an LSTM network, trains it, and saves the model to:

```text
model/stock_lstm_model.keras
```

To train it again:

```bash
python train_model.py
```

The training script expects the `model/` directory to exist. The committed model file is already included, so model retraining is optional for a local run.

## ☁️ Deployment

This is a Streamlit application and can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Push the repository to your GitHub account.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Create a new app and select this repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Deploy the app.

Use **Python 3.10** as the runtime version to match the repository's `.python-version` file. Check the deployment logs if a dependency or model-loading issue occurs. The TensorFlow dependency can make cloud installation heavier than a typical Streamlit app.

## ⚠️ Important limitations

- **Not financial advice:** Forecasts are experimental outputs from a machine-learning model. They are not guaranteed to be accurate and should not be used alone to make trading or investment decisions.
- **Model validation:** The current training script trains on AAPL historical closing prices. The app can display predictions for other selected assets, but this does not establish that the model is calibrated or validated for every ticker, market, or asset class.
- **Data dependency:** Price history and intraday availability depend on Yahoo Finance/yfinance coverage, rate limits, and market-data delays.
- **News dependency:** Headlines are fetched from Google News RSS; feed availability and relevance may vary.
- **No execution or brokerage integration:** The project is an analysis and visualization dashboard; it does not place trades.

## 🔭 Potential next improvements

- Add a documented train/validation/test split and report forecasting metrics (MAE, RMSE, MAPE).
- Evaluate the model separately for each supported asset instead of assuming one trained model generalizes across markets.
- Add automated tests for data loading, indicator calculations, and prediction preprocessing.
- Add screenshots or a short demo recording of the running dashboard.
- Improve error handling for unavailable symbols, empty data, and external data-source failures.

## 👨‍💻 Author

**Sarthak Uniyal**

- GitHub: [@Sarthak149-uni](https://github.com/Sarthak149-uni)
- LinkedIn: [sarthakuniyalus](https://www.linkedin.com/in/sarthakuniyalus)

---

If you find this project useful, feel free to explore the repository and share feedback.
