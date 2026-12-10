# 📈 AI Stock & Crypto Market Analysis Platform

An interactive **Streamlit-based market analysis dashboard** built with Python. It brings together market data, interactive charts, technical indicators, experimental LSTM forecasting, asset comparison, and financial-news headlines in a dark trading-terminal interface.

> **Project status:** Personal learning and portfolio project. Market data availability depends on Yahoo Finance and its data coverage. Model forecasts are experimental outputs—not investment recommendations.

<p align="center">
  <img src="assets/logo.png" alt="AI Stock and Crypto Market Analysis Platform logo" width="110" />
</p>

## ✨ Key features

### 📊 Market dashboard
- Explore supported NSE, BSE, US equity, index, and cryptocurrency symbols.
- Search for an asset using its ticker symbol.
- View market summaries, latest available prices, and price changes.
- Select supported historical or intraday intervals and date ranges.
- Enable periodic dashboard refresh.

### 📉 Interactive charts
- Candlestick, line, and area chart views.
- Volume visualization and VWAP overlay when the required data is available.
- Interactive Plotly charts for exploring price movements.

### 📐 Technical indicators
- Moving averages: MA50, MA100, and MA200.
- Relative Strength Index (RSI, 14-period).
- MACD (12, 26, 9), including signal line and histogram.
- Bollinger Bands (20-period SMA with two standard deviations).

### 🤖 Experimental LSTM forecasting
- Loads a saved TensorFlow/Keras model from `model/stock_lstm_model.keras`.
- Compares model outputs with historical observations.
- Displays a next-step estimate and recursive 7- and 30-business-day forecast visualizations.
- Uses a 100-observation input window in the prediction workflow.

### 📰 Market news
- Search Google News RSS headlines using a stock symbol (for example, RELIANCE, TCS, INFY, or HDFCBANK).
- Display up to 10 latest matching articles.
- Show each article's headline, publisher, publication date, and available summary.
- Open the original story using the article's **Read Full Article** link.
- Handle empty feeds and feed-loading errors with user-facing status messages.

### 🔍 Asset comparison and data export
- Compare two selected assets using normalized price charts and summary values.
- View the underlying market-data table.
- Download market data as a CSV file.

## 🧰 Technology stack

| Area | Technologies |
|---|---|
| Application / UI | Python, Streamlit, custom CSS |
| Market data | yfinance (Yahoo Finance data) |
| Data processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine learning | TensorFlow, Keras, LSTM |
| Preprocessing | scikit-learn, MinMaxScaler |
| News feed | feedparser, Google News RSS |
| Auto-refresh | streamlit-autorefresh |

## 🏗️ Application architecture

The application is organized around a Streamlit interface. Market data is retrieved through yfinance, processed with Pandas and NumPy, and presented through Plotly charts and dashboard components. Technical indicators are calculated from the price series. The prediction workflow loads the saved Keras model and prepares a rolling input sequence. The news page uses a separate helper to retrieve Google News RSS results and presents article details and source links.

```mermaid
flowchart TD
    A[User] --> B[Streamlit dashboard]
    B --> C[Market data: yfinance]
    B --> D[Saved LSTM model]
    B --> E[Google News RSS]
    C --> F[Pandas and NumPy processing]
    F --> G[Technical indicators]
    F --> H[Plotly visualizations]
    D --> I[Forecast outputs]
    E --> J[News helper: feedparser]
    G --> B
    H --> B
    I --> B
    J --> B
```

## 📁 Repository structure

```text
stock-market-prediction/
├── app.py                       # Main Streamlit application
├── assets/
│   └── logo.png                 # Application logo
├── model/
│   └── stock_lstm_model.keras   # Saved Keras model
├── pages/
│   ├── 1_Dashboard.py           # Dashboard page
│   ├── 2_Predictions.py         # Prediction page
│   └── 3_News.py                # Market news search and article cards
├── src/
│   ├── charts.py                # Chart helper
│   ├── data_loader.py           # Market-data loader
│   ├── indicators.py            # Indicator calculations
│   ├── news.py                  # Google News RSS helper
│   └── predictor.py             # LSTM prediction helper
├── .streamlit/
│   └── config.toml              # Streamlit configuration
├── .gitignore
├── .python-version              # Python runtime version
├── requirements.txt             # Python dependencies
├── train_model.py               # Model training script
└── README.md
```

## 🚀 Getting started

### Prerequisites
- Python 3.10 (the repository includes a `.python-version` file specifying the runtime).
- Git.
- Internet access for retrieving market data and news.

### 1. Clone the repository

```bash
git clone https://github.com/Sarthak149-uni/stock-market-prediction.git
cd stock-market-prediction
```

### 2. Create and activate a virtual environment

**Windows — PowerShell**
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows — Command Prompt**
```cmd
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux**
```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (commonly `http://localhost:8501`).

## 🧠 Model training

The repository includes `train_model.py`. The training script downloads historical AAPL closing-price data using yfinance, scales the series, trains an LSTM network, and saves the model to:

```text
model/stock_lstm_model.keras
```

To train the model again:

```bash
python train_model.py
```

The `model/` directory must exist before saving the trained model. The repository includes a saved model, so retraining is optional when that file is present.

## ☁️ Deployment

The project can be deployed as a Streamlit application using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Push the repository to GitHub.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create a new app and select this repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Deploy and review the build logs if installation or startup fails.

Use the Python version specified by `.python-version`. TensorFlow can make cloud installation larger and slower than a typical Streamlit application, so check the deployment logs and available resources if deployment fails.

## ⚠️ Important considerations

- **Educational use only:** Forecasts are experimental model outputs. They are not guaranteed to be accurate and are not financial advice.
- **Model generalization:** The included training script trains on AAPL historical closing prices. Applying the resulting model workflow to other symbols or asset classes does not mean it has been validated for them.
- **Market-data availability:** Historical and intraday data depend on Yahoo Finance/yfinance coverage, intervals, and service availability. Data may be delayed or incomplete.
- **News availability:** Headlines depend on the Google News RSS feed and may vary in availability, relevance, and publication time.
- **No trading execution:** This project is an analysis and visualization dashboard. It does not connect to a brokerage account or place trades.

## 🔭 Potential improvements

- Add a documented train/validation/test split and report MAE, RMSE, and MAPE.
- Evaluate and validate forecasting models separately for different assets and markets.
- Add automated tests for data loading, indicator calculations, and prediction preprocessing.
- Add screenshots or a short demonstration recording of the running application.
- Improve handling of invalid symbols, empty datasets, API throttling, and model-loading failures.
- Add model metadata and a reproducible training configuration.

## 👨‍💻 Author

**Sarthak Uniyal**

- GitHub: [@Sarthak149-uni](https://github.com/Sarthak149-uni)
- LinkedIn: [sarthakuniyalus](https://www.linkedin.com/in/sarthakuniyalus)

---

If you find this project useful, feel free to explore the code and share feedback.
