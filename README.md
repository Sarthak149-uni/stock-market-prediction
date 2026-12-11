# 📈 AI Stock & Crypto Market Analysis Platform

A Python and Streamlit application for exploring market data, technical indicators, experimental LSTM forecasts, asset comparisons, and financial news. The project includes a live dashboard and dedicated pages for stock analysis, model predictions, and news.

<p align="center">
  <a href="https://stock-market-prediction-4yjnxbzearyzniyzt3hdkz.streamlit.app/"><strong>🚀 Open Live Demo</strong></a>
</p>

> **Important:** This is an educational and portfolio project. Forecasts are experimental model estimates, not guaranteed future prices or investment recommendations. Market data and news availability depend on third-party services.

## ✨ Features

### 📊 Market dashboard
- Explore supported NSE, BSE, US equity, index, and cryptocurrency symbols through the main Streamlit dashboard.
- View market summaries, price movements, and interactive charts.
- Use chart views, market data tables, and CSV export where available.
- Compare selected assets using normalized price charts.

### 📈 Technical analysis
- Candlestick and volume visualizations.
- Moving averages (including MA50 and MA100 on the dedicated dashboard).
- RSI-based momentum analysis.
- Additional indicators and visualizations available in the main dashboard.

### 🤖 LSTM stock predictions
- Dedicated prediction page for ticker-specific LSTM models.
- Generate experimental 7-trading-day or 30-trading-day forecasts.
- View latest closing price, forecast estimate, and estimated change.
- Compare historical actual and predicted prices.
- Review test MAE, RMSE, test observations, and model training information.
- Uses a 100-observation input sequence and recursively predicts future values.

**Currently included trained ticker models:** `RELIANCE.NS` and `TCS.NS`.

### 📰 Market news
- Search stock-related headlines through Google News RSS.
- View article headlines, publisher, publication date, and available summaries.
- Open the original article from the news page.

## 🧰 Technology stack

| Area | Technologies |
|---|---|
| Application | Python, Streamlit |
| Market data | yfinance |
| Data processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine learning | TensorFlow, Keras, LSTM |
| Preprocessing and evaluation | scikit-learn, MinMaxScaler |
| Model persistence | Keras model files, joblib, JSON |
| News | feedparser, Google News RSS |

## 📸 Application Screenshots

### Application Overview
![Application Overview](assets/screenshots/overview.png)

### Market Dashboard
![Dashboard](assets/screenshots/dashboard.png)

### Technical Analysis
![Technical Analysis](assets/screenshots/technical-analysis.png)

### Live Market Chart
![Live Chart](assets/screenshots/live-chart.png)

### AI Stock Predictions
![Stock Predictions](assets/screenshots/predictions.png)

### Historical Actual vs Predicted
![Actual vs Predicted](assets/screenshots/actual-vs-predicted.png)

### Model Evaluation
![Model Evaluation](assets/screenshots/model-evaluation.png)

### Market News
![Market News](assets/screenshots/news.png)

## 🏗️ Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit application]
    UI --> DASH[Dashboard and analysis pages]
    UI --> PRED[Prediction page]
    UI --> NEWS[News page]
    DASH --> YF[yfinance market data]
    YF --> PROC[Pandas and NumPy processing]
    PROC --> IND[Technical indicators]
    PROC --> CHART[Plotly charts and tables]
    PRED --> MM[Model manager]
    MM --> MODEL[Per-ticker Keras model]
    MM --> SCALER[Matching scaler and training metadata]
    MODEL --> FORECAST[LSTM forecasts and historical predictions]
    NEWS --> RSS[Google News RSS via feedparser]
```

## 📁 Repository structure

```text
stock-market-prediction/
├── app.py
├── assets/
│   └── logo.png
├── model/
│   ├── RELIANCE_NS/
│   │   ├── stock_lstm_model.keras
│   │   ├── scaler.pkl
│   │   └── training_info.json
│   └── TCS_NS/
│       ├── stock_lstm_model.keras
│       ├── scaler.pkl
│       └── training_info.json
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Predictions.py
│   └── 3_News.py
├── src/
│   ├── charts.py
│   ├── data_loader.py
│   ├── indicators.py
│   ├── model_manager.py
│   ├── news.py
│   └── predictor.py
├── .streamlit/
│   └── config.toml
├── .gitignore
├── .python-version
├── requirements.txt
├── train_model.py
└── README.md
```

## 🚀 Run locally

### Prerequisites
- Python 3.10 (the repository's `.python-version` specifies this runtime).
- Git.
- Internet access for market data and news retrieval.

### 1. Clone the repository

```bash
git clone https://github.com/Sarthak149-uni/stock-market-prediction.git
cd stock-market-prediction
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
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

### 4. Start Streamlit

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

## 🧠 Train a ticker-specific model

The training script downloads approximately ten years of daily closing-price history for the ticker, fits a MinMaxScaler on the training portion, trains an LSTM model, evaluates it on a chronological holdout set, and saves the model artifacts in a ticker-specific folder.

For example, to train or retrain TCS:

```bash
python train_model.py TCS.NS --retrain
```

For Reliance:

```bash
python train_model.py RELIANCE.NS --retrain
```

Each ticker's folder contains:

- `stock_lstm_model.keras` — trained Keras model.
- `scaler.pkl` — scaler fitted for that model.
- `training_info.json` — training dates, sample counts, and evaluation metadata.

The prediction page expects the model, scaler, and metadata to match. If you retrain a ticker, keep and commit all three artifacts together. Training can take time and requires access to market data and sufficient compute resources.

## ☁️ Deployment

The live application is hosted on [Streamlit Community Cloud](https://share.streamlit.io/).

**Live demo:** https://stock-market-prediction-4yjnxbzearyzniyzt3hdkz.streamlit.app/

To deploy your own copy:
1. Fork or clone this repository to your GitHub account.
2. Connect the repository to Streamlit Community Cloud.
3. Select the `main` branch and `app.py` as the main file.
4. Deploy and review the application logs if dependency installation or startup fails.

The repository specifies Python 3.10. TensorFlow is a relatively large dependency; deployment resource limits and dependency compatibility should be checked in the cloud build logs.

## 🧪 Validation status

The deployed application has been manually checked for the following flows:

- Dashboard loads and displays market analysis.
- Prediction page generates 7-day and 30-day forecasts for the included ticker models.
- Historical prediction chart and model evaluation metrics are displayed.
- News page loads and displays search results.

This is a manual smoke-test record, not a formal automated test suite.

## ⚠️ Limitations and responsible use

- **Experimental forecasts:** LSTM forecasts are model outputs, not reliable guarantees of future market movement.
- **Recursive forecast uncertainty:** Each forecast step uses earlier predicted values, so uncertainty can accumulate over the forecast horizon.
- **Historical test metrics:** MAE and RMSE describe performance on the model's held-out historical test period; they do not guarantee future performance.
- **Ticker-specific artifacts:** A model and its scaler are trained together for a particular ticker. Do not mix artifacts between tickers.
- **External data dependencies:** Market data and news depend on Yahoo Finance and Google News RSS availability, coverage, and rate limits.
- **No trading functionality:** The application does not execute trades or connect to brokerage accounts.

## 🔭 Future improvements

- Add automated unit and integration tests.
- Add a model comparison workflow (for example, LSTM versus baseline and tree-based models).
- Track reproducible model versions and training configurations.
- Add more ticker-specific models after validating data quality and performance.
- Add screenshots and a short product walkthrough to this README.
- Improve caching, error handling, and model-loading behavior for cloud deployment.

## 👨‍💻 Author

**Sarthak Uniyal**

- GitHub: [@Sarthak149-uni](https://github.com/Sarthak149-uni)
- LinkedIn: [sarthakuniyalus](https://www.linkedin.com/in/sarthakuniyalus)

---

If you find this project useful, explore the code and share feedback.
