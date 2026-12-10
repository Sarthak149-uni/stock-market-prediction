import streamlit as st
from datetime import date, timedelta
from src.data_loader import get_stock_data
from src.charts import candlestick_chart, rsi_chart
from src.indicators import add_indicators

st.title("Dashboard")

market = st.selectbox(
    "Market",
    ["NSE","BSE","US"]
)

symbol = st.text_input(
    "Stock",
    "RELIANCE"
)

if market == "NSE":
    ticker = symbol + ".NS"

elif market == "BSE":
    ticker = symbol + ".BO"

else:
    ticker = symbol

start_date = "2015-01-01"

# yfinance treats the end date as exclusive
end_date = (
    date.today() + timedelta(days=1)
).strftime("%Y-%m-%d")

data = get_stock_data(
    ticker,
    start_date,
    end_date
)

data = add_indicators(data)



# ==========================================
# MARKET SUMMARY
# ==========================================

if not data.empty:

    latest = data.iloc[-1]
    previous = data.iloc[-2] if len(data) > 1 else latest

    latest_price = float(latest["Close"])
    previous_close = float(previous["Close"])

    price_change = latest_price - previous_close

    change_percent = (
        (price_change / previous_close) * 100
        if previous_close != 0 else 0
    )

    day_high = float(latest["High"])
    day_low = float(latest["Low"])
    trading_volume = int(latest["Volume"])

    currency = "₹" if market in ["NSE", "BSE"] else "$"

    st.subheader(f"{ticker} Market Overview")

    # First row
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Latest Price",
        f"{currency}{latest_price:,.2f}"
    )

    col2.metric(
        "Daily Change",
        f"{price_change:+,.2f}",
        f"{change_percent:+.2f}%"
    )

    col3.metric(
        "Day High",
        f"{currency}{day_high:,.2f}"
    )

    # Second row
    col4, col5 = st.columns(2)

    col4.metric(
        "Day Low",
        f"{currency}{day_low:,.2f}"
    )

    col5.metric(
        "Trading Volume",
        f"{trading_volume:,}"
    )

    st.divider()



st.plotly_chart(
    candlestick_chart(data),
    use_container_width=True
)

st.plotly_chart(
    rsi_chart(data),
    use_container_width=True
)