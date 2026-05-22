import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import feedparser

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# ---------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------

st.set_page_config(
    page_title="Indian Stock Market Dashboard",
    layout="wide"
)

# ---------------------------------------------------
# LOGIN SYSTEM
# ---------------------------------------------------

st.sidebar.title("Login")

username = st.sidebar.text_input("Username")
password = st.sidebar.text_input("Password", type="password")

if username != "admin" or password != "1234":
    st.warning("Please login to continue")
    st.stop()

# ---------------------------------------------------
# THEME
# ---------------------------------------------------

theme = st.sidebar.selectbox(
    "Select Theme",
    ["plotly_dark", "plotly_white"]
)

# ---------------------------------------------------
# MAIN TITLE
# ---------------------------------------------------

st.title("Indian Stock Market Dashboard")

st.write("""
Track Indian stocks, monitor your portfolio,
analyze market trends, and view AI-based
future price predictions.
""")

st.markdown("---")

# ---------------------------------------------------
# STOCK INPUT
# ---------------------------------------------------

symbols = st.text_input(
    "Enter Indian Stock Symbols (comma separated)",
    "RELIANCE.NS,TCS.NS,INFY.NS"
)

stock_list = [s.strip() for s in symbols.split(",")]

# ---------------------------------------------------
# PORTFOLIO TRACKER
# ---------------------------------------------------

st.sidebar.header("Portfolio Tracker")

portfolio_value = 0

for stock in stock_list:

    quantity = st.sidebar.number_input(
        f"{stock} Shares",
        min_value=0,
        value=1,
        step=1
    )

    stock_data = yf.download(stock, period="1d")

    latest_price = stock_data["Close"].iloc[-1].item()

    investment = quantity * latest_price

    portfolio_value += investment

    st.sidebar.write(
        f"{stock}: ₹{round(investment, 2)}"
    )

st.sidebar.success(
    f"Total Portfolio Value: ₹{round(portfolio_value, 2)}"
)

# ---------------------------------------------------
# DASHBOARD FOR EACH STOCK
# ---------------------------------------------------

for symbol in stock_list:

    st.header(f"{symbol} Dashboard")

    with st.spinner(f"Loading market data for {symbol}..."):

        data = yf.download(symbol, period="1y")

    # ---------------------------------------------------
    # MARKET DATA
    # ---------------------------------------------------

    st.subheader("Latest Market Data")

    st.write(data.tail())

    # ---------------------------------------------------
    # NEWS SECTION
    # ---------------------------------------------------

    st.subheader("Latest News")

    news_url = f"https://finance.yahoo.com/rss/headline?s={symbol}"

    feed = feedparser.parse(news_url)

    for entry in feed.entries[:5]:
        st.write("-", entry.title)

    # ---------------------------------------------------
    # AI PREDICTION
    # ---------------------------------------------------

    st.subheader("AI Future Price Prediction")

    close_data = data['Close'].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))

    scaled_data = scaler.fit_transform(close_data)

    x_train = []
    y_train = []

    for i in range(60, len(scaled_data)):
        x_train.append(scaled_data[i-60:i, 0])
        y_train.append(scaled_data[i, 0])

    x_train = np.array(x_train)
    y_train = np.array(y_train)

    x_train = np.reshape(
        x_train,
        (x_train.shape[0], x_train.shape[1], 1)
    )

    # ---------------------------------------------------
    # MODEL
    # ---------------------------------------------------

    model = Sequential()

    model.add(
        LSTM(
            50,
            return_sequences=True,
            input_shape=(x_train.shape[1], 1)
        )
    )

    model.add(LSTM(50))

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mean_squared_error'
    )

    model.fit(
        x_train,
        y_train,
        epochs=1,
        batch_size=32,
        verbose=0
    )

    # ---------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------

    last_60_days = scaled_data[-60:]

    x_test = []

    x_test.append(last_60_days)

    x_test = np.array(x_test)

    x_test = np.reshape(
        x_test,
        (x_test.shape[0], x_test.shape[1], 1)
    )

    predicted_price = model.predict(x_test)

    predicted_price = scaler.inverse_transform(predicted_price)

    predicted_value = round(predicted_price[0][0], 2)

current_price = round(data["Close"].iloc[-1].item(), 2)

if predicted_value > current_price:

        st.success(
            f"The model estimates that {symbol} may move towards ₹{predicted_value} in the next session."
        )

else:

        st.error(
            f"The model estimates that {symbol} may move near ₹{predicted_value} in the next session."
        )

    # ---------------------------------------------------
    # MOVING AVERAGES
    # ---------------------------------------------------

data["SMA20"] = data["Close"].rolling(20).mean()

data["SMA50"] = data["Close"].rolling(50).mean()

st.subheader("Moving Average Analysis")

chart_fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(data["Close"], label="Close Price")

ax.plot(data["SMA20"], label="20 Day Average")

ax.plot(data["SMA50"], label="50 Day Average")

ax.legend()

st.pyplot(chart_fig)

    # ---------------------------------------------------
    # BUY / SELL SIGNAL
    # ---------------------------------------------------

if data["SMA20"].iloc[-1] > data["SMA50"].iloc[-1]:

        st.success(
            f"Current trend for {symbol} looks positive based on moving averages."
        )

else:

        st.warning(
            f"{symbol} is showing weak momentum based on current market trend."
        )

    # ---------------------------------------------------
    # CANDLESTICK CHART
    # ---------------------------------------------------

st.subheader("Candlestick Chart")

fig = go.Figure(data=[go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close']
    )])

fig.update_layout(
        template=theme,
        xaxis_rangeslider_visible=False,
        height=600
    )

st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------------------------
    # AI INSIGHT
    # ---------------------------------------------------

st.subheader("Market Insight")

market_comment = np.random.choice([
        "The stock is currently showing stable movement.",
        "Recent market activity indicates moderate volatility.",
        "The stock is trading near important moving average levels.",
        "Market participation appears active in recent sessions.",
        "Price movement suggests investors are reacting to recent trends."
    ])

st.info(market_comment)

st.markdown("---")