import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

st.set_page_config(page_title="Bitcoin Price Prediction - LSTM", page_icon="₿", layout="wide")

LOOKBACK = 60

@st.cache_data(ttl=3600)
def load_bitcoin_data():
    data = yf.download("BTC-USD", period="max", interval="1d", auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError("Yahoo Finance did not return Bitcoin data.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data[["Close", "Volume"]].dropna()
    data.index = pd.to_datetime(data.index)
    return data

def add_indicators(data):
    result = data.copy()
    result["SMA_20"] = result["Close"].rolling(20).mean()
    result["SMA_50"] = result["Close"].rolling(50).mean()
    change = result["Close"].diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = (-change.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    result["RSI_14"] = 100 - (100 / (1 + rs))
    ema12 = result["Close"].ewm(span=12, adjust=False).mean()
    ema26 = result["Close"].ewm(span=26, adjust=False).mean()
    result["MACD"] = ema12 - ema26
    return result

@st.cache_resource(show_spinner=False)
def train_lstm(prices_tuple):
    prices = np.asarray(prices_tuple, dtype=np.float64)
    if len(prices) <= LOOKBACK + 30:
        raise ValueError("Not enough historical data to train the model.")

    # Convert raw prices into daily percentage returns to avoid scale-shift issues
    returns = (np.diff(prices) / prices[:-1]).reshape(-1, 1)

    split_index = int(len(returns) * 0.80)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(returns[:split_index])
    scaled = scaler.transform(returns)

    X_train, y_train, X_test, y_test = [], [], [], []
    test_dates_positions = []

    for target_index in range(LOOKBACK, len(scaled)):
        sequence = scaled[target_index - LOOKBACK:target_index, 0]
        target = scaled[target_index, 0]
        if target_index < split_index:
            X_train.append(sequence)
            y_train.append(target)
        else:
            X_test.append(sequence)
            y_test.append(target)
            test_dates_positions.append(target_index + 1)

    X_train = np.asarray(X_train).reshape(-1, LOOKBACK, 1)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test).reshape(-1, LOOKBACK, 1)
    y_test = np.asarray(y_test)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LOOKBACK, 1)),
        Dropout(0.1),
        LSTM(64),
        Dropout(0.1),
        Dense(25, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    early_stop = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        shuffle=False,
        callbacks=[early_stop],
        verbose=0
    )

    pred_returns_scaled = model.predict(X_test, verbose=0)
    pred_returns = scaler.inverse_transform(pred_returns_scaled).flatten()

    prev_actual_prices = prices[np.array(test_dates_positions) - 1]
    predictions = prev_actual_prices * (1 + pred_returns)
    actual = prices[test_dates_positions]

    return model, scaler, predictions, actual, test_dates_positions, history.history

def make_future_forecast(model, scaler, prices, days):
    prices = np.asarray(prices, dtype=np.float64)
    returns = (np.diff(prices) / prices[:-1]).reshape(-1, 1)
    scaled = scaler.transform(returns).flatten()

    window = list(scaled[-LOOKBACK:])
    last_price = prices[-1]
    future_prices = []

    for _ in range(days):
        x = np.asarray(window[-LOOKBACK:]).reshape(1, LOOKBACK, 1)
        next_scaled_ret = float(model.predict(x, verbose=0)[0, 0])
        window.append(next_scaled_ret)

        next_ret = scaler.inverse_transform([[next_scaled_ret]])[0, 0]
        last_price = last_price * (1 + next_ret)
        future_prices.append(last_price)

    return np.asarray(future_prices)

st.title("₿ Bitcoin Price Prediction Using LSTM")
st.write("A time-series forecasting project using historical BTC-USD closing prices from Yahoo Finance.")

with st.sidebar:
    st.header("Project settings")
    forecast_days = st.slider("Forecast days", min_value=1, max_value=14, value=7)
    st.caption("The model uses the previous 60 days of closing prices to predict the next day.")

try:
    with st.spinner("Downloading Bitcoin historical data..."):
        raw_data = load_bitcoin_data()
    data = add_indicators(raw_data)
except Exception as error:
    st.error(f"Could not load Bitcoin data: {error}")
    st.stop()

latest = data.iloc[-1]
previous = data.iloc[-2]
change = latest["Close"] - previous["Close"]
change_pct = (change / previous["Close"]) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest BTC close", f"${latest['Close']:,.2f}", f"{change_pct:+.2f}%")
c2.metric("24-hour change", f"${change:,.2f}")
c3.metric("24-hour volume", f"{latest['Volume']:,.0f}")
c4.metric("Data points", f"{len(data):,}")

st.subheader("Bitcoin historical price")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(data.index, data["Close"], label="BTC closing price")
ax.set_ylabel("Price (USD)")
ax.set_xlabel("Date")
ax.grid(alpha=0.25)
ax.legend()
st.pyplot(fig)
plt.close(fig)

with st.expander("Technical indicators (dashboard information)"):
    st.write("These indicators are displayed for market context. The LSTM model itself is trained on closing price returns.")
    st.dataframe(data[["Close", "SMA_20", "SMA_50", "RSI_14", "MACD"]].tail(10), use_container_width=True)

st.subheader("Train and evaluate the LSTM model")
st.write("Model architecture: LSTM(64) → Dropout(0.1) → LSTM(64) → Dropout(0.1) → Dense(25) → Dense(1).")
st.write("Data is split chronologically: first 80% for training and last 20% for testing.")

if st.button("Train LSTM and generate forecast", type="primary"):
    try:
        with st.spinner("Training the LSTM model. This may take a few minutes..."):
            model, scaler, predicted, actual, test_positions, history = train_lstm(tuple(data["Close"].astype(float).tolist()))

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mape = np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1e-8))) * 100
        r2 = r2_score(actual, predicted)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"${mae:,.2f}")
        m2.metric("RMSE", f"${rmse:,.2f}")
        m3.metric("MAPE", f"{mape:.2f}%")
        m4.metric("R²", f"{r2:.4f}")

        st.subheader("Actual vs LSTM predicted prices (test data)")
        test_dates = data.index[test_positions]
        result = pd.DataFrame({"Actual": actual, "LSTM prediction": predicted}, index=test_dates)
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(result.index, result["Actual"], label="Actual")
        ax.plot(result.index, result["LSTM prediction"], label="LSTM prediction")
        ax.set_ylabel("Price (USD)")
        ax.grid(alpha=0.25)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader(f"Next {forecast_days} day(s) Bitcoin price forecast")
        future_values = make_future_forecast(model, scaler, data["Close"].values, forecast_days)
        future_dates = pd.date_range(data.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq="D")
        forecast_df = pd.DataFrame({
            "Date": future_dates.date,
            "Predicted price (USD)": future_values
        })
        st.dataframe(forecast_df.style.format({"Predicted price (USD)": "${:,.2f}"}), use_container_width=True)

        fig, ax = plt.subplots(figsize=(12, 4))
        recent = data["Close"].tail(90)
        ax.plot(recent.index, recent.values, label="Historical close")
        ax.plot(future_dates, future_values, marker="o", label="LSTM forecast")
        ax.set_ylabel("Price (USD)")
        ax.grid(alpha=0.25)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download forecast CSV", csv, "bitcoin_lstm_forecast.csv", "text/csv")
        st.success("LSTM training and forecasting completed.")
    except Exception as error:
        st.error(f"Model training failed: {error}")

st.divider()
st.caption("")