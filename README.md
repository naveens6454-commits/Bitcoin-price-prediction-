# Bitcoin Price Prediction Using LSTM

This project uses **only one prediction algorithm: LSTM (Long Short-Term Memory)**.

## Features
- Downloads BTC-USD historical data from Yahoo Finance using yfinance.
- Displays latest closing price, daily change, volume and historical chart.
- Displays SMA, RSI and MACD as dashboard indicators (they are not model inputs).
- Trains an LSTM using the previous 60 daily closing prices.
- Uses a chronological 80% training / 20% testing split.
- Reports MAE, RMSE, MAPE and R-squared.
- Plots actual versus predicted test prices.
- Forecasts 1 to 14 future days.
- Allows forecast CSV download.

## Setup (Windows)

Install Python 3.10 or 3.11, then open Command Prompt in this project folder.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the website:

```bash
python -m streamlit run app.py
```

## Model architecture

`LSTM(50, return_sequences=True) -> Dropout(0.2) -> LSTM(50) -> Dropout(0.2) -> Dense(25) -> Dense(1)`

- Input window: previous 60 daily closing prices.
- Target: next day's closing price.
- Scaling: MinMaxScaler, fitted only on the training period.
- Optimizer: Adam.
- Loss: Mean Squared Error.
- Early stopping: validation loss, patience 4.

## Important
The technical indicators are shown for analysis but the model is trained only on closing prices. Forecasts are experimental estimates and are not guaranteed to predict actual market prices.
