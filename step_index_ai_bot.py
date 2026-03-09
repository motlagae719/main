"""
Step Index AI Trading Bot for MetaTrader 5
============================================
Uses a Random Forest classifier trained on pure price action features
(candle bodies, wicks, momentum) to predict the next candle direction
and execute BUY/SELL trades on Step Index via the MT5 Python API.

Credentials are loaded from environment variables — never hardcode them.
Set the following before running:
    MT5_LOGIN   – your MT5 account number (integer)
    MT5_PASSWORD – your MT5 account password
    MT5_SERVER  – broker server name, e.g. "Deriv-Demo"
"""

import os
import time
from datetime import datetime

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration – all sensitive values come from environment variables
# ---------------------------------------------------------------------------
def _require_env(name: str) -> str:
    """Return the value of an environment variable or raise if missing."""
    value = os.environ.get(name, "")
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{name}' is not set. "
            "Copy .env.example to .env and fill in your credentials."
        )
    return value


LOGIN = int(_require_env("MT5_LOGIN"))
PASSWORD = _require_env("MT5_PASSWORD")
SERVER = os.environ.get("MT5_SERVER", "Deriv-Demo")

SYMBOL = "Step Index"
TIMEFRAME = mt5.TIMEFRAME_M5       # 5-minute candles
HISTORICAL_BARS = 10_000           # bars used for training
LOT_SIZE = 0.1
MAGIC_NUMBER = 999111
CONFIDENCE_THRESHOLD = 0.65        # minimum prediction confidence to trade
LOOP_INTERVAL_SECONDS = 300        # wait between live-loop iterations (5 min)

# Stop-loss and take-profit offsets (in symbol points)
SL_POINTS = 500
TP_POINTS = 1000

# Maximum allowed slippage when sending a market order
SLIPPAGE_DEVIATION = 20


# ---------------------------------------------------------------------------
# MT5 connection helpers
# ---------------------------------------------------------------------------

def initialize_mt5() -> None:
    """Start MT5 and authenticate. Exits if connection fails."""
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")

    if not mt5.login(LOGIN, PASSWORD, SERVER):
        mt5.shutdown()
        raise RuntimeError(f"mt5.login() failed: {mt5.last_error()}")

    print(f"[MT5] Connected to {SERVER}")


# ---------------------------------------------------------------------------
# Data retrieval
# ---------------------------------------------------------------------------

def get_historical_data(symbol: str, timeframe: int, num_bars: int) -> pd.DataFrame:
    """Return a DataFrame of OHLCV bars from MT5."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
    if rates is None or len(rates) == 0:
        raise RuntimeError(
            f"Failed to fetch data for {symbol}: {mt5.last_error()}"
        )
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


# ---------------------------------------------------------------------------
# Feature engineering – pure price action
# ---------------------------------------------------------------------------

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive price-action features from raw OHLCV data:

    - body           : close – open  (positive = bullish, negative = bearish)
    - upper_wick     : high – max(open, close)
    - lower_wick     : min(open, close) – low
    - body_ratio     : body size relative to total candle range
    - body_lag_N     : body of N candles ago  (N = 1..5)
    - upper_wick_lagN: upper wick N candles ago
    - lower_wick_lagN: lower wick N candles ago
    - close_change_N : close price difference over N periods
    - volatility_5   : rolling 5-bar std-dev of close
    - target         : 1 if next close > current close else 0
    """
    d = df.copy()

    candle_range = d["high"] - d["low"]
    # Avoid division by zero on doji candles
    candle_range = candle_range.replace(0, np.nan)

    d["body"] = d["close"] - d["open"]
    d["upper_wick"] = d["high"] - d[["open", "close"]].max(axis=1)
    d["lower_wick"] = d[["open", "close"]].min(axis=1) - d["low"]
    d["body_ratio"] = d["body"].abs() / candle_range

    for lag in range(1, 6):
        d[f"body_lag_{lag}"] = d["body"].shift(lag)
        d[f"upper_wick_lag_{lag}"] = d["upper_wick"].shift(lag)
        d[f"lower_wick_lag_{lag}"] = d["lower_wick"].shift(lag)
        d[f"close_change_{lag}"] = d["close"].diff(lag)

    d["volatility_5"] = d["close"].rolling(5).std()

    # Label: 1 = next candle closes higher
    d["target"] = (d["close"].shift(-1) > d["close"]).astype(int)

    d.dropna(inplace=True)
    return d


def get_feature_columns(data: pd.DataFrame) -> list:
    """Return the list of feature column names (excludes raw OHLCV and target)."""
    exclude = {"time", "open", "high", "low", "close",
               "tick_volume", "spread", "real_volume", "target"}
    return [c for c in data.columns if c not in exclude]


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_model(
    symbol: str,
    timeframe: int,
    num_bars: int,
) -> tuple:
    """
    Fetch historical data, extract features, and train a Random Forest.

    Returns
    -------
    model         : fitted RandomForestClassifier
    scaler        : fitted StandardScaler
    feature_cols  : list of feature column names
    """
    print(f"[TRAIN] Fetching {num_bars} bars for {symbol} …")
    df = get_historical_data(symbol, timeframe, num_bars)

    print("[TRAIN] Engineering price-action features …")
    data = extract_features(df)

    feature_cols = get_feature_columns(data)
    X = data[feature_cols].values
    y = data["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("[TRAIN] Fitting Random Forest …")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"[TRAIN] Done — train acc: {train_acc:.3f} | test acc: {test_acc:.3f}")

    return model, scaler, feature_cols


# ---------------------------------------------------------------------------
# Trade execution
# ---------------------------------------------------------------------------

def ensure_symbol_visible(symbol: str) -> None:
    """Add the symbol to Market Watch if it is not already visible."""
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"Symbol '{symbol}' not found on this server.")
    if not info.visible:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Could not select symbol '{symbol}'.")


def get_pip_size(symbol: str) -> float:
    """Return the point size for the symbol (used for SL/TP offsets)."""
    info = mt5.symbol_info(symbol)
    return info.point if info else 1.0


def execute_trade(action: str) -> None:
    """
    Send a market order to MT5.

    Parameters
    ----------
    action : "BUY" or "SELL"
    """
    ensure_symbol_visible(SYMBOL)
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        print("[TRADE] Could not retrieve current tick; skipping trade.")
        return

    point = get_pip_size(SYMBOL)
    sl_offset = SL_POINTS * point
    tp_offset = TP_POINTS * point

    if action == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        sl = price - sl_offset
        tp = price + tp_offset
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
        sl = price + sl_offset
        tp = price - tp_offset

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": LOT_SIZE,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": SLIPPAGE_DEVIATION,
        "magic": MAGIC_NUMBER,
        "comment": "StepIdx AI Bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        retcode = result.retcode if result else "N/A"
        print(f"[TRADE] Order failed — retcode={retcode} | {mt5.last_error()}")
    else:
        print(f"[TRADE] {action} executed at {price:.5f} | ticket={result.order}")


# ---------------------------------------------------------------------------
# Live prediction helper
# ---------------------------------------------------------------------------

def predict_next_direction(
    model: RandomForestClassifier,
    scaler: StandardScaler,
    feature_cols: list,
) -> tuple:
    """
    Fetch the latest candles, extract features for the most recent complete
    candle, and return (prediction, confidence).

    Returns
    -------
    prediction  : 1 (BUY) or 0 (SELL)
    confidence  : float in [0, 1]
    """
    # Fetch enough bars to safely produce at least 2 rows after feature
    # engineering (which drops up to 5 lag rows + 1 target shift row = 6 rows).
    df = get_historical_data(SYMBOL, TIMEFRAME, 100)
    data = extract_features(df)

    if len(data) < 2:
        raise RuntimeError(
            "Not enough data rows after feature engineering to make a prediction. "
            f"Got {len(data)} row(s); need at least 2."
        )

    # Use the second-to-last row so we have a fully completed candle
    current_row = data.iloc[-2:-1][feature_cols].values
    current_row_scaled = scaler.transform(current_row)

    prediction = model.predict(current_row_scaled)[0]
    proba = model.predict_proba(current_row_scaled)[0]
    confidence = float(max(proba))

    return int(prediction), confidence


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    initialize_mt5()

    try:
        model, scaler, feature_cols = train_model(
            SYMBOL, TIMEFRAME, HISTORICAL_BARS
        )
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}")
        mt5.shutdown()
        return

    print("\n[BOT] Live trading loop started. Press Ctrl+C to stop.\n")

    try:
        while True:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                prediction, confidence = predict_next_direction(
                    model, scaler, feature_cols
                )

                if confidence >= CONFIDENCE_THRESHOLD:
                    direction = "BUY" if prediction == 1 else "SELL"
                    print(
                        f"[{now}] Signal: {direction} "
                        f"(confidence={confidence:.2f})"
                    )
                    execute_trade(direction)
                else:
                    print(
                        f"[{now}] Signal: WAIT "
                        f"(confidence too low: {confidence:.2f})"
                    )

            except Exception as exc:
                print(f"[{now}] Loop error: {exc}")

            time.sleep(LOOP_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\n[BOT] Stopped by user.")
    finally:
        mt5.shutdown()
        print("[BOT] MT5 connection closed.")


if __name__ == "__main__":
    main()
