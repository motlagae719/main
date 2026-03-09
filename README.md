# Step Index AI Trading Bot

A Python trading bot for the **Step Index** (synthetic index) that:

1. Connects to **MetaTrader 5** via the official Python API.
2. Fetches thousands of historical candles to learn pure price action.
3. Engineers price-action features (candle bodies, wicks, momentum, volatility).
4. Trains a **Random Forest** classifier to predict each candle's direction.
5. Runs a live loop that generates BUY/SELL signals and executes trades when
   the model's confidence exceeds a configurable threshold.

---

## Quick start

### 1. Prerequisites

| Requirement | Notes |
|-------------|-------|
| Windows | MetaTrader 5 Python library requires Windows |
| MetaTrader 5 desktop app | Must be running while the bot is active |
| Python ≥ 3.9 | Tested on 3.10 / 3.11 |

Enable algorithmic trading in MT5:  
**Tools → Options → Expert Advisors → Allow algorithmic trading**

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set credentials

Copy `.env.example` to `.env` and fill in your real values:

```bash
cp .env.example .env
```

```ini
# .env
MT5_LOGIN=YOUR_ACCOUNT_NUMBER
MT5_PASSWORD=YourPasswordHere
MT5_SERVER=Deriv-Demo
```

> **Security:** `.env` is listed in `.gitignore` and will never be committed.
> Never share your real password in code or chat messages.

### 4. Run the bot

```bash
python step_index_ai_bot.py
```

The bot will:
- Train the AI model on the last 10,000 five-minute candles of Step Index.
- Enter a live loop, evaluating the latest candle every 5 minutes.
- Print the signal (BUY / SELL / WAIT) and execute trades in MT5.

---

## Configuration

All tuneable constants are at the top of `step_index_ai_bot.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `SYMBOL` | `"Step Index"` | MT5 symbol name |
| `TIMEFRAME` | `mt5.TIMEFRAME_M5` | Candle timeframe |
| `HISTORICAL_BARS` | `10,000` | Training data size |
| `LOT_SIZE` | `0.1` | Trade volume |
| `CONFIDENCE_THRESHOLD` | `0.65` | Min. model confidence to trade |
| `LOOP_INTERVAL_SECONDS` | `300` | Seconds between live-loop iterations |

---

## How it learns price action

The feature engineering step (`extract_features`) teaches the model to
recognise candle patterns without indicator lag:

- **body** – `close − open` (sign = direction, magnitude = conviction)
- **upper_wick / lower_wick** – rejection signals at highs and lows
- **body_ratio** – body size as a fraction of the full candle range
- **lagged features** (1–5 bars back) – pin bars, engulfing candles, etc.
- **rolling volatility** – 5-bar std-dev of close price
- **close changes** over 1–5 bars – momentum / trend context

The **Random Forest** (200 trees, depth 12) finds non-linear combinations of
these features that historically precede up or down moves.

---

## Disclaimer

This bot is provided for **educational and research purposes only**.  
Machine learning models do not guarantee future profit.  
Always back-test and paper-trade before risking real funds.  
Synthetic indices carry significant risk.