"""
BTC/USD OHLCV Data Fetcher
Fetches historical candlestick data for BTC-USD using yfinance.
Supports multiple timeframes: 1h, 3h, 1d
"""

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import os

# Cache directory
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(CACHE_DIR, exist_ok=True)


def fetch_btc_ohlcv(interval="1h", lookback_candles=512, use_cache=True):
    """
    Fetch BTC/USD OHLCV data from Yahoo Finance.
    
    Args:
        interval: Candle interval - "1h", "3h", or "1d"
        lookback_candles: Number of historical candles to fetch (max 512 for Kronos)
        use_cache: Whether to use cached data
        
    Returns:
        pd.DataFrame with columns: timestamps, open, high, low, close, volume
    """
    cache_file = os.path.join(CACHE_DIR, f"btc_usd_{interval}.csv")
    
    # Map intervals to yfinance format and max periods
    interval_map = {
        "1h": {"yf_interval": "1h", "max_days": 729},   # yfinance max ~730 days for 1h
        "3h": {"yf_interval": "1h", "max_days": 729},   # Fetch 1h and resample to 3h
        "1d": {"yf_interval": "1d", "max_days": 3650},  # ~10 years for daily
    }
    
    if interval not in interval_map:
        raise ValueError(f"Unsupported interval: {interval}. Use '1h', '3h', or '1d'")
    
    config = interval_map[interval]
    
    # Calculate period to fetch enough candles
    if interval == "1h":
        days_needed = min(int(lookback_candles / 24 * 1.5) + 5, config["max_days"])
    elif interval == "3h":
        days_needed = min(int(lookback_candles * 3 / 24 * 1.5) + 5, config["max_days"])
    else:  # 1d
        days_needed = min(int(lookback_candles * 1.5) + 30, config["max_days"])
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_needed)
    
    print(f"📊 Fetching BTC/USD {interval} data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")
    
    # Fetch data
    ticker = yf.Ticker("BTC-USD")
    df = ticker.history(
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval=config["yf_interval"]
    )
    
    if df.empty:
        raise ValueError("No data returned from Yahoo Finance. Check your internet connection.")
    
    # Resample to 3h if needed
    if interval == "3h":
        df = df.resample("3h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()
    
    # Standardize column names to match Kronos format
    df = df.reset_index()
    
    # Handle different column names from yfinance
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "timestamps"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "timestamps"})
    else:
        df.columns.values[0] = "timestamps"
    
    df = df.rename(columns={
        "Open": "open",
        "High": "high", 
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })
    
    # Keep only needed columns
    df = df[["timestamps", "open", "high", "low", "close", "volume"]].copy()
    
    # Ensure timestamps are timezone-naive for Kronos compatibility
    df["timestamps"] = pd.to_datetime(df["timestamps"]).dt.tz_localize(None)
    
    # Remove any NaN rows
    df = df.dropna().reset_index(drop=True)
    
    # Take last N candles
    if len(df) > lookback_candles:
        df = df.tail(lookback_candles).reset_index(drop=True)
    
    print(f"✅ Fetched {len(df)} candles ({interval}) | "
          f"Range: {df['timestamps'].iloc[0]} → {df['timestamps'].iloc[-1]} | "
          f"Latest close: ${df['close'].iloc[-1]:,.2f}")
    
    # Cache to CSV
    if use_cache:
        df.to_csv(cache_file, index=False)
        print(f"💾 Cached to {cache_file}")
    
    return df


def generate_future_timestamps(last_timestamp, interval, pred_len):
    """
    Generate future timestamp series for prediction.
    
    Args:
        last_timestamp: Last historical timestamp
        interval: "1h", "3h", or "1d"
        pred_len: Number of future timestamps to generate
        
    Returns:
        pd.Series of future timestamps
    """
    freq_map = {"1h": "1h", "3h": "3h", "1d": "1D"}
    freq = freq_map[interval]
    
    future_timestamps = pd.date_range(
        start=last_timestamp + pd.Timedelta(freq),
        periods=pred_len,
        freq=freq
    )
    
    return pd.Series(future_timestamps)


if __name__ == "__main__":
    # Test all timeframes
    for tf in ["1h", "3h", "1d"]:
        print(f"\n{'='*60}")
        print(f"Testing {tf} timeframe")
        print(f"{'='*60}")
        df = fetch_btc_ohlcv(interval=tf, lookback_candles=400)
        print(f"Shape: {df.shape}")
        print(df.head())
        print(df.tail())
        print()
