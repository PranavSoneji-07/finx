import yfinance as yf
import pandas as pd
import numpy as np
import os

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]
START_DATE = "2006-01-01"
END_DATE = "2020-12-31"
CONTEXT_VECTOR_SIZE = 128
OUTPUT_FILE = "research_dataset_2006_2020.parquet"

def calculate_ticker_blind_features(df):
    df = df.copy()
    
    # Check if data is sufficient
    if len(df) < 60:
        return pd.DataFrame() 

    # 1. Log Returns
    df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 2. RSI (Normalized 0-1)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi_scaled'] = df['rsi'] / 100.0
    
    # 3. MACD (Normalized)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df['macd_norm'] = macd / df['Close']
    df['macd_signal_norm'] = macd.ewm(span=9, adjust=False).mean() / df['Close']
    
    # 4. Bollinger %B
    sma20 = df['Close'].rolling(window=20).mean()
    std20 = df['Close'].rolling(window=20).std()
    upper = sma20 + (2 * std20)
    lower = sma20 - (2 * std20)
    df['bb_percent_b'] = (df['Close'] - lower) / (upper - lower)
    
    # 5. SMA Ratios
    df['sma_30_ratio'] = df['Close'] / df['Close'].rolling(window=30).mean()
    df['sma_60_ratio'] = df['Close'] / df['Close'].rolling(window=60).mean()
    
    # 6. Relative Volume
    df['vol_rel'] = df['Volume'] / df['Volume'].rolling(window=20).mean()

    # Drop NaNs (First 60 rows)
    df.dropna(inplace=True)
    
    # Select features
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'log_returns', 'rsi_scaled', 'macd_norm', 'macd_signal_norm', 
        'bb_percent_b', 'sma_30_ratio', 'sma_60_ratio', 'vol_rel'
    ]
    
    return df[features].copy()

def main():
    print(f"Starting Robust Data Pipeline...")
    all_data = []

    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        
        
        try:
            raw_df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            continue

        if raw_df.empty:
            print(f"Warning: No data for {ticker}")
            continue

        if isinstance(raw_df.columns, pd.MultiIndex):
            raw_df.columns = raw_df.columns.get_level_values(0)

        processed_df = calculate_ticker_blind_features(raw_df)
        
        if processed_df.empty:
            print(f"Skipping {ticker} (insufficient data after cleaning)")
            continue

        
        processed_df['ticker'] = ticker
      
        context_data = np.zeros((len(processed_df), CONTEXT_VECTOR_SIZE), dtype=np.float32)
        context_cols = pd.DataFrame(
            context_data, 
            columns=[f'ctx_{i}' for i in range(CONTEXT_VECTOR_SIZE)], 
            index=processed_df.index
        )
      
        final_ticker_df = pd.concat([processed_df, context_cols], axis=1)
        
        all_data.append(final_ticker_df)

    if not all_data:
        print("CRITICAL: No data collected.")
        return

    print("Combining datasets...")
    master_df = pd.concat(all_data, axis=0)
    
    if 'Date' not in master_df.columns and isinstance(master_df.index, pd.DatetimeIndex):
        master_df.index.name = 'Date'
        master_df.reset_index(inplace=True)
    
    
    master_df.set_index(['Date', 'ticker'], inplace=True)
    master_df.sort_index(inplace=True)

    print("-" * 30)
    print(f"Success! Dataset Shape: {master_df.shape}")
    print(f"Saved to {OUTPUT_FILE}")
    master_df.to_parquet(OUTPUT_FILE)

if __name__ == "__main__":
    main()