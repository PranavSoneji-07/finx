import os
import ast
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_ta_classic as ta
from sklearn.decomposition import PCA

# --- CONFIGURATION ---
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]
START_DATE = "2000-01-01"
END_DATE = "2026-04-10"
N_RAG_DIM = 128 # 64 Macro + 64 Ticker

TECHNICAL_COLS = [
    "log_return", "rsi_scaled", "macd_norm", "bb_pct_b", 
    "sma30_ratio", "sma60_ratio", "rel_volume", "atr_norm", 
    "obv_norm", "cci_norm", "adx_scaled", "stoch_k_scaled", "williams_r_scaled"
]

# --- 1. TECHNICAL FEATURE ENGINEERING ---
def calculate_technical_features(df):
    df = df.copy()
    if len(df) < 65: 
        return pd.DataFrame() 

    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['rsi_scaled'] = df.ta.rsi(length=14) / 100.0
    
    atr = df.ta.atr(length=14)
    df['atr_norm'] = atr / df['Close']
    
    macd = df.ta.macd(fast=12, slow=26, signal=9)
    df['macd_norm'] = macd['MACD_12_26_9'] / atr
    
    bbands = df.ta.bbands(length=20, std=2.0)
    df['bb_pct_b'] = bbands['BBP_20_2.0']
    
    df['sma30_ratio'] = df['Close'] / df.ta.sma(length=30)
    df['sma60_ratio'] = df['Close'] / df.ta.sma(length=60)
    
    df['rel_volume'] = df['Volume'] / df.ta.sma(close=df['Volume'], length=20)
    
    obv = df.ta.obv()
    df['obv_norm'] = (obv - obv.rolling(20).mean()) / (obv.rolling(20).std() + 1e-9)
    df['cci_norm'] = df.ta.cci(length=14) / 200.0
    
    adx = df.ta.adx(length=14)
    df['adx_scaled'] = adx['ADX_14'] / 100.0
    
    stoch = df.ta.stoch(k=14, d=3, smooth_k=3)
    df['stoch_k_scaled'] = stoch['STOCHk_14_3_3'] / 100.0
    
    willr = df.ta.willr(length=14)
    df['williams_r_scaled'] = willr / -100.0

    df.dropna(inplace=True)
    
    keep_cols = ['Open', 'High', 'Low', 'Close', 'Volume'] + TECHNICAL_COLS
    df_clean = df[keep_cols].copy()
    df_clean = df_clean.rename(columns={"Close": "close"})
    
    return df_clean

def build_technical_base():
    print(f"Downloading market data from {START_DATE} to {END_DATE}...")
    all_data = []

    for ticker in TICKERS:
        try:
            raw_df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)
            if isinstance(raw_df.columns, pd.MultiIndex):
                raw_df.columns = raw_df.columns.get_level_values(0)
        except Exception as e:
            print(f"Failed to download {ticker}: {e}")
            continue

        processed_df = calculate_technical_features(raw_df)
        if not processed_df.empty:
            processed_df['Ticker'] = ticker
            all_data.append(processed_df)

    master_df = pd.concat(all_data, axis=0)
    if 'Date' not in master_df.columns and isinstance(master_df.index, pd.DatetimeIndex):
        master_df.index.name = 'Date'
        master_df.reset_index(inplace=True)
    
    master_df.set_index(['Date', 'Ticker'], inplace=True)
    master_df.sort_index(inplace=True)
    return master_df

# --- 2. MULTIMODAL INJECTION (PCA + DELTA) ---
def inject_rag_data(base_df, macro_csv, ticker_csv):
    print(f"  -> Loading RAG files: {macro_csv} & {ticker_csv}")
    
    try:
        macro = pd.read_csv(macro_csv)
        ticker = pd.read_csv(ticker_csv)

        macro.rename(columns={'date': 'Date', 'ticker': 'Ticker'}, inplace=True)
        ticker.rename(columns={'date': 'Date', 'ticker': 'Ticker'}, inplace=True)
    except FileNotFoundError:
        print(f"  [ERROR] Missing {macro_csv} or {ticker_csv}. Skipping multimodal injection.")
        return None

    # Parse 768d strings to numpy arrays
    print("  -> Parsing 768d vectors...")
    macro['sentiment_vector'] = macro['sentiment_vector_768d'].apply(lambda x: np.array(ast.literal_eval(x)))
    ticker['sentiment_vector'] = ticker['sentiment_vector_768d'].apply(lambda x: np.array(ast.literal_eval(x)))

    # PCA Compression to 64d
    print("  -> Compressing via PCA (768d -> 64d)...")
    pca_macro = PCA(n_components=64, random_state=42)
    pca_ticker = PCA(n_components=64, random_state=42)
    
    macro_comp = pca_macro.fit_transform(np.vstack(macro['sentiment_vector'].values))
    ticker_comp = pca_ticker.fit_transform(np.vstack(ticker['sentiment_vector'].values))
    
    # Delta Encoding (The "Surprise" Factor)
    print("  -> Calculating Day-over-Day Deltas...")
    macro['Date'] = pd.to_datetime(macro['Date'])
    macro = macro.sort_values('Date')
    macro_diff = np.vstack([np.zeros(64), np.diff(macro_comp, axis=0)])
    
    ticker['Date'] = pd.to_datetime(ticker['Date'])
    ticker = ticker.sort_values(['Ticker', 'Date'])
    ticker_diff = np.zeros_like(ticker_comp)
    for tk in ticker['Ticker'].unique():
        mask = ticker['Ticker'] == tk
        ticker_diff[mask] = np.vstack([np.zeros(64), np.diff(ticker_comp[mask], axis=0)])
    
    # Format for merging
    macro_cols = [f"rag_emb_{i:03d}" for i in range(64)]
    ticker_cols = [f"rag_emb_{i+64:03d}" for i in range(64)]
    
    macro[macro_cols] = macro_diff
    ticker[ticker_cols] = ticker_diff
    
    # Merge with base Technical data
    df_reset = base_df.copy().reset_index()
    df_reset['Date'] = pd.to_datetime(df_reset['Date'])
    
    merged = pd.merge(df_reset, macro[['Date'] + macro_cols], on=['Date'], how='left')
    merged = pd.merge(merged, ticker[['Date', 'Ticker'] + ticker_cols], on=['Date', 'Ticker'], how='left')
    
    # Fill days without news with 0.0
    merged[macro_cols + ticker_cols] = merged[macro_cols + ticker_cols].fillna(0.0)
    
    merged.set_index(['Date', 'Ticker'], inplace=True)
    merged.sort_index(inplace=True)
    
    return merged

# --- 3. SLICING & SAVING ---
def split_and_save(df, prefix):
    print(f"\nSlicing {prefix} dataset into Regimes...")
    train_df = df.loc[:"2017-12-31"]
    val_df   = df.loc["2018-01-01":"2021-12-31"]
    test_df  = df.loc["2022-01-01":]

    print(f"  Saving {prefix}_train.parquet...")
    train_df.to_parquet(f"{prefix}_train.parquet")
    print(f"  Saving {prefix}_val.parquet...")
    val_df.to_parquet(f"{prefix}_val.parquet")
    print(f"  Saving {prefix}_test.parquet...")
    test_df.to_parquet(f"{prefix}_test.parquet")

def main():
    print("==================================================")
    print("1. BUILDING BASE TECHNICAL DATASET")
    print("==================================================")
    tech_base_df = build_technical_base()
    
    # Create the RAG placeholders (zeros) for the Tech-Only environment
    rag_cols = [f"rag_emb_{i:03d}" for i in range(N_RAG_DIM)]
    tech_only_df = tech_base_df.copy()
    tech_only_df[rag_cols] = 0.0
    
    split_and_save(tech_only_df, "tech_only")

    print("\n==================================================")
    print("2. BUILDING MULTIMODAL GAUSSIAN DATASET")
    print("==================================================")
    mm_gaussian_df = inject_rag_data(tech_base_df, "macro_gaussian.csv", "ticker_gaussian.csv")
    if mm_gaussian_df is not None:
        split_and_save(mm_gaussian_df, "multimodal_gaussian")

    print("\n==================================================")
    print("3. BUILDING MULTIMODAL POWER LAW DATASET")
    print("==================================================")
    mm_power_df = inject_rag_data(tech_base_df, "macro_power.csv", "ticker_power.csv")
    if mm_power_df is not None:
        split_and_save(mm_power_df, "multimodal_power")

    print("\n[SUCCESS] Pipeline complete. 9 Parquet files generated.")

if __name__ == "__main__":
    main()

