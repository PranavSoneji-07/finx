import os
import ast
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_ta_classic as ta
from sklearn.decomposition import PCA

# =========================
# CONFIG
# =========================
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

START_DATE = "2022-01-01"
END_DATE   = "2026-04-10"

N_RAG_DIM = 128

TECHNICAL_COLS = [
    "log_return", "rsi_scaled", "macd_norm", "bb_pct_b",
    "sma30_ratio", "sma60_ratio", "rel_volume", "atr_norm",
    "obv_norm", "cci_norm", "adx_scaled", "stoch_k_scaled", "williams_r_scaled"
]

# =========================
# TECHNICAL FEATURES
# =========================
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
    print(f"📥 Downloading data {START_DATE} → {END_DATE}")

    all_data = []

    for ticker in TICKERS:
        print(f"   → {ticker}")

        raw_df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            progress=False,
            auto_adjust=True
        )

        if isinstance(raw_df.columns, pd.MultiIndex):
            raw_df.columns = raw_df.columns.get_level_values(0)

        processed_df = calculate_technical_features(raw_df)

        if not processed_df.empty:
            processed_df['Ticker'] = ticker
            all_data.append(processed_df)

    master_df = pd.concat(all_data, axis=0)

    if isinstance(master_df.index, pd.DatetimeIndex):
        master_df.index.name = 'Date'
        master_df.reset_index(inplace=True)

    master_df['Date'] = pd.to_datetime(master_df['Date'])

    master_df.set_index(['Date', 'Ticker'], inplace=True)
    master_df.sort_index(inplace=True)

    return master_df


# =========================
# RAG INJECTION
# =========================
def inject_rag_data(base_df, macro_csv, ticker_csv):
    print(f"🔗 Injecting RAG → {macro_csv}, {ticker_csv}")

    macro = pd.read_csv(macro_csv)
    ticker = pd.read_csv(ticker_csv)

    macro.rename(columns={'date': 'Date'}, inplace=True)
    ticker.rename(columns={'date': 'Date', 'ticker': 'Ticker'}, inplace=True)

    macro['Date'] = pd.to_datetime(macro['Date'])
    ticker['Date'] = pd.to_datetime(ticker['Date'])

    # 🔥 FILTER TO SAME DATE RANGE
    start = pd.to_datetime(START_DATE)
    end = pd.to_datetime(END_DATE)

    macro = macro[(macro['Date'] >= start) & (macro['Date'] <= end)]
    ticker = ticker[(ticker['Date'] >= start) & (ticker['Date'] <= end)]

    print("   → Parsing vectors")
    macro['vec'] = macro['sentiment_vector_768d'].apply(lambda x: np.array(ast.literal_eval(x)))
    ticker['vec'] = ticker['sentiment_vector_768d'].apply(lambda x: np.array(ast.literal_eval(x)))

    print("   → PCA compression")
    pca_macro = PCA(n_components=64, random_state=42)
    pca_ticker = PCA(n_components=64, random_state=42)

    macro_comp = pca_macro.fit_transform(np.vstack(macro['vec']))
    ticker_comp = pca_ticker.fit_transform(np.vstack(ticker['vec']))

    print("   → Delta encoding")

    macro = macro.sort_values('Date')
    macro_diff = np.vstack([np.zeros(64), np.diff(macro_comp, axis=0)])

    ticker = ticker.sort_values(['Ticker', 'Date'])
    ticker_diff = np.zeros_like(ticker_comp)

    for tk in ticker['Ticker'].unique():
        mask = ticker['Ticker'] == tk
        ticker_diff[mask] = np.vstack([np.zeros(64), np.diff(ticker_comp[mask], axis=0)])

    macro_cols = [f"rag_emb_{i:03d}" for i in range(64)]
    ticker_cols = [f"rag_emb_{i+64:03d}" for i in range(64)]

    macro[macro_cols] = macro_diff
    ticker[ticker_cols] = ticker_diff

    df_reset = base_df.reset_index()

    merged = pd.merge(df_reset, macro[['Date'] + macro_cols], on='Date', how='left')
    merged = pd.merge(merged, ticker[['Date', 'Ticker'] + ticker_cols], on=['Date', 'Ticker'], how='left')

    merged[macro_cols + ticker_cols] = merged[macro_cols + ticker_cols].fillna(0.0)

    merged.set_index(['Date', 'Ticker'], inplace=True)
    merged.sort_index(inplace=True)

    return merged


# =========================
# MAIN PIPELINE
# =========================
def main():
    print("\n🚀 BUILDING DATASETS (2022–2026)\n")

    tech_base = build_technical_base()

    rag_cols = [f"rag_emb_{i:03d}" for i in range(N_RAG_DIM)]

    # TECH ONLY
    tech_only = tech_base.copy()
    tech_only[rag_cols] = 0.0

    print("💾 Saving full_tech_only.parquet")
    tech_only.to_parquet("full_tech_only.parquet")

    # GAUSSIAN
    gaussian = inject_rag_data(tech_base, "macro_gaussian.csv", "ticker_gaussian.csv")
    print("💾 Saving full_multimodal_gaussian.parquet")
    gaussian.to_parquet("full_multimodal_gaussian.parquet")

    # POWER LAW
    power = inject_rag_data(tech_base, "macro_power.csv", "ticker_power.csv")
    print("💾 Saving full_multimodal_power.parquet")
    power.to_parquet("full_multimodal_power.parquet")

    print("\n✅ DONE — CLEAN DATA READY\n")


if __name__ == "__main__":
    main()