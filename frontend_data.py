import pandas as pd
import yfinance as yf
import pandas_ta_classic as ta

# =========================
# CONFIG
# =========================
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

START_DATE = "2022-01-01"
END_DATE   = "2026-04-10"

print("🚀 BUILDING FRONTEND MASTER DATASET\n")


# =========================
# 1. LOAD NEWS
# =========================
print("📰 Loading news...")

ticker_news = pd.read_csv("ticker_gaussian.csv")
macro_news = pd.read_csv("macro_gaussian.csv")

ticker_news.rename(columns={
    'date': 'Date',
    'ticker': 'Ticker',
    'news_retrieved': 'full_headline'
}, inplace=True)

macro_news.rename(columns={
    'date': 'Date',
    'news_retrieved': 'macro_headline'
}, inplace=True)

ticker_news["Date"] = pd.to_datetime(ticker_news["Date"])
macro_news["Date"] = pd.to_datetime(macro_news["Date"])


# 🔥 FILTER TO MATCH YOUR PIPELINE
start = pd.to_datetime(START_DATE)
end = pd.to_datetime(END_DATE)

ticker_news = ticker_news[(ticker_news["Date"] >= start) & (ticker_news["Date"] <= end)]
macro_news = macro_news[(macro_news["Date"] >= start) & (macro_news["Date"] <= end)]


# =========================
# SHORT TEXT FOR UI
# =========================
def shorten(text):
    if pd.isna(text):
        return ""
    text = str(text).split("\n")[0].strip()
    return text[:90] + "..." if len(text) > 90 else text


ticker_news["shortened_news"] = ticker_news["full_headline"].apply(shorten)
macro_news["macro_short"] = macro_news["macro_headline"].apply(shorten)

ticker_news = ticker_news[["Date", "Ticker", "full_headline", "shortened_news"]]
macro_news = macro_news[["Date", "macro_headline", "macro_short"]]


# =========================
# 2. MARKET DATA
# =========================
print("📈 Fetching market data...")

all_data = []

for ticker in TICKERS:
    print(f" → {ticker}")

    df = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=True
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:
        continue

    # Indicators
    df["SMA_60"] = df.ta.sma(length=60)

    bb = df.ta.bbands(length=20, std=2.0)
    df["BB_Lower"] = bb.iloc[:, 0]
    df["BB_Mid"] = bb.iloc[:, 1]
    df["BB_Upper"] = bb.iloc[:, 2]

    df["Ticker"] = ticker
    df.reset_index(inplace=True)

    df["Date"] = pd.to_datetime(df["Date"])

    cols = [
        "Date", "Ticker",
        "Open", "High", "Low", "Close", "Volume",
        "SMA_60", "BB_Lower", "BB_Mid", "BB_Upper"
    ]

    all_data.append(df[cols])

market_df = pd.concat(all_data, ignore_index=True)


# =========================
# 3. MERGE NEWS
# =========================
print("🔗 Merging datasets...")

master = pd.merge(market_df, ticker_news, on=["Date", "Ticker"], how="left")
master = pd.merge(master, macro_news, on=["Date"], how="left")

# fallback logic
master["full_headline"] = master["full_headline"].fillna(master["macro_headline"])
master["shortened_news"] = master["shortened_news"].fillna(master["macro_short"])

master["shortened_news"] = master["shortened_news"].fillna("No major market catalysts.")
master["full_headline"] = master["full_headline"].fillna("No major market catalysts.")

master.drop(columns=["macro_headline", "macro_short"], inplace=True)


# =========================
# CLEAN
# =========================
master.dropna(subset=["SMA_60"], inplace=True)
master.sort_values(["Date", "Ticker"], inplace=True)


# =========================
# SAVE
# =========================
print("💾 Saving frontend_master_data.csv")

master.to_csv("frontend_master_data.csv", index=False)
master.to_parquet("frontend_master_data.parquet")

print("\n✅ DONE — FRONTEND DATA READY\n")