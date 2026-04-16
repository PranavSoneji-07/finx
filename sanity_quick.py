import pandas as pd
import numpy as np

FILE = "quick_weights.parquet"

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]
AGENTS = ["gauss_rag", "fattail_rag", "gauss_tech", "fattail_tech"]


def load():
    df = pd.read_parquet(FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# =========================
# STRUCTURE
# =========================
def check_structure(df):
    print("\n📦 STRUCTURE")

    dup = df.duplicated(subset=["Date", "Ticker", "Agent"]).sum()
    print("Duplicates:", dup)

    if dup > 0:
        print("❌ DUPLICATES FOUND")
    else:
        print("✅ No duplicates")

    # check tickers per agent per day
    counts = df.groupby(["Date", "Agent"])["Ticker"].nunique()

    bad = counts[counts != len(TICKERS)]

    if len(bad) > 0:
        print("❌ Missing tickers:")
        print(bad.head())
    else:
        print("✅ All tickers present per agent per day")

    # check agents per day
    agent_counts = df.groupby("Date")["Agent"].nunique()

    bad_agents = agent_counts[agent_counts != len(AGENTS)]

    if len(bad_agents) > 0:
        print("❌ Missing agents:")
        print(bad_agents.head())
    else:
        print("✅ All agents present per day")

    print("Date range:", df["Date"].min(), "→", df["Date"].max())


# =========================
# NAN CHECK
# =========================
def check_nan(df):
    print("\n🧪 NAN CHECK")

    nans = df.isna().sum().sum()

    if nans > 0:
        print("❌ NaNs found:", nans)
    else:
        print("✅ No NaNs")


# =========================
# WEIGHT SUM
# =========================
def check_weights(df):
    print("\n⚖️ WEIGHTS")

    sums = df.groupby(["Date", "Agent"])["Weight"].sum()

    bad = sums[(sums < 0.99) | (sums > 1.01)]

    if len(bad) > 0:
        print("❌ Weight sum issues:")
        print(bad.head())
    else:
        print("✅ All weights sum to ~1")


# =========================
# PORTFOLIO CHECK
# =========================
def check_portfolio(df):
    print("\n📈 PORTFOLIO")

    for agent in AGENTS:
        vals = df[df["Agent"] == agent]["PortfolioValue"].nunique()

        print(f"{agent}: unique values = {vals}")

        if vals < 50:
            print("❌ Flatline suspected")
        else:
            print("✅ OK")


# =========================
# WEIGHT VARIATION
# =========================
def check_variation(df):
    print("\n📊 WEIGHT VARIATION")

    for agent in AGENTS:
        sub = df[df["Agent"] == agent]

        std = sub.groupby("Date")["Weight"].std().mean()

        print(f"{agent}: avg std = {std:.6f}")

        if std < 1e-4:
            print("❌ Not dynamic")
        else:
            print("✅ Dynamic")


# =========================
# SAMPLE
# =========================
def sample(df):
    print("\n📊 SAMPLE")
    print(df.head(10))


def main():
    print("\n🚀 QUICK DATA SANITY CHECK\n")

    df = load()

    check_structure(df)
    check_nan(df)
    check_weights(df)
    check_portfolio(df)
    check_variation(df)
    sample(df)

    print("\n✅ DONE\n")


if __name__ == "__main__":
    main()