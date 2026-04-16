import pandas as pd
import numpy as np

FILE = "agent_weights_history.parquet"  # or .csv

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

AGENTS = [
    "gauss_rag",
    "fattail_rag",
    "gauss_tech",
    "fattail_tech"
]


def load_data():
    if FILE.endswith(".csv"):
        df = pd.read_csv(FILE)
    else:
        df = pd.read_parquet(FILE)

    df["Date"] = pd.to_datetime(df["Date"])
    return df


def check_structure(df):
    print("\n📦 STRUCTURE CHECK")

    dup = df.duplicated(subset=["Date", "Ticker"]).sum()
    print("Duplicates:", dup)
    if dup > 0:
        print("❌ DUPLICATES FOUND")

    counts = df.groupby("Date")["Ticker"].nunique()

    bad_days = counts[counts != len(TICKERS)]

    if len(bad_days) > 0:
        print(f"❌ Missing tickers on {len(bad_days)} days")
        print(bad_days.head())
    else:
        print("✅ All tickers present per day")

    print("Date range:", df["Date"].min(), "→", df["Date"].max())


def check_weights(df):
    print("\n⚖️ WEIGHT CHECK")

    for agent in AGENTS:
        col = f"weight_{agent}"

        sums = df.groupby("Date")[col].sum()

        bad = sums[(sums < 0.99) | (sums > 1.01)]

        print(f"\nAgent: {agent}")

        if len(bad) > 0:
            print(f"❌ Weight sum issue on {len(bad)} days")
            print(bad.head())
        else:
            print("✅ Weights sum to ~1")


def check_nan(df):
    print("\n🧪 NAN CHECK")

    nans = df.isna().sum().sum()
    print("Total NaNs:", nans)

    if nans > 0:
        print("❌ NaNs found")
    else:
        print("✅ No NaNs")


def check_flatlines(df):
    print("\n📉 FLATLINE CHECK")

    for agent in AGENTS:
        col = f"port_val_{agent}"

        unique_vals = df[col].nunique()

        print(f"{agent}: unique portfolio values = {unique_vals}")

        if unique_vals <= 5:
            print("❌ POSSIBLE FLATLINE")
        else:
            print("✅ Portfolio evolving")


def check_weight_variation(df):
    print("\n📊 WEIGHT VARIATION")

    for agent in AGENTS:
        col = f"weight_{agent}"

        std = df.groupby("Date")[col].std().mean()

        print(f"{agent}: avg std = {std:.6f}")

        if std < 1e-4:
            print("❌ Weights not changing")
        else:
            print("✅ Weights dynamic")


def sample_output(df):
    print("\n📊 SAMPLE OUTPUT")
    print(df.head(5))


def main():
    print("\n🚀 RUNNING INFERENCE SANITY CHECK\n")

    df = load_data()

    check_structure(df)
    check_nan(df)
    check_weights(df)
    check_flatlines(df)
    check_weight_variation(df)
    sample_output(df)

    print("\n✅ SANITY CHECK COMPLETE\n")


if __name__ == "__main__":
    main()