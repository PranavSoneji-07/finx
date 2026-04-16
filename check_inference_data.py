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


# =========================
# STRUCTURE CHECK
# =========================
def check_structure(df):
    print("\n📦 STRUCTURE CHECK")

    dup = df.duplicated(subset=["Date", "Ticker"]).sum()
    print("Duplicates:", dup)

    if dup > 0:
        print("❌ DUPLICATES FOUND (this is BAD)")
    else:
        print("✅ No duplicates")

    counts = df.groupby("Date")["Ticker"].nunique()

    bad_days = counts[counts != len(TICKERS)]

    if len(bad_days) > 0:
        print(f"❌ Missing tickers on {len(bad_days)} days")
        print(bad_days.head())
    else:
        print("✅ All tickers present per day")

    print("Date range:", df["Date"].min(), "→", df["Date"].max())


# =========================
# NAN CHECK
# =========================
def check_nan(df):
    print("\n🧪 NAN CHECK")

    nans = df.isna().sum().sum()

    if nans > 0:
        print(f"❌ Found {nans} NaNs")
    else:
        print("✅ No NaNs")


# =========================
# WEIGHT SUM CHECK
# =========================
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


# =========================
# PORTFOLIO EVOLUTION
# =========================
def check_portfolio(df):
    print("\n📈 PORTFOLIO CHECK")

    for agent in AGENTS:
        col = f"port_val_{agent}"

        unique_vals = df[col].nunique()

        print(f"{agent}: unique values = {unique_vals}")

        if unique_vals < 50:
            print("❌ POSSIBLE FLATLINE")
        else:
            print("✅ Portfolio evolving")


# =========================
# WEIGHT VARIATION
# =========================
def check_variation(df):
    print("\n📊 WEIGHT VARIATION")

    for agent in AGENTS:
        col = f"weight_{agent}"

        std = df.groupby("Date")[col].std().mean()

        print(f"{agent}: avg std = {std:.6f}")

        if std < 1e-4:
            print("❌ Weights not changing")
        else:
            print("✅ Weights dynamic")


# =========================
# FINAL SUMMARY
# =========================
def summary(df):
    print("\n📊 SAMPLE DATA")
    print(df.head(5))


def main():
    print("\n🚀 RUNNING FINAL INFERENCE SANITY CHECK\n")

    df = load_data()

    check_structure(df)
    check_nan(df)
    check_weights(df)
    check_portfolio(df)
    check_variation(df)
    summary(df)

    print("\n✅ SANITY CHECK COMPLETE\n")


if __name__ == "__main__":
    main()