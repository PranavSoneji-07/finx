import pandas as pd

# Load your dataset
df = pd.read_csv("dashboard_master_data.csv")

# --- CLEAN BASIC GARBAGE ---
df = df.dropna(subset=["Date", "Ticker"])

# Ensure Date is clean (important for consistency)
df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

# =========================
# 1. PRICE DATA (ticker-level)
# =========================
price_cols = [
    "Date", "Ticker", "Open", "High", "Low", "Close", "Volume",
    "SMA_60", "BB_Lower", "BB_Mid", "BB_Upper", "shortened_news"
]

price_data = df[price_cols].copy()

# =========================
# 2. PORTFOLIO DATA (date-level, deduplicated)
# =========================
portfolio_cols = [
    "Date",
    "port_val_gauss_rag",
    "port_val_fattail_rag",
    "port_val_gauss_tech",
    "port_val_fattail_tech"
]

portfolio_data = (
    df[portfolio_cols]
    .drop_duplicates(subset=["Date"])   # KEY FIX
    .sort_values("Date")
)

# =========================
# 3. WEIGHTS DATA (optional but clean)
# =========================
weights_cols = [
    "Date", "Ticker",
    "weight_gauss_rag",
    "weight_fattail_rag",
    "weight_gauss_tech",
    "weight_fattail_tech"
]

weights_data = df[weights_cols].copy()

# =========================
# SAVE FILES
# =========================
price_data.to_csv("price_data.csv", index=False)
portfolio_data.to_csv("portfolio_data.csv", index=False)
weights_data.to_csv("weights_data.csv", index=False)

print("✅ Split complete:")
print(f"Price rows: {len(price_data)}")
print(f"Portfolio rows: {len(portfolio_data)}")
print(f"Weights rows: {len(weights_data)}")