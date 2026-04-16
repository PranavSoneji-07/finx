import pandas as pd
import numpy as np

print("🔍 Loading The Source of Truth...")
try:
    df = pd.read_csv("dashboard_master_data.csv")
except FileNotFoundError:
    print("❌ Error: dashboard_master_data.csv not found.")
    exit()

print("\n=== 📊 MASTER DATA VITALS ===")
print(f"Total Rows: {len(df):,}")
print(f"Total Columns: {len(df.columns)}")
print(f"Tickers Found ({len(df['Ticker'].unique())}/8): {df['Ticker'].unique()}")
print(f"Timeline: {df['Date'].min()} to {df['Date'].max()}")

print("\n=== 🛑 THE REACT KILLER CHECK (Null Values) ===")
# In Next.js, passing a NaN to Lightweight Charts or Recharts causes a blank screen of death.
nulls = df.isnull().sum()
if nulls.sum() == 0:
    print("✅ FLAWLESS. Zero missing values across the entire dataset.")
else:
    print("⚠️ WARNING! Null values detected:")
    print(nulls[nulls > 0])
    print("-> You must fix these before moving to the frontend.")

print("\n=== 🧠 ML BRAIN CHECK (Agent Outputs) ===")
# Verify the weights and portfolio values are actually populated and varying
ml_cols = [c for c in df.columns if 'weight_' in c or 'port_val_' in c]
for col in ml_cols:
    min_val = df[col].min()
    max_val = df[col].max()
    mean_val = df[col].mean()
    print(f" - {col:<25}: Min={min_val:10.4f} | Max={max_val:10.4f} | Mean={mean_val:10.4f}")

print("\n=== 🔬 SNEAK PEEK: A SINGLE FRONTEND 'TICK' ===")
# Let's look at exactly what the React frontend will see on the very last day for AAPL
latest_aapl = df[df['Ticker'] == 'AAPL'].iloc[-1]
print(f"Date:           {latest_aapl['Date']}")
print(f"Close Price:    ${latest_aapl['Close']:.2f}")
print(f"Terminal News:  {latest_aapl['shortened_news']}")
print(f"Gauss_RAG Wgt:  {latest_aapl['weight_gauss_rag']:.4f}")
print(f"Gauss_RAG Val:  ${latest_aapl['port_val_gauss_rag']:,.2f}")

print("\n🚀 If there are zero nulls and the sneak peek looks good, close Python. It's Next.js time.")
