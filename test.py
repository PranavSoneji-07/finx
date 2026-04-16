import pandas as pd

# =========================
# LOAD FILES
# =========================
price_data = pd.read_csv("price_data.csv")
portfolio_data = pd.read_csv("portfolio_data.csv")

# Clean dates (important)
price_data["Date"] = pd.to_datetime(price_data["Date"]).dt.strftime("%Y-%m-%d")
portfolio_data["Date"] = pd.to_datetime(portfolio_data["Date"]).dt.strftime("%Y-%m-%d")

# =========================
# UNIQUE DATE SETS
# =========================
price_dates = set(price_data["Date"])
portfolio_dates = set(portfolio_data["Date"])

# =========================
# CHECK 1: Missing portfolio dates
# =========================
missing_portfolio = sorted(list(price_dates - portfolio_dates))

print("\n=========================")
print("📉 MISSING PORTFOLIO DATES")
print("=========================")
print(f"Total missing: {len(missing_portfolio)}")

if len(missing_portfolio) > 0:
    print("Sample missing dates:")
    print(missing_portfolio[:10])
else:
    print("✅ No missing portfolio dates")

# =========================
# CHECK 2: Extra portfolio dates (should not happen ideally)
# =========================
extra_portfolio = sorted(list(portfolio_dates - price_dates))

print("\n=========================")
print("📈 EXTRA PORTFOLIO DATES")
print("=========================")
print(f"Total extra: {len(extra_portfolio)}")

if len(extra_portfolio) > 0:
    print("Sample extra dates:")
    print(extra_portfolio[:10])
else:
    print("✅ No extra portfolio dates")

# =========================
# CHECK 3: DUPLICATES IN PORTFOLIO
# =========================
duplicates = portfolio_data["Date"].duplicated().sum()

print("\n=========================")
print("🔁 DUPLICATE PORTFOLIO DATES")
print("=========================")
print(f"Duplicate count: {duplicates}")

# =========================
# CHECK 4: SORTING
# =========================
is_sorted = portfolio_data["Date"].is_monotonic_increasing

print("\n=========================")
print("📊 SORTING CHECK")
print("=========================")
print(f"Portfolio sorted: {is_sorted}")

# =========================
# FINAL VERDICT
# =========================
print("\n=========================")
print("🧠 FINAL VERDICT")
print("=========================")

if len(missing_portfolio) == 0 and duplicates == 0:
    print("✅ DATA IS ALIGNED — problem is in frontend logic")
else:
    print("❌ DATA MISALIGNED — THIS IS YOUR BUG")
    print("👉 You MUST forward-fill portfolio data")

print("\nDone.\n")