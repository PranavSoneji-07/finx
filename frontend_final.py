import pandas as pd

print("🚀 Building FINAL frontend dataset...\n")

# =========================
# LOAD
# =========================
master = pd.read_parquet("frontend_master_data.parquet")
weights = pd.read_parquet("quick_weights.parquet")

master["Date"] = pd.to_datetime(master["Date"])
weights["Date"] = pd.to_datetime(weights["Date"])


# =========================
# PIVOT WEIGHTS (CRITICAL)
# =========================
print("🔄 Reshaping weights...")

weights_pivot = weights.pivot_table(
    index=["Date", "Ticker"],
    columns="Agent",
    values=["Weight", "PortfolioValue"]
).reset_index()

# flatten column names
weights_pivot.columns = [
    f"{v}_{k}" if k else v
    for v, k in weights_pivot.columns
]

# clean names
weights_pivot.rename(columns={
    "Weight_gauss_rag": "weight_gauss_rag",
    "Weight_fattail_rag": "weight_fattail_rag",
    "Weight_gauss_tech": "weight_gauss_tech",
    "Weight_fattail_tech": "weight_fattail_tech",

    "PortfolioValue_gauss_rag": "port_val_gauss_rag",
    "PortfolioValue_fattail_rag": "port_val_fattail_rag",
    "PortfolioValue_gauss_tech": "port_val_gauss_tech",
    "PortfolioValue_fattail_tech": "port_val_fattail_tech"
}, inplace=True)


# =========================
# MERGE
# =========================
print("🔗 Merging everything...")

final = pd.merge(
    master,
    weights_pivot,
    on=["Date", "Ticker"],
    how="inner"   # 🔥 important → keep only aligned data
)


# =========================
# FINAL CLEAN
# =========================
final.sort_values(["Date", "Ticker"], inplace=True)

print("Rows:", len(final))


# =========================
# SAVE
# =========================
print("💾 Saving frontend_master_final...")

final.to_parquet("frontend_master_final.parquet")
final.to_csv("frontend_master_final.csv", index=False)

print("\n✅ DONE — FINAL DATASET READY\n")