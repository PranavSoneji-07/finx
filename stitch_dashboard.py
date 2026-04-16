import pandas as pd

print("🧵 Initiating the Final Stitch...")

try:
    # 1. Load the two files
    print(" -> Loading frontend_master_data.csv and agent_weights_history.csv...")
    ui_data = pd.read_csv("frontend_master_data.csv")
    model_data = pd.read_csv("agent_weights_history.csv")
except FileNotFoundError as e:
    print(f"❌ Error loading files: {e}")
    print("Make sure both CSVs are in the same folder as this script.")
    exit()

# 2. Standardize dates for a flawless merge
print(" -> Aligning timelines...")
ui_data['Date'] = pd.to_datetime(ui_data['Date'])
model_data['Date'] = pd.to_datetime(model_data['Date'])

# 3. Merge! 
# A 'left' merge ensures the UI timeline (market days) dictates the rows.
print(" -> Fusing Market Data, News, and Agent States...")
dashboard_master = pd.merge(ui_data, model_data, on=['Date', 'Ticker'], how='left')

# 4. Handle Missing Data (Bulletproofing for Next.js)
# If there's a slight mismatch between raw market days and the days the RL env stepped through,
# we forward-fill the weights and portfolio values so the charts don't crash on NaNs.
print(" -> Bulletproofing data for the React frontend...")
ml_columns = [
    'weight_gauss_rag', 'port_val_gauss_rag', 
    'weight_fattail_rag', 'port_val_fattail_rag', 
    'weight_gauss_tech', 'port_val_gauss_tech', 
    'weight_fattail_tech', 'port_val_fattail_tech'
]

# Forward fill grouped by Ticker
dashboard_master[ml_columns] = dashboard_master.groupby('Ticker')[ml_columns].ffill()

# For the very beginning of the dataset (before the agents made their first move),
# we fill NaNs with equal starting weights (1/8) and your starting capital ($1,000,000).
# Adjust the 1000000.0 below if your simulation started with a different amount!
for col in ml_columns:
    if 'weight_' in col:
        dashboard_master[col] = dashboard_master[col].fillna(0.125)
    elif 'port_val_' in col:
        dashboard_master[col] = dashboard_master[col].fillna(1000000.0)

# 5. Save the Final Artifact
print("💾 Saving dashboard_master_data.csv...")
dashboard_master.to_csv("dashboard_master_data.csv", index=False)

print("\n🏆 DONE! The Source of Truth is fully assembled.")
print(f"Total Rows: {len(dashboard_master):,}")
print("You are officially ready to build the Next.js frontend.")