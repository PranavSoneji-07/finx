import pandas as pd
import numpy as np
from stable_baselines3 import PPO

from trading_env4 import (
    GaussianTradeEnv,
    FatTailTradeEnv,
    GaussianNoRAGTradeEnv,
    FatTailNoRAGTradeEnv
)

# =========================
# CONFIG
# =========================
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

AGENTS = [
    {
        "name": "gauss_rag",
        "env_class": GaussianTradeEnv,
        "model_path": "./models/V4/gaussian_rag/best_model.zip",
        "data_path": "full_multimodal_gaussian.parquet"
    },
    {
        "name": "fattail_rag",
        "env_class": FatTailTradeEnv,
        "model_path": "./models/V4/fattail_rag/best_model.zip",
        "data_path": "full_multimodal_power.parquet"
    },
    {
        "name": "gauss_tech",
        "env_class": GaussianNoRAGTradeEnv,
        "model_path": "./models/V4/gaussian_no_rag/best_model.zip",
        "data_path": "full_tech_only.parquet"
    },
    {
        "name": "fattail_tech",
        "env_class": FatTailNoRAGTradeEnv,
        "model_path": "./models/V4/fattail_no_rag/best_model.zip",
        "data_path": "full_tech_only.parquet"
    }
]


# =========================
# CORE INFERENCE
# =========================
def run_agent_inference(config):
    name = config["name"]
    EnvClass = config["env_class"]

    print(f"\n🤖 Running {name}")

    df = pd.read_parquet(config["data_path"])
    dates = sorted(df.index.get_level_values(0).unique())

    print(f"   → Range: {dates[0]} → {dates[-1]}")
    print(f"   → Steps: {len(dates)}")

    model = PPO.load(config["model_path"])
    env = EnvClass(df, verbose=False)

    obs, info = env.reset()

    history = []
    last_date = None

    while True:
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        current_date = info.get('date') or env.unwrapped.current_date
        portfolio_value = info.get('portfolio_value') or env.unwrapped.portfolio_value
        weights = info.get('weights') or env.unwrapped.current_weights

        if weights is None:
            raise ValueError(f"❌ Missing weights at {current_date}")

        weights = np.array(weights)

        # normalize for safety
        if weights.sum() != 0:
            weights = weights / weights.sum()

        # 🔥 DUPLICATE GUARD (critical)
        if last_date is not None and current_date == last_date:
            print(f"⚠️ Duplicate date detected: {current_date} → stopping")
            break

        for i, ticker in enumerate(TICKERS):
            history.append({
                "Date": current_date,
                "Ticker": ticker,
                f"weight_{name}": float(weights[i]),
                f"port_val_{name}": float(portfolio_value)
            })

        last_date = current_date

        if len(history) % 200 == 0:
            print(f"   Progress: {current_date}")

        # 🔥 HARD STOP (no resets)
        if terminated or truncated:
            print(f"🛑 Terminated at {current_date}")
            break

    env.close()

    out = pd.DataFrame(history)

    # 🔥 FINAL SAFETY CLEAN
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.drop_duplicates(subset=["Date", "Ticker"])

    return out


# =========================
# MERGE RESULTS
# =========================
def merge_results(agent_dfs):
    print("\n🔗 Merging results...")

    df = agent_dfs[0]

    for next_df in agent_dfs[1:]:
        df = df.merge(next_df, on=["Date", "Ticker"], how="inner")

    df.sort_values(["Date", "Ticker"], inplace=True)

    return df


# =========================
# MAIN
# =========================
def main():
    print("\n🚀 RUNNING INFERENCE PIPELINE\n")

    results = []

    for config in AGENTS:
        agent_df = run_agent_inference(config)
        results.append(agent_df)

    final_df = merge_results(results)

    print("\n💾 Saving outputs...")

    final_df.to_csv("agent_weights_history.csv", index=False)
    final_df.to_parquet("agent_weights_history.parquet")

    print("\n✅ DONE — CLEAN INFERENCE DATA READY\n")


if __name__ == "__main__":
    main()