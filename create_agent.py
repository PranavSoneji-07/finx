import pandas as pd
import numpy as np
from stable_baselines3 import PPO

from trading_env4 import (
    GaussianTradeEnv,
    FatTailTradeEnv,
    GaussianNoRAGTradeEnv,
    FatTailNoRAGTradeEnv
)

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

AGENTS = [
    {
        "name": "gauss_rag",
        "env": GaussianTradeEnv,
        "model": "./models/V4/gaussian_rag/best_model.zip",
        "data": "full_multimodal_gaussian.parquet"
    },
    {
        "name": "fattail_rag",
        "env": FatTailTradeEnv,
        "model": "./models/V4/fattail_rag/best_model.zip",
        "data": "full_multimodal_power.parquet"
    },
    {
        "name": "gauss_tech",
        "env": GaussianNoRAGTradeEnv,
        "model": "./models/V4/gaussian_no_rag/best_model.zip",
        "data": "full_tech_only.parquet"
    },
    {
        "name": "fattail_tech",
        "env": FatTailNoRAGTradeEnv,
        "model": "./models/V4/fattail_no_rag/best_model.zip",
        "data": "full_tech_only.parquet"
    }
]


def run_agent(agent):
    print(f"\n🤖 Running {agent['name']}")

    df = pd.read_parquet(agent["data"])
    model = PPO.load(agent["model"])
    env = agent["env"](df, verbose=False)

    obs, info = env.reset()

    results = []
    last_date = None

    while True:
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        date = info.get("date") or env.unwrapped.current_date
        port_val = info.get("portfolio_value") or env.unwrapped.portfolio_value
        weights = info.get("weights") or env.unwrapped.current_weights

        weights = np.array(weights)

        # normalize (safety)
        if weights.sum() != 0:
            weights = weights / weights.sum()

        # stop duplicate spam
        if last_date is not None and date == last_date:
            break

        for i, ticker in enumerate(TICKERS):
            results.append({
                "Date": date,
                "Ticker": ticker,
                "Agent": agent["name"],
                "Weight": float(weights[i]),
                "PortfolioValue": float(port_val)
            })

        last_date = date

        if terminated or truncated:
            print(f"🛑 Finished at {date}")
            break

    env.close()

    out = pd.DataFrame(results)
    out["Date"] = pd.to_datetime(out["Date"])

    return out


def main():
    print("\n🚀 QUICK INFERENCE RUN\n")

    all_data = []

    for agent in AGENTS:
        df = run_agent(agent)
        all_data.append(df)

    final = pd.concat(all_data, axis=0)
    final.sort_values(["Date", "Ticker"], inplace=True)

    final.to_parquet("quick_weights.parquet")
    final.to_csv("quick_weights.csv", index=False)

    print("\n✅ DONE — quick_weights generated\n")


if __name__ == "__main__":
    main()