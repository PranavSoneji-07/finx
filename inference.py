import os
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

# Import your V4 environments
from trading_env4 import (
    GaussianTradeEnv,
    FatTailTradeEnv,
    GaussianNoRAGTradeEnv,
    FatTailNoRAGTradeEnv
)

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]

# Map each agent to its specific environment, model path, and the FULL dataset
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

def run_agent_inference(agent_config):
    agent_name = agent_config["name"]
    model_path = agent_config["model_path"]
    data_path = agent_config["data_path"]
    EnvClass = agent_config["env_class"]
    
    print(f"\n🤖 Booting up Agent: {agent_name}...")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing data file: {data_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model file: {model_path}")
        
    # Load Data and Model
    df = pd.read_parquet(data_path)
    model = PPO.load(model_path)
    
    # Initialize Environment
    env = EnvClass(df, verbose=False) 
    
    obs, info = env.reset()
    done = False
    
    history = []
    
    print(f"   -> Extracting daily brain-states for 26-year simulation...")
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # ==========================================
        # ⚠️ CRITICAL EXTRACTION STEP ⚠️
        # We need the Date, Portfolio Value, and Weights for THIS specific step.
        # If these are not in 'info', you might need to pull them directly from the env 
        # e.g., current_date = env.unwrapped.current_date
        # ==========================================
        current_date = info.get('date') or env.unwrapped.current_date 
        portfolio_value = info.get('portfolio_value') or env.unwrapped.portfolio_value
        weights = info.get('weights') or env.unwrapped.current_weights 
        
        # Append the state for all 8 tickers
        for i, ticker in enumerate(TICKERS):
            
            history.append({
                "Date": current_date,
                "Ticker": ticker,
                f"weight_{agent_name}": float(weights[i]),
                f"port_val_{agent_name}": float(portfolio_value)
            })
        
        
    env.close()
    
    # Clean up and return as a DataFrame
    agent_df = pd.DataFrame(history)
    agent_df['Date'] = pd.to_datetime(agent_df['Date'])
    return agent_df

def main():
    print("==================================================")
    print("🚀 STARTING MASTER INFERENCE RUN (2000-2026)")
    print("==================================================")
    
    all_results = []

    for config in AGENTS:
        try:
            agent_df = run_agent_inference(config)
            all_results.append(agent_df)
        except Exception as e:
            print(f"❌ Failed to run {config['name']}: {e}")
            return

    print("\n🔗 Merging Agent Results...")
    # Merge all 4 dataframes together on Date and Ticker
    final_df = all_results[0]
    for next_df in all_results[1:]:
        final_df = pd.merge(final_df, next_df, on=["Date", "Ticker"], how="outer")

    # Sort perfectly for the Next.js playback loop
    final_df.sort_values(by=['Date', 'Ticker'], inplace=True)
    final_df.to_csv("agent_weights_history.csv", index=False)
    print("✅ SUCCESS: agent_weights_history.csv generated!")

if __name__ == "__main__":
    main()

