import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from trading_env2 import GaussianTradeEnv, FatTailTradeEnv, TICKERS, INITIAL_BALANCE, TRADING_DAYS_PER_YEAR

def load_data(parquet_path: str) -> pd.DataFrame:
    print(f"Loading {parquet_path}...")
    return pd.read_parquet(parquet_path)

def run_evaluation(env_class, df, agent_name):
    model_path = f"./models/{agent_name}/best_model.zip"
    if not os.path.exists(model_path):
        print(f"Warning: No model found at {model_path}")
        return None

    env = env_class(df, verbose=False)
    model = PPO.load(model_path)
    obs, info = env.reset()
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    metrics = env.get_episode_metrics()
    env.close()
    return metrics

def run_spy_benchmark(df):
    """Simulates a 100% SPY Buy & Hold strategy using the environment logic."""
    env = GaussianTradeEnv(df, verbose=False) # Use either env, math is the same
    obs, info = env.reset()
    spy_idx = TICKERS.index("SPY")
    done = False
    
    # Create a dummy action: 1.0 for SPY, 0.0 for everything else
    spy_action = np.zeros(len(TICKERS))
    spy_action[spy_idx] = 1.0 

    while not done:
        # We use a static action (100% SPY) every single day
        obs, reward, terminated, truncated, info = env.step(spy_action)
        done = terminated or truncated

    metrics = env.get_episode_metrics()
    env.close()
    return metrics

if __name__ == "__main__":
    try:
        test_df = load_data("data_test.parquet")
    except FileNotFoundError:
        print("Error: Could not find data_test.parquet.")
        exit(1)

    # 1. Evaluate FatTail
    print("\nRunning FatTail Agent Evaluation...")
    fat_tail_results = run_evaluation(FatTailTradeEnv, test_df, "FatTail")

    # 2. Evaluate Gaussian
    print("Running Gaussian Agent Evaluation...")
    gaussian_results = run_evaluation(GaussianTradeEnv, test_df, "Gaussian")

    # 3. Run SPY Benchmark
    print("Running S&P 500 Benchmark...")
    spy_results = run_spy_benchmark(test_df)

    # --- THE TRIPLE COMPARISON TABLE ---
    print(f"\n{'='*85}")
    print(f" FINAL SHOWDOWN: FAT-TAIL vs GAUSSIAN vs S&P 500 (2022-2026)")
    print(f"{'='*85}")
    print(f"  Metric             |  Fat-Tail Agent   |  Gaussian Agent   |  S&P 500 (SPY)")
    print(f"  -------------------|-------------------|-------------------|------------------")
    
    def get_v(res, key, fmt_type):
        if not res: return "N/A"
        val = res.get(key, 0)
        if fmt_type == 'pv': return f"${val:,.2f}"
        if fmt_type == 'pct': return f"{val:.2%}"
        if fmt_type == 'num': return f"{val:.4f}"
        return str(val)

    print(f"  Final PV           |  {get_v(fat_tail_results, 'final_portfolio_value', 'pv'):<17}|  {get_v(gaussian_results, 'final_portfolio_value', 'pv'):<17}|  {get_v(spy_results, 'final_portfolio_value', 'pv')}")
    print(f"  Total Return       |  {get_v(fat_tail_results, 'total_return', 'pct'):<17}|  {get_v(gaussian_results, 'total_return', 'pct'):<17}|  {get_v(spy_results, 'total_return', 'pct')}")
    print(f"  Annualised Return  |  {get_v(fat_tail_results, 'annualised_return', 'pct'):<17}|  {get_v(gaussian_results, 'annualised_return', 'pct'):<17}|  {get_v(spy_results, 'annualised_return', 'pct')}")
    print(f"  Sharpe Ratio       |  {get_v(fat_tail_results, 'sharpe_ratio', 'num'):<17}|  {get_v(gaussian_results, 'sharpe_ratio', 'num'):<17}|  {get_v(spy_results, 'sharpe_ratio', 'num')}")
    print(f"  Max Drawdown       |  {get_v(fat_tail_results, 'max_drawdown', 'pct'):<17}|  {get_v(gaussian_results, 'max_drawdown', 'pct'):<17}|  {get_v(spy_results, 'max_drawdown', 'pct')}")
    
    if fat_tail_results and gaussian_results:
        diff = fat_tail_results['total_return'] - gaussian_results['total_return']
        print(f"\n  RESEARCH RESULT: Fat-Tail Outperformed Gaussian by {diff:+.2%}")
    print(f"{'='*85}\n")