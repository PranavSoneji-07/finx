import os
import multiprocessing
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed

# Import your custom environment classes
from trading_env2 import GaussianTradeEnv, FatTailTradeEnv

class TensorboardLoggingCallback(BaseCallback):
    """Custom callback to extract and log financial metrics to TensorBoard."""
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # Loop through the vectorized environments to see if any just finished an episode
        for idx, done in enumerate(self.locals["dones"]):
            if done:
                info = self.locals["infos"][idx]
                # Log financial data to a custom TensorBoard tab
                self.logger.record("Financials/Portfolio_Value", info.get("portfolio_value", 0))
                self.logger.record("Financials/Drawdown", info.get("drawdown", 0))
                self.logger.record("Financials/Turnover", info.get("turnover", 0))
                self.logger.record("Financials/Total_Transactions", info.get("transaction_count", 0))
                self.logger.record("Financials/Raw_Ratio_Score", info.get("reward_raw", 0))
        return True

def load_data(parquet_path: str) -> pd.DataFrame:
    print(f"Loading {parquet_path}...")
    return pd.read_parquet(parquet_path)

def make_env(env_class, df, rank, seed=0):
    """Utility function for multi-core environment generation."""
    def _init():
        env = env_class(df, verbose=False)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed)
    return _init

def train_single_agent(env_class, train_df, val_df, agent_name, total_timesteps, num_cpu):
    print(f"[{agent_name}] Initializing training on {num_cpu} cores...")

    # Set up directory architecture
    log_dir = f"./logs/{agent_name}/"
    model_dir = f"./models/{agent_name}/"
    best_model_path = os.path.join(model_dir, "best_model")
    best_model_file = f"{best_model_path}.zip"
    
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # 1. Train Env gets the Training Data
    train_env = SubprocVecEnv([make_env(env_class, train_df, i) for i in range(num_cpu)])
    
    # 2. Eval Env gets the Validation Data
    eval_env = DummyVecEnv([make_env(env_class, val_df, 999)])

    # Setup the callbacks
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=model_dir,
        log_path=log_dir, 
        eval_freq=max(10_000 // num_cpu, 1), 
        deterministic=True, 
        render=False,
        verbose=0
    )
    
    logger_callback = TensorboardLoggingCallback()
    callback_list = CallbackList([eval_callback, logger_callback])

    # Check for existing model
    if os.path.exists(best_model_file):
        print(f"[{agent_name}] Found existing best model! Loading...")
        model = PPO.load(best_model_path, env=train_env, tensorboard_log=log_dir)
    else:
        print(f"[{agent_name}] Starting fresh model.")
        model = PPO(
            "MultiInputPolicy", 
            train_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=0,  # Keep output clean for multiprocessing
            tensorboard_log=log_dir
        )

    print(f"[{agent_name}] Training started for {total_timesteps} steps...")
    model.learn(total_timesteps=total_timesteps, callback=callback_list, tb_log_name="PPO", reset_num_timesteps=False)
    
    model.save(os.path.join(model_dir, "latest_model"))
    print(f"[{agent_name}] Training complete!")
    
    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    # Crucial for Windows multiprocessing
    multiprocessing.freeze_support()

    try:
        train_df = load_data("data_train.parquet")
        val_df = load_data("data_val.parquet")
    except FileNotFoundError as e:
        print(f"Data loading failed: {e}. Please ensure Parquet files are in the same directory.")
        exit(1)

    TIMESTEPS = 2_000_000  # Adjust as needed
    CORES_PER_AGENT = 4

    # Assign 4 cores to Gaussian, 4 cores to FatTail
    p1 = multiprocessing.Process(
        target=train_single_agent, 
        args=(GaussianTradeEnv, train_df, val_df, "Gaussian", TIMESTEPS, CORES_PER_AGENT)
    )
    
    p2 = multiprocessing.Process(
        target=train_single_agent, 
        args=(FatTailTradeEnv, train_df, val_df, "FatTail", TIMESTEPS, CORES_PER_AGENT)
    )

    print("Launching parallel training routines...")
    p1.start()
    p2.start()

    p1.join()
    p2.join()

    print("All training operations finished successfully.")