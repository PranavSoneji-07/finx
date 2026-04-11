import os
import multiprocessing
import pandas as pd
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed

# Ensure you are importing from your updated V3 environment file
from trading_env3 import GaussianTradeEnv, FatTailTradeEnv

# --- V3 GLOBAL CONFIG ---
ENV_VERSION = "V3"
TIMESTEPS = 10_000_000  # Long-term grind for DSA session
CORES_PER_AGENT = 4     # 8 total as discussed
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M")

# Upgraded Brain: 256-wide networks to handle new penalties
PPO_POLICY_KWARGS = dict(net_arch=dict(pi=[256, 256, 256], vf=[256, 256, 256]))

class FinancialLoggingCallback(BaseCallback):
    """Logs financial metrics to TensorBoard. Silent on console."""
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        for idx, done in enumerate(self.locals["dones"]):
            if done:
                info = self.locals["infos"][idx]
                # These will appear under the 'Financials' tab in TensorBoard
                self.logger.record("Financials/Portfolio_Value", info.get("portfolio_value", 0))
                self.logger.record("Financials/Drawdown", info.get("drawdown", 0))
                self.logger.record("Financials/Turnover", info.get("turnover", 0))
                self.logger.record("Financials/Daily_Return", info.get("pf_return_daily", 0))
                self.logger.record("Financials/Raw_Score", info.get("reward_raw", 0))
        return True

def make_env(env_class, df, rank, seed=0):
    def _init():
        # Set verbose=False to keep your console clean
        env = env_class(df, verbose=False)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed)
    return _init

def train_single_agent(env_class, train_df, val_df, agent_name, total_timesteps, num_cpu):
    # Versioned paths: ./logs/V3/20260311_FatTail
    log_path = os.path.join("logs", ENV_VERSION, f"{TIMESTAMP}_{agent_name}")
    model_dir = os.path.join("models", ENV_VERSION, agent_name)
    os.makedirs(model_dir, exist_ok=True)

    # 1. Setup Environments
    train_env = SubprocVecEnv([make_env(env_class, train_df, i) for i in range(num_cpu)])
    eval_env = DummyVecEnv([make_env(env_class, val_df, 999)])

    # 2. Setup Callbacks (Silent on console)
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=model_dir,
        log_path=log_path, 
        eval_freq=max(20_000 // num_cpu, 1), 
        deterministic=True, 
        verbose=0 
    )
    
    finance_callback = FinancialLoggingCallback()
    callback_list = CallbackList([eval_callback, finance_callback])

    # 3. Initialize FRESH V3 Model (No loading of old V2 models!)
    print(f"[{agent_name}] Initializing fresh V3 model...")
    model = PPO(
        "MultiInputPolicy", 
        train_env,
        policy_kwargs=PPO_POLICY_KWARGS,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        verbose=0, # This kills the PPO table output on console
        tensorboard_log=log_path
    )

    # 4. Start Training
    # reset_num_timesteps=True ensures Step 0 start for V3
    model.learn(
        total_timesteps=total_timesteps, 
        callback=callback_list, 
        tb_log_name="run", 
        reset_num_timesteps=True
    )
    
    model.save(os.path.join(model_dir, "latest_model"))
    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    multiprocessing.freeze_support()

    print(f"--- Launching Parallel V3 Training ({ENV_VERSION}) ---")
    try:
        train_df = pd.read_parquet("data_train.parquet")
        val_df = pd.read_parquet("data_val.parquet")
    except Exception as e:
        print(f"Data error: {e}")
        exit(1)

    # Gaussian Process
    p1 = multiprocessing.Process(
        target=train_single_agent, 
        args=(GaussianTradeEnv, train_df, val_df, "Gaussian", TIMESTEPS, CORES_PER_AGENT)
    )
    
    # FatTail Process
    p2 = multiprocessing.Process(
        target=train_single_agent, 
        args=(FatTailTradeEnv, train_df, val_df, "FatTail", TIMESTEPS, CORES_PER_AGENT)
    )

    p1.start()
    p2.start()

    print(f"Training in background. View logs: tensorboard --logdir=logs/{ENV_VERSION}")
    
    p1.join()
    p2.join()
    print("V3 Training Complete.")