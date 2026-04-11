
"""
This environment has basically been able to generate these metrics. 
=====================================================================================
 FINAL SHOWDOWN: FAT-TAIL vs GAUSSIAN vs S&P 500 (2022-2026)
=====================================================================================
  Metric             |  Fat-Tail Agent   |  Gaussian Agent   |  S&P 500 (SPY)
  -------------------|-------------------|-------------------|------------------
  Final PV           |  $209,366.85      |  $212,065.05      |  $203,212.43
  Total Return       |  109.37%          |  112.07%          |  103.21%
  Annualised Return  |  19.46%           |  19.83%           |  18.61%
  Sharpe Ratio       |  0.6776           |  0.7365           |  0.7185
  Max Drawdown       |  30.11%           |  24.85%           |  24.54%

  RESEARCH RESULT: Gaussian outperformed FatTail by 2.70%
=====================================================================================

  But this is a very concentrated environment focusing only on 8 stocks. 
  New environment will bsically be introducing an inertia penalty to force the FatTailEnv
  to trade less and try to improve the sharpe ratio and instead fo killing at <40% drawdown
  lets introduce a recurring penalty to actually achieve some improvement in gaussian trade 
  env as well as fat tail env. Right now we tank this env and create a slighty refactored one
  implementing the discussed changes. 
"""
import os
import time
import warnings
import logging
from typing import Optional, Tuple, Dict, Any, List
import sys

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium.spaces import Box, Dict as DictSpace
from scipy.special import softmax as scipy_softmax

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TradeEnv")

# --- HYPERPARAMETERS & GLOBALS ---

TICKERS: List[str] = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]
N_ASSETS: int = len(TICKERS)          
N_RAG_DIM: int = 128

INITIAL_BALANCE: float = 100_000.0
TRANSACTION_COST_BPS: float = 10.0    
SLIPPAGE_BPS: float = 5.0            
RISK_FREE_RATE_ANNUAL: float = 0.02  
TRADING_DAYS_PER_YEAR: int = 252
RISK_FREE_RATE_DAILY: float = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR

REWARD_SHARPE: str = "sharpe"        
REWARD_SORTINO: str = "sortino"      

REWARD_WINDOW: int = 60              
WEIGHT_EPSILON: float = 1e-4
MAX_DRAWDOWN_THRESHOLD: float = 0.40  # 40 % peak-to-trough

# --- FEATURE ALIGNMENT ---
TECHNICAL_COLS: List[str] = [
    "Open", "High", "Low", "close", "Volume",  # The base 5 from Parquet
    "log_return",          # daily log return
    "rsi_scaled",          # RSI / 100
    "macd_norm",           # MACD / ATR normalised
    "bb_pct_b",            # Bollinger %B
    "sma30_ratio",         # Price / SMA30
    "sma60_ratio",         # Price / SMA60
    "rel_volume",          # Volume / 20-day avg volume
    "atr_norm",            # ATR / Price  (normalised)
    "obv_norm",            # OBV z-scored
    "cci_norm",            # CCI / 200 (normalised)
    "adx_scaled",          # ADX / 100
    "stoch_k_scaled",      # Stochastic %K / 100
    "williams_r_scaled",   # Williams %R / (-100), inverted to [0,1]
]
RAG_COLS: List[str] = [f"rag_emb_{i:03d}" for i in range(N_RAG_DIM)]
ALL_FEATURE_COLS: List[str] = TECHNICAL_COLS + RAG_COLS   

N_FEATURES: int = len(ALL_FEATURE_COLS)  # 18 + 128 = 146

# --- FAST VECTORIZED DATA LOADER ---
def dataframe_to_3d_array_fast(
    df: pd.DataFrame,
    tickers: List[str] = TICKERS,
    feature_cols: List[str] = ALL_FEATURE_COLS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    logger.info("Building 3-D observation array from DataFrame (Vectorized)...")
    t0 = time.perf_counter()

    df = df.sort_index()
    dates = df.index.get_level_values("Date").unique().sort_values()
    T = len(dates)
    N = len(tickers)
    F = len(feature_cols)

    obs_array = np.zeros((T, N, F), dtype=np.float32)
    close_array = np.full((T, N), fill_value=np.nan, dtype=np.float32)

    date_idx = pd.Series(np.arange(T), index=dates)
    ticker_idx = pd.Series(np.arange(N), index=tickers)

    row_tickers = df.index.get_level_values("Ticker")
    valid_mask = row_tickers.isin(tickers)
    df_valid = df[valid_mask]

    t_coords = date_idx[df_valid.index.get_level_values("Date")].values
    n_coords = ticker_idx[df_valid.index.get_level_values("Ticker")].values

    # Strict check to ensure no silent failures on missing columns
    missing_cols = [col for col in feature_cols if col not in df_valid.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in DataFrame: {missing_cols}")

    obs_array[t_coords, n_coords, :] = df_valid[feature_cols].values.astype(np.float32)
    
    if "close" in df_valid.columns:
        close_array[t_coords, n_coords] = df_valid["close"].values.astype(np.float32)

    elapsed = time.perf_counter() - t0
    logger.info(
        f"3-D array built: shape={obs_array.shape}  "
        f"close_shape={close_array.shape}  time={elapsed:.2f}s"
    )
    return obs_array, dates.values, close_array


def normalise_weights(raw_action: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.array(raw_action, dtype=np.float64) / max(temperature, 1e-8)
    weights = scipy_softmax(scaled).astype(np.float32)
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum() + 1e-9
    return weights

def compute_sharpe(returns: np.ndarray, rf_daily: float = RISK_FREE_RATE_DAILY) -> float:
    excess = returns - rf_daily
    if len(excess) < 2:
        return 0.0
    mu = np.mean(excess)
    sigma = np.std(excess, ddof=1) + 1e-9
    return float((mu / sigma) * np.sqrt(TRADING_DAYS_PER_YEAR))

def compute_sortino(returns: np.ndarray, rf_daily: float = RISK_FREE_RATE_DAILY) -> float:
    excess = returns - rf_daily
    if len(excess) < 2:
        return 0.0
    mu = np.mean(excess)
    downside = excess[excess < 0.0]
    if len(downside) == 0:
        return float(mu * np.sqrt(TRADING_DAYS_PER_YEAR) * 10.0)  
    semi_std = np.sqrt(np.mean(downside ** 2)) + 1e-9
    return float((mu / semi_std) * np.sqrt(TRADING_DAYS_PER_YEAR))


class TradeEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"]}

    def __init__(
        self,
        df: pd.DataFrame,
        reward_schema: str = REWARD_SHARPE,
        transaction_cost: float = TRANSACTION_COST_BPS,
        slippage: float = SLIPPAGE_BPS,
        softmax_temp: float = 1.0,
        reward_window: int = REWARD_WINDOW,
        max_drawdown: float = MAX_DRAWDOWN_THRESHOLD,
        verbose: bool = True,
    ) -> None:
        super().__init__()

        assert reward_schema in (REWARD_SHARPE, REWARD_SORTINO), (
            f"reward_schema must be '{REWARD_SHARPE}' or '{REWARD_SORTINO}', "
            f"got '{reward_schema}'"
        )
        self.reward_schema = reward_schema
        self.verbose = verbose

        self.transaction_cost = transaction_cost * 1e-4
        self.slippage = slippage * 1e-4
        self.total_cost_rate = self.transaction_cost + self.slippage

        self.softmax_temp = softmax_temp
        self.reward_window = reward_window
        self.max_drawdown = max_drawdown

        logger.info(f"Initialising TradeEnv  reward_schema={reward_schema}")
        self.obs_array, self.dates, self.close_array = dataframe_to_3d_array_fast(df)

        self.max_steps: int = len(self.dates) - 1   

        self.action_space = Box(
            low=0.0, high=1.0, shape=(N_ASSETS,), dtype=np.float32
        )
        self.observation_space = DictSpace({
            "holdings": Box(
                low=0.0, high=1.0,
                shape=(N_ASSETS,), dtype=np.float32
            ),
            "context": Box(
                low=-np.inf, high=np.inf,
                shape=(3,), dtype=np.float32
            ),
            "ticker": Box(
                low=-np.inf, high=np.inf,
                shape=(N_ASSETS, N_FEATURES), dtype=np.float32
            ),
        })

        self.step_idx: int = 0
        self.account_balance: float = INITIAL_BALANCE
        self.portfolio_value: float = INITIAL_BALANCE
        self.peak_portfolio_value: float = INITIAL_BALANCE
        self.transaction_count: int = 0
        self.current_weights: np.ndarray = np.zeros(N_ASSETS, dtype=np.float32)

        self._return_buffer: List[float] = []
        self._ep_returns: List[float] = []
        self._ep_rewards: List[float] = []
        self._ep_turnover: List[float] = []

        logger.info(
            f"TradeEnv ready  |  timesteps={self.max_steps}  "
            f"assets={N_ASSETS}  features={N_FEATURES}  "
            f"cost={transaction_cost}bps  slippage={slippage}bps"
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        
        super().reset(seed=seed)

        start_step: int = 0
        if options is not None:
            start_step = int(options.get("start_step", 0))
        self.step_idx = max(0, min(start_step, self.max_steps - 1))

        self.account_balance = INITIAL_BALANCE
        self.portfolio_value = INITIAL_BALANCE
        self.peak_portfolio_value = INITIAL_BALANCE
        self.transaction_count = 0
        self.current_weights = np.zeros(N_ASSETS, dtype=np.float32)

        self._return_buffer = []
        self._ep_returns = []
        self._ep_rewards = []
        self._ep_turnover = []

        obs = self._get_obs()
        info: Dict[str, Any] = {
            "step_idx": self.step_idx,
            "date": str(self.dates[self.step_idx]),
            "portfolio_value": self.portfolio_value,
        }
        return obs, info

    def _get_obs(self) -> Dict[str, np.ndarray]:
        ticker_obs = self.obs_array[self.step_idx]   # shape (8, 146)

        log_balance_ratio = float(
            np.log(max(self.account_balance, 1.0) / INITIAL_BALANCE)
        )
        log_pv_ratio = float(
            np.log(max(self.portfolio_value, 1.0) / INITIAL_BALANCE)
        )
        txn_norm = float(np.clip(self.transaction_count / 1000.0, 0.0, 10.0))

        context_obs = np.array(
            [log_balance_ratio, log_pv_ratio, txn_norm], dtype=np.float32
        )

        return {
            "holdings": self.current_weights.copy(),
            "context": context_obs,
            "ticker": ticker_obs.astype(np.float32),
        }

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self.step_idx < self.max_steps, (
            "step() called beyond max_steps; call reset() first."
        )

        target_weights = normalise_weights(action, temperature=self.softmax_temp)

        weight_delta = target_weights - self.current_weights        
        turnover = float(np.sum(np.abs(weight_delta)))              
        self.transaction_count += 1

        cost = turnover * self.total_cost_rate * self.portfolio_value
        self.account_balance -= cost

        close_t = self.close_array[self.step_idx]       # (8,)
        close_t1 = self.close_array[self.step_idx + 1]  # (8,)

        valid = ~(np.isnan(close_t) | np.isnan(close_t1) | (close_t == 0.0))
        asset_returns = np.where(valid, (close_t1 - close_t) / (close_t + 1e-9), 0.0)
        asset_returns = asset_returns.astype(np.float32)

        pf_return = float(np.dot(target_weights, asset_returns))

        prev_pf_value = self.portfolio_value
        self.portfolio_value = max(
            (self.portfolio_value - cost) * (1.0 + pf_return), 0.01
        )
        self.account_balance = self.portfolio_value   

        if self.portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = self.portfolio_value

        daily_log_return = float(
            np.log(max(self.portfolio_value, 1e-6) / max(prev_pf_value, 1e-6))
        )

        self._return_buffer.append(daily_log_return)
        if len(self._return_buffer) > self.reward_window:
            self._return_buffer.pop(0)

        self._ep_returns.append(daily_log_return)
        self._ep_turnover.append(turnover)

        ret_array = np.array(self._return_buffer, dtype=np.float64)

        if self.reward_schema == REWARD_SHARPE:
            raw_reward = compute_sharpe(ret_array)
        else:
            raw_reward = compute_sortino(ret_array)

        reward = float(np.clip(raw_reward / 10.0, -5.0, 5.0))
        if 0.001 < turnover < 0.05:
            reward -= 0.1  # Constant "tax" on micro-trading
        
        # 3. DRAWDOWN VELOCITY PENALTY (Punish "Cliff" drops)
        # If the portfolio value drops by more than 2% in a SINGLE step.
        daily_return = (self.portfolio_value / prev_pf_value) - 1.0
        if daily_return < -0.02:
            # We scale the punishment: a -4% drop is twice as bad as -2%
            velocity_penalty = abs(daily_return) * 10.0 
            reward -= velocity_penalty
            
        self._ep_rewards.append(reward)

        self.current_weights = target_weights.copy()
        self.step_idx += 1

        truncated: bool = False
        terminated: bool = False

        if self.step_idx >= self.max_steps:
            terminated = True

        drawdown = (self.peak_portfolio_value - self.portfolio_value) / (
            self.peak_portfolio_value + 1e-9
        )
        if drawdown >= self.max_drawdown:
            terminated = True
            reward -= 1.0   
            if self.verbose:
                logger.warning(
                    f"Episode terminated early: drawdown={drawdown:.2%}  "
                    f"step={self.step_idx}"
                )

        if not terminated:
            obs = self._get_obs()
        else:
            obs = self._get_obs()  
            if self.verbose:
                self._log_episode_summary()

        info: Dict[str, Any] = {
            "step_idx": self.step_idx,
            "date": str(self.dates[min(self.step_idx, self.max_steps - 1)]),
            "portfolio_value": self.portfolio_value,
            "pf_return_daily": daily_log_return,
            "turnover": turnover,
            "cost_paid": cost,
            "drawdown": drawdown,
            "reward_raw": raw_reward,
            "transaction_count": self.transaction_count,
            "weights": target_weights.tolist(),
            "asset_returns": asset_returns.tolist(),
        }

        return obs, reward, terminated, truncated, info

    def render(self, mode: str = "human") -> None:
        if mode != "human":
            return
        date_str = str(self.dates[min(self.step_idx, self.max_steps - 1)])
        bar = "=" * 72
        print(f"\n{bar}")
        print(
            f"  Date           : {date_str}\n"
            f"  Step           : {self.step_idx} / {self.max_steps}\n"
            f"  Portfolio Value: ${self.portfolio_value:>15,.2f}\n"
            f"  P&L            : ${self.portfolio_value - INITIAL_BALANCE:>+15,.2f}  "
            f"({(self.portfolio_value / INITIAL_BALANCE - 1) * 100:+.2f}%)\n"
            f"  Reward Schema  : {self.reward_schema.upper()}\n"
            f"  Transactions   : {self.transaction_count}"
        )
        print(f"\n  {'Ticker':<8}  {'Weight':>8}  {'Return':>10}")
        print(f"  {'------':<8}  {'------':>8}  {'------':>10}")
        asset_returns = self._last_asset_returns if hasattr(self, "_last_asset_returns") else [0.0] * N_ASSETS
        for i, tk in enumerate(TICKERS):
            print(
                f"  {tk:<8}  {self.current_weights[i]:>7.2%}  "
                f"{asset_returns[i]:>+9.4f}"
            )
        print(f"{bar}\n")


    def get_episode_metrics(self) -> Dict[str, float]:
        rets = np.array(self._ep_returns, dtype=np.float64)
        if len(rets) == 0:
            return {}

        total_return = float(np.exp(np.sum(rets)) - 1.0)
        ann_return = float(
            (1.0 + total_return) ** (TRADING_DAYS_PER_YEAR / max(len(rets), 1)) - 1.0
        )
        sharpe = compute_sharpe(rets)
        sortino = compute_sortino(rets)
        max_dd = self._compute_max_drawdown(rets)
        avg_turnover = float(np.mean(self._ep_turnover)) if self._ep_turnover else 0.0
        total_cost_bps = avg_turnover * (self.transaction_cost + self.slippage) * 1e4

        return {
            "total_return": total_return,
            "annualised_return": ann_return,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "n_steps": len(rets),
            "avg_daily_return": float(np.mean(rets)),
            "volatility_daily": float(np.std(rets, ddof=1)),
            "avg_turnover": avg_turnover,
            "est_cost_bps_per_day": total_cost_bps,
            "final_portfolio_value": self.portfolio_value,
            "transaction_count": self.transaction_count,
        }

    @staticmethod
    def _compute_max_drawdown(log_returns: np.ndarray) -> float:
        if len(log_returns) == 0:
            return 0.0
        cum = np.exp(np.cumsum(log_returns))
        running_max = np.maximum.accumulate(cum)
        drawdowns = (running_max - cum) / (running_max + 1e-9)
        return float(np.max(drawdowns))

    def _log_episode_summary(self) -> None:
        metrics = self.get_episode_metrics()
        logger.info(
            f"\n{'─'*60}\n"
            f"  EPISODE SUMMARY  [{self.reward_schema.upper()}]\n"
            f"{'─'*60}\n"
            f"  Steps           : {metrics.get('n_steps', 0)}\n"
            f"  Final PV        : ${metrics.get('final_portfolio_value', 0):>12,.2f}\n"
            f"  Total Return    : {metrics.get('total_return', 0):>+.2%}\n"
            f"  Ann. Return     : {metrics.get('annualised_return', 0):>+.2%}\n"
            f"  Sharpe Ratio    : {metrics.get('sharpe_ratio', 0):>+.4f}\n"
            f"  Sortino Ratio   : {metrics.get('sortino_ratio', 0):>+.4f}\n"
            f"  Max Drawdown    : {metrics.get('max_drawdown', 0):>.2%}\n"
            f"  Avg Turnover    : {metrics.get('avg_turnover', 0):>.4f}\n"
            f"  Transactions    : {metrics.get('transaction_count', 0)}\n"
            f"{'─'*60}"
        )

    def _get_obs_space_sample(self) -> Dict[str, np.ndarray]:
        return self.observation_space.sample()

    def close(self) -> None:
        pass


class GaussianTradeEnv(TradeEnv):
    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        kwargs.setdefault("reward_schema", REWARD_SHARPE)
        kwargs.setdefault("softmax_temp", 1.0)
        super().__init__(df, **kwargs)
        logger.info("GaussianTradeEnv initialised  (Sharpe optimisation)")


class FatTailTradeEnv(TradeEnv):
    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        kwargs.setdefault("reward_schema", REWARD_SORTINO)
        kwargs.setdefault("softmax_temp", 0.8)   # slightly more concentrated bets
        super().__init__(df, **kwargs)
        logger.info("FatTailTradeEnv initialised  (Sortino optimisation)")


def make_gaussian_env(df: pd.DataFrame, **kwargs):
    """Factory for GaussianTradeEnv — use with SB3 make_vec_env()."""
    def _init():
        return GaussianTradeEnv(df, **kwargs)
    return _init

def make_fat_tail_env(df: pd.DataFrame, **kwargs):
    def _init():
        return FatTailTradeEnv(df, **kwargs)
    return _init


try:
    gym.register(
        id="GaussianTradeEnv-v0",
        entry_point="trading_env:GaussianTradeEnv",
    )
    gym.register(
        id="FatTailTradeEnv-v0",
        entry_point="trading_env:FatTailTradeEnv",
    )
except Exception:
    pass   


if __name__ == "__main__":
    logger.info("Running smoke test with synthetic data …")

    np.random.seed(42)
    n_days = 500
    dates = pd.date_range("2010-01-01", periods=n_days, freq="B")
    records = []

    for date in dates:
        for ticker in TICKERS:
            row: Dict[str, Any] = {"Date": date, "Ticker": ticker}
            
            # Generate a baseline close price
            base_price = 100.0 * np.exp(np.random.normal(0, 0.02) * np.random.randint(1, 50))
            
            # Populate all required technical columns
            for col in TECHNICAL_COLS:
                if col in ["Open", "High", "Low", "close"]:
                    row[col] = base_price * float(np.random.normal(1, 0.01))
                elif col == "Volume":
                    row[col] = float(np.random.randint(10000, 5000000))
                else:
                    row[col] = float(np.random.randn())
            
            # Populate RAG placeholders
            for col in RAG_COLS:
                row[col] = 0.0
                
            records.append(row)

    synthetic_df = pd.DataFrame(records)
    synthetic_df = synthetic_df.set_index(["Date", "Ticker"]).sort_index()

    for EnvClass, name in [
        (GaussianTradeEnv, "GaussianTradeEnv"),
        (FatTailTradeEnv, "FatTailTradeEnv"),
    ]:
        logger.info(f"\nTesting {name} …")
        env = EnvClass(synthetic_df, verbose=True)

        from gymnasium.utils.env_checker import check_env
        try:
            check_env(env, warn=True)
            logger.info(f"  ✓  gymnasium check_env passed for {name}")
        except Exception as e:
            logger.warning(f"  ✗  check_env warning: {e}")

        obs, info = env.reset(seed=0)
        logger.info(
            f"  Reset OK  |  holdings={obs['holdings'].shape}  "
            f"context={obs['context'].shape}  ticker={obs['ticker'].shape}"
        )

        total_reward = 0.0
        for step_n in range(min(200, env.max_steps)):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        metrics = env.get_episode_metrics()
        logger.info(
            f"  Steps run       : {metrics.get('n_steps', 0)}\n"
            f"  Total reward    : {total_reward:.4f}\n"
            f"  Sharpe ratio    : {metrics.get('sharpe_ratio', 0):.4f}\n"
            f"  Sortino ratio   : {metrics.get('sortino_ratio', 0):.4f}\n"
            f"  Max Drawdown    : {metrics.get('max_drawdown', 0):.2%}\n"
            f"  Final PV        : ${metrics.get('final_portfolio_value', 0):,.2f}"
        )
        env.close()

    logger.info("\nSmoke test complete. ✓")
    sys.exit(0)