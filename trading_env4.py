"""
trading_env4.py  —  Institutional-Grade RL Trading Environment  (V4)
=====================================================================================
ARCHITECTURE UPGRADES OVER V3
------------------------------

1. INERTIA PENALTY (New)
   Replaces the blunt micro-trade tax with a continuous, quadratic turnover penalty:

       inertia_penalty = INERTIA_LAMBDA * turnover^2

   This is smoother than a step-function threshold. The agent is penalised
   proportionally: small rebalances are cheap, large churns are expensive.
   The Gaussian agent uses a HIGHER lambda to force Sharpe-friendy patience.
   The FatTail agent uses a LOWER lambda to allow it to rotate defensively.

2. DRAWDOWN VELOCITY PENALTY (Upgraded from V3)
   V3 had a fixed threshold: "if daily_return < -2%, penalise".
   V4 replaces this with a CONTINUOUS exponential penalty:

       velocity_penalty = VELOCITY_SCALE * max(0, -daily_return - VELOCITY_FLOOR)^2

   This means a -3% day is ~4x worse than a -2% day (quadratic), but a -1.9% day
   has zero penalty (floor preserved). Much cleaner gradient signal.

3. RECURRING DRAWDOWN PENALTY (New — replaces the V3 hard kill at 40%)
   V3 killed the episode at 40% drawdown with a -1.0 shock.
   V4 introduces a CONTINUOUS drawdown tax that accrues per step:

       drawdown_tax = DRAWDOWN_TAX_SCALE * max(0, current_drawdown - DRAWDOWN_FREE_ZONE)

   This means the agent FEELS the drawdown deepening before hitting a cliff.
   Hard termination is preserved at MAX_DRAWDOWN_THRESHOLD (40%) as a backstop.

4. QUAD-CORE ABLATION SUPPORT (New)
   Four distinct environment subclasses map to the 4 ablation arms:

       Arm A — GaussianTradeEnv       : Sharpe  + RAG ON   + Inertia HIGH
       Arm B — FatTailTradeEnv        : Sortino + RAG ON   + Inertia LOW
       Arm C — GaussianNoRAGTradeEnv  : Sharpe  + RAG OFF  + Inertia HIGH
       Arm D — FatTailNoRAGTradeEnv   : Sortino + RAG OFF  + Inertia LOW

   "RAG OFF" zeroes out the rag_emb_* columns at observation time, giving the
   agent only the 18 technical features. This isolates the Alpha contribution
   of the RAG pipeline WITHOUT retraining a separate data pipeline.

5. POLICY NETWORK HINT (256x256x256)
   The environment now embeds net_arch metadata in its info dict at reset().
   When you construct your PPO policy, pass:
       policy_kwargs = dict(net_arch=[256, 256, 256])

=====================================================================================
RESULT TARGET (V4 goals vs V3 baseline)
-----------------------------------------
   Metric             |  V3 FatTail  |  V3 Gaussian  |  V4 Target
   -------------------|--------------|---------------|--------------------
   Max Drawdown       |  30.11%      |  24.85%       |  < 20% (both arms)
   Sharpe Ratio       |  0.6776      |  0.7365       |  > 0.85 (Gaussian)
   Sortino Ratio      |  ~1.1x Sharpe|  ~1.1x Sharpe |  > 1.4x Sharpe (FT)
   Avg Turnover       |  high        |  moderate     |  ↓ 30% (Inertia)
=====================================================================================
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

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TradeEnvV4")

# ---------------------------------------------------------------------------
# UNIVERSE & DIMENSIONS
# ---------------------------------------------------------------------------
TICKERS: List[str] = ["AAPL", "MSFT", "NVDA", "TSLA", "KO", "JPM", "XOM", "SPY"]
N_ASSETS: int = len(TICKERS)
N_RAG_DIM: int = 128

# ---------------------------------------------------------------------------
# FINANCIAL CONSTANTS
# ---------------------------------------------------------------------------
INITIAL_BALANCE: float = 100_000.0
TRANSACTION_COST_BPS: float = 10.0
SLIPPAGE_BPS: float = 5.0
RISK_FREE_RATE_ANNUAL: float = 0.02
TRADING_DAYS_PER_YEAR: int = 252
RISK_FREE_RATE_DAILY: float = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR

# ---------------------------------------------------------------------------
# REWARD SCHEMAS
# ---------------------------------------------------------------------------
REWARD_SHARPE: str = "sharpe"
REWARD_SORTINO: str = "sortino"
REWARD_WINDOW: int = 60

# ---------------------------------------------------------------------------
# V4 PENALTY HYPERPARAMETERS
# ---------------------------------------------------------------------------

# --- Inertia Penalty (quadratic turnover tax) ---
# Gaussian needs more patience → higher lambda
INERTIA_LAMBDA_GAUSSIAN: float = 0.15
# FatTail needs room to rotate defensively → lower lambda
INERTIA_LAMBDA_FATTAIL: float = 0.05

# --- Drawdown Velocity Penalty (continuous, quadratic) ---
VELOCITY_FLOOR: float = 0.02        # 2% daily drop is free — below this no penalty
VELOCITY_SCALE: float = 8.0         # Quadratic scale factor

# --- Recurring Drawdown Tax (continuous, per-step) ---
DRAWDOWN_FREE_ZONE: float = 0.10    # First 10% drawdown is free
DRAWDOWN_TAX_SCALE: float = 0.50    # Scale of the per-step tax above free zone

# --- Hard Termination ---
MAX_DRAWDOWN_THRESHOLD: float = 0.40  # 40% peak-to-trough kills episode
WEIGHT_EPSILON: float = 1e-4

# ---------------------------------------------------------------------------
# FEATURE COLUMNS  (must match your Parquet schema exactly)
# ---------------------------------------------------------------------------
TECHNICAL_COLS: List[str] = [
    "Open", "High", "Low", "close", "Volume",
    "log_return",
    "rsi_scaled",
    "macd_norm",
    "bb_pct_b",
    "sma30_ratio",
    "sma60_ratio",
    "rel_volume",
    "atr_norm",
    "obv_norm",
    "cci_norm",
    "adx_scaled",
    "stoch_k_scaled",
    "williams_r_scaled",
]
RAG_COLS: List[str] = [f"rag_emb_{i:03d}" for i in range(N_RAG_DIM)]
ALL_FEATURE_COLS: List[str] = TECHNICAL_COLS + RAG_COLS

N_TECH_FEATURES: int = len(TECHNICAL_COLS)   # 18
N_FEATURES: int = len(ALL_FEATURE_COLS)      # 18 + 128 = 146

# Slice indices for masking RAG at observation time (Ablation Arms C & D)
_RAG_START_IDX: int = N_TECH_FEATURES        # 18
_RAG_END_IDX: int = N_FEATURES               # 146


# ---------------------------------------------------------------------------
# FAST VECTORIZED DATA LOADER  (unchanged from V3, kept for continuity)
# ---------------------------------------------------------------------------
def dataframe_to_3d_array_fast(
    df: pd.DataFrame,
    tickers: List[str] = TICKERS,
    feature_cols: List[str] = ALL_FEATURE_COLS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Converts a MultiIndex (Date, Ticker) DataFrame into:
        obs_array   : float32 array of shape (T, N, F)
        dates       : sorted date array of length T
        close_array : float32 array of shape (T, N)
    """
    logger.info("Building 3-D observation array from DataFrame (Vectorized)…")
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


# ---------------------------------------------------------------------------
# UTILITY FUNCTIONS
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# BASE ENVIRONMENT  (V4)
# ---------------------------------------------------------------------------
class TradeEnvV4(gym.Env):
    """
    V4 base environment. Subclasses configure:
        - reward_schema   : 'sharpe' | 'sortino'
        - inertia_lambda  : quadratic turnover penalty coefficient
        - rag_enabled     : if False, RAG embedding columns are zeroed at obs time
    """
    metadata = {"render_modes": ["human", "none"]}

    # Subclasses override these:
    DEFAULT_REWARD_SCHEMA: str = REWARD_SHARPE
    DEFAULT_SOFTMAX_TEMP: float = 1.0
    DEFAULT_INERTIA_LAMBDA: float = INERTIA_LAMBDA_GAUSSIAN
    DEFAULT_RAG_ENABLED: bool = True

    def __init__(
        self,
        df: pd.DataFrame,
        reward_schema: Optional[str] = None,
        transaction_cost: float = TRANSACTION_COST_BPS,
        slippage: float = SLIPPAGE_BPS,
        softmax_temp: Optional[float] = None,
        reward_window: int = REWARD_WINDOW,
        max_drawdown: float = MAX_DRAWDOWN_THRESHOLD,
        inertia_lambda: Optional[float] = None,
        rag_enabled: Optional[bool] = None,
        verbose: bool = True,
    ) -> None:
        super().__init__()

        # -- Resolve config from subclass defaults or explicit override --
        self.reward_schema = reward_schema if reward_schema is not None else self.DEFAULT_REWARD_SCHEMA
        self.softmax_temp  = softmax_temp  if softmax_temp  is not None else self.DEFAULT_SOFTMAX_TEMP
        self.inertia_lambda = inertia_lambda if inertia_lambda is not None else self.DEFAULT_INERTIA_LAMBDA
        self.rag_enabled   = rag_enabled   if rag_enabled   is not None else self.DEFAULT_RAG_ENABLED
        self.verbose       = verbose

        assert self.reward_schema in (REWARD_SHARPE, REWARD_SORTINO), (
            f"reward_schema must be '{REWARD_SHARPE}' or '{REWARD_SORTINO}', "
            f"got '{self.reward_schema}'"
        )

        self.transaction_cost = transaction_cost * 1e-4
        self.slippage         = slippage * 1e-4
        self.total_cost_rate  = self.transaction_cost + self.slippage
        self.reward_window    = reward_window
        self.max_drawdown     = max_drawdown

        logger.info(
            f"Initialising {self.__class__.__name__}  "
            f"reward={self.reward_schema}  "
            f"rag={'ON' if self.rag_enabled else 'OFF'}  "
            f"inertia_lambda={self.inertia_lambda}"
        )

        self.obs_array, self.dates, self.close_array = dataframe_to_3d_array_fast(df)
        self.max_steps: int = len(self.dates) - 1

        # -- Spaces --
        self.action_space = Box(low=0.0, high=1.0, shape=(N_ASSETS,), dtype=np.float32)
        self.observation_space = DictSpace({
            "holdings": Box(
                low=0.0, high=1.0,
                shape=(N_ASSETS,), dtype=np.float32
            ),
            "context": Box(
                low=-np.inf, high=np.inf,
                shape=(5,), dtype=np.float32  # V4: +2 dims (drawdown, velocity)
            ),
            "ticker": Box(
                low=-np.inf, high=np.inf,
                shape=(N_ASSETS, N_FEATURES), dtype=np.float32
            ),
        })

        self._reset_state()

        logger.info(
            f"{self.__class__.__name__} ready  |  "
            f"timesteps={self.max_steps}  assets={N_ASSETS}  "
            f"features={N_FEATURES}  "
            f"cost={transaction_cost}bps  slippage={slippage}bps"
        )

    # -----------------------------------------------------------------------
    # STATE MANAGEMENT
    # -----------------------------------------------------------------------
    def _reset_state(self) -> None:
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
        self._last_asset_returns: List[float] = [0.0] * N_ASSETS
        self._last_daily_return: float = 0.0
        self._last_drawdown: float = 0.0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)

        start_step: int = 0
        if options is not None:
            start_step = int(options.get("start_step", 0))

        self._reset_state()
        self.step_idx = max(0, min(start_step, self.max_steps - 1))

        obs = self._get_obs()
        info: Dict[str, Any] = {
            "step_idx": self.step_idx,
            "date": str(self.dates[self.step_idx]),
            "portfolio_value": self.portfolio_value,
            "rag_enabled": self.rag_enabled,
            "reward_schema": self.reward_schema,
            "inertia_lambda": self.inertia_lambda,
            # Policy network hint for SB3 construction:
            "recommended_net_arch": [256, 256, 256],
        }
        return obs, info

    # -----------------------------------------------------------------------
    # OBSERVATION
    # -----------------------------------------------------------------------
    def _get_obs(self) -> Dict[str, np.ndarray]:
        ticker_obs = self.obs_array[self.step_idx].copy()   # (N, F)

        # --- RAG Ablation: zero out embedding columns if RAG is disabled ---
        if not self.rag_enabled:
            ticker_obs[:, _RAG_START_IDX:_RAG_END_IDX] = 0.0

        # --- Context vector (V4: 5 dims vs V3's 3) ---
        log_balance_ratio = float(np.log(max(self.account_balance, 1.0) / INITIAL_BALANCE))
        log_pv_ratio      = float(np.log(max(self.portfolio_value,  1.0) / INITIAL_BALANCE))
        txn_norm          = float(np.clip(self.transaction_count / 1000.0, 0.0, 10.0))
        # NEW: current drawdown as a direct signal to the agent
        drawdown_signal   = float(np.clip(self._last_drawdown, 0.0, 1.0))
        # NEW: last-step velocity signal (negative = drop, positive = rise)
        velocity_signal   = float(np.clip(self._last_daily_return, -0.10, 0.10))

        context_obs = np.array(
            [log_balance_ratio, log_pv_ratio, txn_norm, drawdown_signal, velocity_signal],
            dtype=np.float32
        )

        return {
            "holdings": self.current_weights.copy(),
            "context": context_obs,
            "ticker": ticker_obs.astype(np.float32),
        }

    # -----------------------------------------------------------------------
    # STEP
    # -----------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:

        assert self.step_idx < self.max_steps, (
            "step() called beyond max_steps; call reset() first."
        )

        # --- 1. Action → weights ---
        target_weights = normalise_weights(action, temperature=self.softmax_temp)

        # --- 2. Turnover & transaction cost ---
        weight_delta = target_weights - self.current_weights
        turnover     = float(np.sum(np.abs(weight_delta)))
        self.transaction_count += 1

        cost = turnover * self.total_cost_rate * self.portfolio_value
        self.account_balance -= cost

        # --- 3. Price returns ---
        close_t  = self.close_array[self.step_idx]
        close_t1 = self.close_array[self.step_idx + 1]

        valid = ~(np.isnan(close_t) | np.isnan(close_t1) | (close_t == 0.0))
        asset_returns = np.where(
            valid, (close_t1 - close_t) / (close_t + 1e-9), 0.0
        ).astype(np.float32)

        pf_return = float(np.dot(target_weights, asset_returns))

        # --- 4. Portfolio update ---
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
        daily_simple_return = (self.portfolio_value / max(prev_pf_value, 1e-6)) - 1.0

        # --- 5. Current drawdown ---
        drawdown = float(
            (self.peak_portfolio_value - self.portfolio_value)
            / (self.peak_portfolio_value + 1e-9)
        )

        # Store for observation context
        self._last_daily_return = daily_simple_return
        self._last_drawdown = drawdown
        self._last_asset_returns = asset_returns.tolist()

        # --- 6. Return buffer ---
        self._return_buffer.append(daily_log_return)
        if len(self._return_buffer) > self.reward_window:
            self._return_buffer.pop(0)

        self._ep_returns.append(daily_log_return)
        self._ep_turnover.append(turnover)

        ret_array = np.array(self._return_buffer, dtype=np.float64)

        # --- 7. Base reward (Sharpe or Sortino over rolling window) ---
        if self.reward_schema == REWARD_SHARPE:
            raw_reward = compute_sharpe(ret_array)
        else:
            raw_reward = compute_sortino(ret_array)

        reward = float(np.clip(raw_reward / 10.0, -5.0, 5.0))

        # ================================================================
        # V4 PENALTY BLOCK
        # ================================================================

        # -- 7a. Inertia Penalty (quadratic, continuous) --
        # Replaces V3's binary micro-trade tax. Smoothly penalises all
        # unnecessary rebalancing. Gaussian arm uses 3x higher lambda.
        inertia_penalty = self.inertia_lambda * (turnover ** 2)
        reward -= inertia_penalty

        # -- 7b. Drawdown Velocity Penalty (continuous quadratic) --
        # Punishes sharp single-step drops beyond the floor threshold.
        # A -3% day is ~4x worse than a -2% day (quadratic scaling).
        if daily_simple_return < -VELOCITY_FLOOR:
            excess_drop = abs(daily_simple_return) - VELOCITY_FLOOR
            velocity_penalty = VELOCITY_SCALE * (excess_drop ** 2)
            reward -= velocity_penalty
        else:
            velocity_penalty = 0.0

        # -- 7c. Recurring Drawdown Tax (per-step, continuous) --
        # Replaces V3's instantaneous hard-kill. The agent feels the
        # drawdown deepening every step, incentivising early recovery.
        if drawdown > DRAWDOWN_FREE_ZONE:
            drawdown_tax = DRAWDOWN_TAX_SCALE * (drawdown - DRAWDOWN_FREE_ZONE)
            reward -= drawdown_tax
        else:
            drawdown_tax = 0.0

        # ================================================================

        self._ep_rewards.append(reward)
        self.current_weights = target_weights.copy()
        self.step_idx += 1

        # --- 8. Termination logic ---
        truncated: bool  = False
        terminated: bool = False

        if self.step_idx >= self.max_steps:
            terminated = True

        if drawdown >= self.max_drawdown:
            terminated = True
            reward -= 1.0   # Hard terminal shock retained as backstop
            if self.verbose:
                logger.warning(
                    f"[{self.__class__.__name__}] Episode killed: "
                    f"drawdown={drawdown:.2%}  step={self.step_idx}"
                )

        # --- 9. Build observation & info ---
        obs = self._get_obs()

        if terminated and self.verbose:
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
            "inertia_penalty": inertia_penalty,
            "velocity_penalty": velocity_penalty,
            "drawdown_tax": drawdown_tax,
            "transaction_count": self.transaction_count,
            "weights": target_weights.tolist(),
            "asset_returns": asset_returns.tolist(),
            "rag_enabled": self.rag_enabled,
        }

        return obs, reward, terminated, truncated, info

    # -----------------------------------------------------------------------
    # RENDER
    # -----------------------------------------------------------------------
    def render(self, mode: str = "human") -> None:
        if mode != "human":
            return
        date_str = str(self.dates[min(self.step_idx, self.max_steps - 1)])
        bar = "=" * 76
        print(f"\n{bar}")
        print(
            f"  [{self.__class__.__name__}]  "
            f"RAG={'ON' if self.rag_enabled else 'OFF'}\n"
            f"  Date           : {date_str}\n"
            f"  Step           : {self.step_idx} / {self.max_steps}\n"
            f"  Portfolio Value: ${self.portfolio_value:>15,.2f}\n"
            f"  P&L            : ${self.portfolio_value - INITIAL_BALANCE:>+15,.2f}  "
            f"({(self.portfolio_value / INITIAL_BALANCE - 1) * 100:+.2f}%)\n"
            f"  Drawdown       : {self._last_drawdown:.2%}\n"
            f"  Reward Schema  : {self.reward_schema.upper()}\n"
            f"  Inertia Lambda : {self.inertia_lambda}\n"
            f"  Transactions   : {self.transaction_count}"
        )
        print(f"\n  {'Ticker':<8}  {'Weight':>8}  {'Return':>10}")
        print(f"  {'------':<8}  {'------':>8}  {'------':>10}")
        for i, tk in enumerate(TICKERS):
            print(
                f"  {tk:<8}  {self.current_weights[i]:>7.2%}  "
                f"{self._last_asset_returns[i]:>+9.4f}"
            )
        print(f"{bar}\n")

    # -----------------------------------------------------------------------
    # METRICS
    # -----------------------------------------------------------------------
    def get_episode_metrics(self) -> Dict[str, float]:
        rets = np.array(self._ep_returns, dtype=np.float64)
        if len(rets) == 0:
            return {}

        total_return = float(np.exp(np.sum(rets)) - 1.0)
        ann_return   = float(
            (1.0 + total_return) ** (TRADING_DAYS_PER_YEAR / max(len(rets), 1)) - 1.0
        )
        sharpe          = compute_sharpe(rets)
        sortino         = compute_sortino(rets)
        max_dd          = self._compute_max_drawdown(rets)
        avg_turnover    = float(np.mean(self._ep_turnover))  if self._ep_turnover  else 0.0
        avg_reward      = float(np.mean(self._ep_rewards))   if self._ep_rewards   else 0.0
        total_cost_bps  = avg_turnover * (self.transaction_cost + self.slippage) * 1e4

        return {
            "total_return":          total_return,
            "annualised_return":     ann_return,
            "sharpe_ratio":          sharpe,
            "sortino_ratio":         sortino,
            "max_drawdown":          max_dd,
            "n_steps":               len(rets),
            "avg_daily_return":      float(np.mean(rets)),
            "volatility_daily":      float(np.std(rets, ddof=1)),
            "avg_turnover":          avg_turnover,
            "est_cost_bps_per_day":  total_cost_bps,
            "final_portfolio_value": self.portfolio_value,
            "transaction_count":     self.transaction_count,
            "avg_reward":            avg_reward,
            "rag_enabled":           float(self.rag_enabled),
            "reward_schema":         self.reward_schema,
        }

    @staticmethod
    def _compute_max_drawdown(log_returns: np.ndarray) -> float:
        if len(log_returns) == 0:
            return 0.0
        cum         = np.exp(np.cumsum(log_returns))
        running_max = np.maximum.accumulate(cum)
        drawdowns   = (running_max - cum) / (running_max + 1e-9)
        return float(np.max(drawdowns))

    def _log_episode_summary(self) -> None:
        m = self.get_episode_metrics()
        logger.info(
            f"\n{'─'*64}\n"
            f"  EPISODE SUMMARY  [{self.__class__.__name__}]  "
            f"RAG={'ON' if self.rag_enabled else 'OFF'}\n"
            f"{'─'*64}\n"
            f"  Steps           : {m.get('n_steps', 0)}\n"
            f"  Final PV        : ${m.get('final_portfolio_value', 0):>12,.2f}\n"
            f"  Total Return    : {m.get('total_return', 0):>+.2%}\n"
            f"  Ann. Return     : {m.get('annualised_return', 0):>+.2%}\n"
            f"  Sharpe Ratio    : {m.get('sharpe_ratio', 0):>+.4f}\n"
            f"  Sortino Ratio   : {m.get('sortino_ratio', 0):>+.4f}\n"
            f"  Max Drawdown    : {m.get('max_drawdown', 0):>.2%}\n"
            f"  Avg Turnover    : {m.get('avg_turnover', 0):>.4f}\n"
            f"  Transactions    : {m.get('transaction_count', 0)}\n"
            f"  Avg Reward/Step : {m.get('avg_reward', 0):>+.4f}\n"
            f"{'─'*64}"
        )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# QUAD-CORE ABLATION SUBCLASSES
# ---------------------------------------------------------------------------

class GaussianTradeEnv(TradeEnvV4):
    """
    Arm A — Sharpe optimisation + RAG ON + HIGH inertia lambda.
    Trained to grow steadily, avoid volatility, and hold positions.
    """
    DEFAULT_REWARD_SCHEMA  = REWARD_SHARPE
    DEFAULT_SOFTMAX_TEMP   = 1.0
    DEFAULT_INERTIA_LAMBDA = INERTIA_LAMBDA_GAUSSIAN    # 0.15
    DEFAULT_RAG_ENABLED    = True

    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        super().__init__(df, **kwargs)
        logger.info("GaussianTradeEnv (Arm A) ready — Sharpe / RAG ON / Inertia HIGH")


class FatTailTradeEnv(TradeEnvV4):
    """
    Arm B — Sortino optimisation + RAG ON + LOW inertia lambda.
    Trained to accept upward volatility but brutally guard downside.
    Can rotate more freely than Gaussian.
    """
    DEFAULT_REWARD_SCHEMA  = REWARD_SORTINO
    DEFAULT_SOFTMAX_TEMP   = 0.8    # Slightly more concentrated bets
    DEFAULT_INERTIA_LAMBDA = INERTIA_LAMBDA_FATTAIL     # 0.05
    DEFAULT_RAG_ENABLED    = True

    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        super().__init__(df, **kwargs)
        logger.info("FatTailTradeEnv (Arm B) ready — Sortino / RAG ON / Inertia LOW")


class GaussianNoRAGTradeEnv(TradeEnvV4):
    """
    Arm C — Sharpe optimisation + RAG OFF (ablation control).
    Identical physics to Arm A but observes ONLY 18 technical features.
    Delta vs Arm A isolates the P&L contribution of the RAG pipeline.
    """
    DEFAULT_REWARD_SCHEMA  = REWARD_SHARPE
    DEFAULT_SOFTMAX_TEMP   = 1.0
    DEFAULT_INERTIA_LAMBDA = INERTIA_LAMBDA_GAUSSIAN
    DEFAULT_RAG_ENABLED    = False

    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        kwargs.setdefault("rag_enabled", False)
        super().__init__(df, **kwargs)
        logger.info("GaussianNoRAGTradeEnv (Arm C) ready — Sharpe / RAG OFF / Inertia HIGH")


class FatTailNoRAGTradeEnv(TradeEnvV4):
    """
    Arm D — Sortino optimisation + RAG OFF (ablation control).
    Identical physics to Arm B but observes ONLY 18 technical features.
    Delta vs Arm B isolates the P&L contribution of the RAG pipeline.
    """
    DEFAULT_REWARD_SCHEMA  = REWARD_SORTINO
    DEFAULT_SOFTMAX_TEMP   = 0.8
    DEFAULT_INERTIA_LAMBDA = INERTIA_LAMBDA_FATTAIL
    DEFAULT_RAG_ENABLED    = False

    def __init__(self, df: pd.DataFrame, **kwargs) -> None:
        kwargs.setdefault("rag_enabled", False)
        super().__init__(df, **kwargs)
        logger.info("FatTailNoRAGTradeEnv (Arm D) ready — Sortino / RAG OFF / Inertia LOW")


# ---------------------------------------------------------------------------
# FACTORY FUNCTIONS  (pass to SB3's make_vec_env)
# ---------------------------------------------------------------------------

def make_gaussian_env(df: pd.DataFrame, **kwargs):
    """Arm A factory — use with SB3 make_vec_env()."""
    def _init():
        return GaussianTradeEnv(df, **kwargs)
    return _init


def make_fat_tail_env(df: pd.DataFrame, **kwargs):
    """Arm B factory."""
    def _init():
        return FatTailTradeEnv(df, **kwargs)
    return _init


def make_gaussian_no_rag_env(df: pd.DataFrame, **kwargs):
    """Arm C factory."""
    def _init():
        return GaussianNoRAGTradeEnv(df, **kwargs)
    return _init


def make_fat_tail_no_rag_env(df: pd.DataFrame, **kwargs):
    """Arm D factory."""
    def _init():
        return FatTailNoRAGTradeEnv(df, **kwargs)
    return _init


# ---------------------------------------------------------------------------
# GYM REGISTRY
# ---------------------------------------------------------------------------
_ENVS_TO_REGISTER = [
    ("GaussianTradeEnv-v4",       "trading_env4:GaussianTradeEnv"),
    ("FatTailTradeEnv-v4",        "trading_env4:FatTailTradeEnv"),
    ("GaussianNoRAGTradeEnv-v4",  "trading_env4:GaussianNoRAGTradeEnv"),
    ("FatTailNoRAGTradeEnv-v4",   "trading_env4:FatTailNoRAGTradeEnv"),
]

for _env_id, _entry_point in _ENVS_TO_REGISTER:
    try:
        gym.register(id=_env_id, entry_point=_entry_point)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# ABLATION RESULTS PRINTER  (call after training all 4 arms)
# ---------------------------------------------------------------------------

def print_ablation_table(
    results: Dict[str, Dict[str, float]],
    benchmark: Optional[Dict[str, float]] = None,
) -> None:
    """
    Pretty-print the 4-arm ablation results table.

    Args:
        results   : {"arm_a": metrics_dict, "arm_b": ..., "arm_c": ..., "arm_d": ...}
        benchmark : optional S&P 500 metrics dict for baseline comparison

    Example usage:
        results = {
            "Gaussian (RAG)":    gaussian_env.get_episode_metrics(),
            "FatTail (RAG)":     fat_tail_env.get_episode_metrics(),
            "Gaussian (no RAG)": gaussian_no_rag_env.get_episode_metrics(),
            "FatTail (no RAG)":  fat_tail_no_rag_env.get_episode_metrics(),
        }
        print_ablation_table(results, benchmark={"total_return": 1.03, ...})
    """
    header = f"{'Metric':<24}"
    for name in results:
        header += f"  {name:>20}"
    if benchmark:
        header += f"  {'S&P 500 (SPY)':>20}"

    bar = "=" * len(header)
    print(f"\n{bar}")
    print("  ABLATION STUDY — V4 RESULTS")
    print(bar)
    print(f"  {header}")
    print(f"  {'-'*len(header)}")

    rows = [
        ("Final PV ($)",       "final_portfolio_value", "${:>,.2f}"),
        ("Total Return (%)",   "total_return",          "{:>+.2%}"),
        ("Ann. Return (%)",    "annualised_return",      "{:>+.2%}"),
        ("Sharpe Ratio",       "sharpe_ratio",           "{:>+.4f}"),
        ("Sortino Ratio",      "sortino_ratio",          "{:>+.4f}"),
        ("Max Drawdown (%)",   "max_drawdown",           "{:>.2%}"),
        ("Avg Turnover",       "avg_turnover",           "{:>.4f}"),
        ("Transactions",       "transaction_count",      "{:>,.0f}"),
    ]

    for label, key, fmt in rows:
        row = f"  {label:<24}"
        for m in results.values():
            val = m.get(key, float("nan"))
            try:
                row += f"  {fmt.format(val):>20}"
            except Exception:
                row += f"  {'N/A':>20}"
        if benchmark:
            val = benchmark.get(key, float("nan"))
            try:
                row += f"  {fmt.format(val):>20}"
            except Exception:
                row += f"  {'N/A':>20}"
        print(row)

    print(bar)

    # RAG Alpha decomposition
    print("\n  RAG ALPHA DECOMPOSITION:")
    for schema, rag_key, no_rag_key in [
        ("Sharpe",  "Gaussian (RAG)", "Gaussian (no RAG)"),
        ("Sortino", "FatTail (RAG)",  "FatTail (no RAG)"),
    ]:
        if rag_key in results and no_rag_key in results:
            r_rag    = results[rag_key].get("total_return",  0.0)
            r_no_rag = results[no_rag_key].get("total_return", 0.0)
            alpha    = r_rag - r_no_rag
            verdict  = "POSITIVE ALPHA ✓" if alpha > 0 else "NO ALPHA ✗"
            print(
                f"    {schema:<8} RAG Alpha = {alpha:>+.2%}   "
                f"({rag_key} vs {no_rag_key})   {verdict}"
            )
    print(f"{bar}\n")


# ---------------------------------------------------------------------------
# SMOKE TEST
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("=" * 64)
    logger.info("  trading_env4.py  —  SMOKE TEST")
    logger.info("=" * 64)

    np.random.seed(42)
    n_days  = 600
    dates   = pd.date_range("2010-01-01", periods=n_days, freq="B")
    records = []

    for date in dates:
        for ticker in TICKERS:
            row: Dict[str, Any] = {"Date": date, "Ticker": ticker}

            base_price = 100.0 * np.exp(
                np.random.normal(0, 0.02) * np.random.randint(1, 50)
            )
            for col in TECHNICAL_COLS:
                if col in ["Open", "High", "Low", "close"]:
                    row[col] = base_price * float(np.random.normal(1, 0.01))
                elif col == "Volume":
                    row[col] = float(np.random.randint(10_000, 5_000_000))
                else:
                    row[col] = float(np.random.randn())
            # RAG embeddings: non-zero to test masking
            for col in RAG_COLS:
                row[col] = float(np.random.randn() * 0.1)

            records.append(row)

    synthetic_df = pd.DataFrame(records)
    synthetic_df = synthetic_df.set_index(["Date", "Ticker"]).sort_index()

    ENV_CLASSES = [
        (GaussianTradeEnv,      "GaussianTradeEnv      (Arm A)"),
        (FatTailTradeEnv,       "FatTailTradeEnv       (Arm B)"),
        (GaussianNoRAGTradeEnv, "GaussianNoRAGTradeEnv (Arm C)"),
        (FatTailNoRAGTradeEnv,  "FatTailNoRAGTradeEnv  (Arm D)"),
    ]

    all_metrics: Dict[str, Dict[str, float]] = {}

    for EnvClass, label in ENV_CLASSES:
        logger.info(f"\nTesting {label} …")
        env = EnvClass(synthetic_df, verbose=False)

        try:
            from gymnasium.utils.env_checker import check_env
            check_env(env, warn=True)
            logger.info(f"  ✓  gymnasium check_env passed")
        except Exception as exc:
            logger.warning(f"  ✗  check_env: {exc}")

        obs, info = env.reset(seed=0)
        logger.info(
            f"  Reset OK  |  "
            f"holdings={obs['holdings'].shape}  "
            f"context={obs['context'].shape}  "
            f"ticker={obs['ticker'].shape}  "
            f"RAG={'ON' if info['rag_enabled'] else 'OFF'}"
        )

        # Verify RAG masking actually works for ablation arms
        if not info["rag_enabled"]:
            rag_slice = obs["ticker"][:, _RAG_START_IDX:_RAG_END_IDX]
            assert np.all(rag_slice == 0.0), "RAG masking FAILED — non-zero RAG embeddings in no-RAG arm!"
            logger.info("  ✓  RAG masking verified — embedding slice is all-zero")

        total_reward = 0.0
        for _ in range(min(250, env.max_steps)):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        metrics = env.get_episode_metrics()
        all_metrics[label.split("(")[0].strip()] = metrics

        logger.info(
            f"  Steps      : {metrics.get('n_steps', 0)}\n"
            f"  Total rew  : {total_reward:.4f}\n"
            f"  Sharpe     : {metrics.get('sharpe_ratio', 0):.4f}\n"
            f"  Sortino    : {metrics.get('sortino_ratio', 0):.4f}\n"
            f"  Max DD     : {metrics.get('max_drawdown', 0):.2%}\n"
            f"  Turnover   : {metrics.get('avg_turnover', 0):.4f}\n"
            f"  Final PV   : ${metrics.get('final_portfolio_value', 0):,.2f}"
        )
        env.close()

    # Print a mini ablation table from smoke test
    logger.info("\nAblation table (smoke test — random agent, not meaningful):")
    print_ablation_table(all_metrics)

    logger.info("Smoke test complete. ✓")
    sys.exit(0)