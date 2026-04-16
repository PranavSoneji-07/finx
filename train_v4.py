"""
train_v4.py  —  Production-Grade PPO Training Harness for TradingEnv V4
=========================================================================

ABLATION ARMS
─────────────
  Arm A  ·  Gaussian   + RAG ON   ·  GaussianTradeEnv
  Arm B  ·  FatTail    + RAG ON   ·  FatTailTradeEnv
  Arm C  ·  Gaussian   + RAG OFF  ·  GaussianNoRAGTradeEnv
  Arm D  ·  FatTail    + RAG OFF  ·  FatTailNoRAGTradeEnv

HARDWARE TARGET
───────────────
  MSI 8-core  →  2 SubprocVecEnv workers per agent  →  4 agents in parallel
  Total CPU saturation: 8 cores / 8 logical processes

CHECKPOINT RESUME
─────────────────
  Each agent saves a .zip checkpoint every CHECKPOINT_FREQ steps.
  On re-launch, train_v4.py detects the latest checkpoint per agent
  and resumes from that timestep automatically — no data is lost.

TENSORBOARD
───────────
  tensorboard --logdir ./logs/V4

USAGE
─────
  # Full run (all 4 arms, 10M steps each):
  python train_v4.py

  # Single arm (useful for debug):
  python train_v4.py --arm gaussian_rag

  # Override total steps:
  python train_v4.py --total-steps 2000000

  # Dry-run smoke test (50k steps):
  python train_v4.py --smoke-test
=========================================================================
"""

# ── stdlib ─────────────────────────────────────────────────────────────────────
import os
import sys
import json
import time
import glob
import shutil
import signal
import logging
import argparse
import traceback
import multiprocessing as mp
from pathlib import Path
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

# ── third-party ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.monitor import Monitor

# ── project ────────────────────────────────────────────────────────────────────
# trading_env4.py must live in the same directory (or on PYTHONPATH)
from trading_env4 import (
    GaussianTradeEnv,
    FatTailTradeEnv,
    GaussianNoRAGTradeEnv,
    FatTailNoRAGTradeEnv,
)

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TrainV4")


# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

TOTAL_TIMESTEPS: int    = 10_000_000   # Per agent
N_ENVS_PER_AGENT: int  = 8            # SubprocVecEnv workers per agent (2x4=8 cores)
EVAL_FREQ: int          = 10_000       # Steps between EvalCallback runs
CHECKPOINT_FREQ: int    = 250_000      # Steps between rolling checkpoints
N_EVAL_EPISODES: int    = 5            # EvalCallback episodes per evaluation

# ── PPO Hyperparameters (exactly as specified) ─────────────────────────────────
PPO_PARAMS: Dict = dict(
    learning_rate   = 3e-4,
    n_steps         = 4096,    # Experiences gathered before each update
    batch_size      = 512,     # Stabilises gradient updates on 256x256x256 net
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,    # Entropy bonus — keeps exploration alive early on
    verbose         = 0,       # Silent: prevents terminal lag on long runs
    policy_kwargs   = dict(
        net_arch = dict(
            pi = [256, 256, 256],
            vf = [256, 256, 256],
        )
    ),
)

# ── Data Paths ─────────────────────────────────────────────────────────────────
DATA_TRAIN: str = "multimodal_gaussian_train.parquet"
DATA_VAL:   str = "multimodal_gaussian_val.parquet"

# ── Directory Templates ────────────────────────────────────────────────────────
#   All artefacts land under ./models/V4/<arm_name>/ and ./logs/V4/<arm_name>/
MODEL_ROOT: str = "./models/V4"
LOG_ROOT:   str = "./logs/V4"

# ── Ablation Arm Registry ──────────────────────────────────────────────────────
#   Each entry: (arm_key, human_label, env_class, seed)
ABLATION_ARMS: List[Tuple[str, str, type, int]] = [
    ("gaussian_rag",    "Arm A · Gaussian   + RAG ON",  GaussianTradeEnv,      42),
    ("fattail_rag",     "Arm B · FatTail    + RAG ON",  FatTailTradeEnv,       43),
    ("gaussian_no_rag", "Arm C · Gaussian   + RAG OFF", GaussianNoRAGTradeEnv, 44),
    ("fattail_no_rag",  "Arm D · FatTail    + RAG OFF", FatTailNoRAGTradeEnv,  45),
]


# ═══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT RESUME UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _checkpoint_dir(arm_key: str) -> Path:
    """Returns the checkpoint directory for a given arm."""
    return Path(MODEL_ROOT) / arm_key / "checkpoints"


def _meta_path(arm_key: str) -> Path:
    """Returns the path to the JSON training-state metadata file."""
    return Path(MODEL_ROOT) / arm_key / "train_state.json"


def save_train_state(arm_key: str, timesteps_done: int, run_id: str) -> None:
    """Persists completed timestep count so a crashed run can be resumed."""
    meta = {
        "arm_key":        arm_key,
        "timesteps_done": timesteps_done,
        "run_id":         run_id,
        "saved_at":       datetime.utcnow().isoformat(),
    }
    path = _meta_path(arm_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"[{arm_key}] State saved: {timesteps_done:,} steps completed.")


def load_train_state(arm_key: str) -> Optional[Dict]:
    """Loads persisted training state. Returns None if no state exists."""
    path = _meta_path(arm_key)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def find_latest_checkpoint(arm_key: str) -> Optional[Path]:
    """
    Scans the checkpoint directory and returns the .zip file with the
    highest step count in its name, or None if no checkpoint exists.
    """
    ckpt_dir = _checkpoint_dir(arm_key)
    if not ckpt_dir.exists():
        return None
    # SB3 CheckpointCallback names files: rl_model_{n_steps}_steps.zip
    zips = sorted(
        ckpt_dir.glob("rl_model_*_steps.zip"),
        key=lambda p: int(p.stem.split("_")[2]),  # Extract step count
    )
    return zips[-1] if zips else None


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def make_env_fn(
    env_class: type,
    df: pd.DataFrame,
    seed: int,
    log_dir: Optional[str] = None,
    rank: int = 0,
) -> Callable:
    """
    Returns a thunk (zero-arg callable) that constructs one env instance.
    Wrapped in Monitor for SB3 episode stats collection.
    SB3's SubprocVecEnv calls this in a child process — df is serialised
    via pickle (fine for a shared-memory read-only DataFrame).
    """
    def _init() -> Monitor:
        set_random_seed(seed + rank)
        env = env_class(df, verbose=False)
        monitor_path = os.path.join(log_dir, f"rank_{rank}") if log_dir else None
        return Monitor(env, filename=monitor_path)

    return _init


def build_vec_env(
    env_class: type,
    df: pd.DataFrame,
    seed: int,
    n_envs: int,
    log_dir: Optional[str] = None,
) -> VecMonitor:
    """
    Builds a SubprocVecEnv of n_envs parallel copies of env_class,
    wrapped in VecMonitor for episode-level TensorBoard stats.
    """
    fns = [
        make_env_fn(env_class, df, seed, log_dir=log_dir, rank=i)
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(fns, start_method="spawn")
    return VecMonitor(vec_env)


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

class TrainingProgressCallback(BaseCallback):
    """
    Logs progress to console at regular intervals.
    Shows steps, elapsed time, estimated time remaining, and mean reward.
    """

    def __init__(
        self,
        arm_key: str,
        total_timesteps: int,
        log_interval_steps: int = 50_000,
    ):
        super().__init__(verbose=0)
        self.arm_key            = arm_key
        self.total_timesteps    = total_timesteps
        self.log_interval_steps = log_interval_steps
        self._last_log_step     = 0
        self._start_time        = None

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        logger.info(
            f"[{self.arm_key}] ▶  Training started  "
            f"| target={self.total_timesteps:,} steps"
        )

    def _on_step(self) -> bool:
        n = self.num_timesteps
        if n - self._last_log_step >= self.log_interval_steps:
            self._last_log_step = n
            elapsed   = time.time() - self._start_time
            pct       = n / self.total_timesteps
            remaining = (elapsed / max(pct, 1e-9)) * (1.0 - pct)
            eta_str   = str(timedelta(seconds=int(remaining)))
            fps       = n / max(elapsed, 1.0)

            # Collect mean episode reward from Monitor buffer if available
            ep_rew_mean = "N/A"
            if len(self.model.ep_info_buffer) > 0:
                ep_rew_mean = f"{np.mean([e['r'] for e in self.model.ep_info_buffer]):.4f}"

            logger.info(
                f"[{self.arm_key}]  {pct*100:5.1f}%  "
                f"steps={n:>10,}  "
                f"fps={fps:>6.0f}  "
                f"ep_rew={ep_rew_mean}  "
                f"ETA={eta_str}"
            )
        return True

    def _on_training_end(self) -> None:
        elapsed = time.time() - self._start_time
        logger.info(
            f"[{self.arm_key}] ■  Training finished  "
            f"| elapsed={str(timedelta(seconds=int(elapsed)))}"
        )


class MetaStateSaveCallback(BaseCallback):
    """
    Saves the JSON train_state.json after every checkpoint so that
    crash recovery knows exactly how many steps were completed.
    Fires on the same cadence as CheckpointCallback.
    """

    def __init__(self, arm_key: str, run_id: str, save_freq: int):
        super().__init__(verbose=0)
        self.arm_key   = arm_key
        self.run_id    = run_id
        self.save_freq = save_freq
        self._last_save = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_save >= self.save_freq:
            self._last_save = self.num_timesteps
            save_train_state(self.arm_key, self.num_timesteps, self.run_id)
        return True

    def _on_training_end(self) -> None:
        # Final state save at true completion
        save_train_state(self.arm_key, self.num_timesteps, self.run_id)


# ═══════════════════════════════════════════════════════════════════════════════
# CORE TRAINING FUNCTION  (runs in its own subprocess)
# ═══════════════════════════════════════════════════════════════════════════════

def train_agent(
    arm_key:        str,
    label:          str,
    env_class:      type,
    seed:           int,
    total_steps:    int,
    train_df:       pd.DataFrame,
    val_df:         pd.DataFrame,
    n_envs:         int = N_ENVS_PER_AGENT,
) -> None:
    """
    Full training loop for one ablation arm. Designed to run inside a
    dedicated subprocess so 4 arms evolve in parallel on separate cores.

    Crash recovery:
        - Detects latest .zip checkpoint via find_latest_checkpoint()
        - Reads train_state.json to know steps already completed
        - Calls model.learn(reset_num_timesteps=False) to continue counting
    """

    # ── 0. Directory setup ───────────────────────────────────────────────────
    model_dir  = Path(MODEL_ROOT) / arm_key
    log_dir    = Path(LOG_ROOT)   / arm_key
    ckpt_dir   = _checkpoint_dir(arm_key)
    tb_log_dir = str(Path(LOG_ROOT))   # TensorBoard root — SB3 adds arm_key subdir

    for d in [model_dir, log_dir, ckpt_dir]:
        d.mkdir(parents=True, exist_ok=True)

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    # ── 1. Banner ────────────────────────────────────────────────────────────
    sep = "═" * 70
    logger.info(
        f"\n{sep}\n"
        f"  AGENT  : {label}\n"
        f"  Key    : {arm_key}\n"
        f"  Target : {total_steps:,} steps  |  {n_envs} parallel envs\n"
        f"  Seed   : {seed}\n"
        f"  RunID  : {run_id}\n"
        f"{sep}"
    )

    # ── 2. Build training VecEnv ──────────────────────────────────────────────
    logger.info(f"[{arm_key}] Building training VecEnv ({n_envs} workers)…")
    train_env = build_vec_env(
        env_class, train_df, seed=seed, n_envs=n_envs,
        log_dir=str(log_dir / "monitor"),
    )

    # ── 3. Build evaluation VecEnv (single env, deterministic) ───────────────
    logger.info(f"[{arm_key}] Building evaluation VecEnv (1 worker)…")
    eval_env = build_vec_env(
        env_class, val_df, seed=seed + 1000, n_envs=1,
        log_dir=str(log_dir / "eval_monitor"),
    )

    # ── 4. Checkpoint resume detection ───────────────────────────────────────
    latest_ckpt   = find_latest_checkpoint(arm_key)
    train_state   = load_train_state(arm_key)
    steps_done    = 0
    reset_counter = True   # SB3 flag: False = continue counting from checkpoint

    if latest_ckpt is not None and train_state is not None:
        steps_done = int(train_state.get("timesteps_done", 0))
        steps_remaining = total_steps - steps_done

        if steps_remaining <= 0:
            logger.info(
                f"[{arm_key}] ✓ Already completed {steps_done:,} / {total_steps:,} steps. "
                f"Skipping."
            )
            train_env.close()
            eval_env.close()
            return

        logger.info(
            f"[{arm_key}] ↩  RESUMING from checkpoint:\n"
            f"           File      : {latest_ckpt}\n"
            f"           Completed : {steps_done:,} / {total_steps:,} steps\n"
            f"           Remaining : {steps_remaining:,} steps"
        )
        model = PPO.load(
            str(latest_ckpt),
            env=train_env,
            tensorboard_log=tb_log_dir,
            **{k: v for k, v in PPO_PARAMS.items()
               if k not in ("policy_kwargs",)},  # arch already baked into saved model
        )
        reset_counter = False

    else:
        # Fresh start
        logger.info(f"[{arm_key}] ✦  No checkpoint found — starting fresh.")
        model = PPO(
            policy          = "MultiInputPolicy",
            env             = train_env,
            seed            = seed,
            tensorboard_log = tb_log_dir,
            **PPO_PARAMS,
        )
        steps_done    = 0
        reset_counter = True

    steps_remaining = total_steps - steps_done

    # ── 5. Callbacks ─────────────────────────────────────────────────────────

    # 5a. Rolling checkpoint — saves rl_model_{n}_steps.zip every N steps
    checkpoint_cb = CheckpointCallback(
        save_freq       = max(CHECKPOINT_FREQ // n_envs, 1),  # Per-env freq
        save_path       = str(ckpt_dir),
        name_prefix     = "rl_model",
        save_replay_buffer = False,
        save_vecnormalize  = False,
        verbose         = 0,
    )

    # 5b. EvalCallback — evaluates on val_df, auto-saves best_model.zip
    eval_cb = EvalCallback(
        eval_env             = eval_env,
        best_model_save_path = str(model_dir),          # → best_model.zip
        log_path             = str(log_dir / "eval"),
        eval_freq            = max(EVAL_FREQ // n_envs, 1),
        n_eval_episodes      = N_EVAL_EPISODES,
        deterministic        = True,
        render               = False,
        verbose              = 0,
    )

    # 5c. Progress logger
    progress_cb = TrainingProgressCallback(
        arm_key         = arm_key,
        total_timesteps = total_steps,
        log_interval_steps = 50_000,
    )

    # 5d. Meta-state saver (crash-safe JSON)
    meta_save_cb = MetaStateSaveCallback(
        arm_key   = arm_key,
        run_id    = run_id,
        save_freq = CHECKPOINT_FREQ,
    )

    all_callbacks = CallbackList([
        checkpoint_cb,
        eval_cb,
        progress_cb,
        meta_save_cb,
    ])

    # ── 6. Learn ─────────────────────────────────────────────────────────────
    try:
        logger.info(
            f"[{arm_key}] model.learn() → {steps_remaining:,} steps  "
            f"(reset_num_timesteps={reset_counter})"
        )
        model.learn(
            total_timesteps      = steps_remaining,
            callback             = all_callbacks,
            reset_num_timesteps  = reset_counter,
            tb_log_name          = arm_key,
            progress_bar         = False,   # Avoid multiprocess tqdm conflicts
        )
    except KeyboardInterrupt:
        logger.warning(f"[{arm_key}] KeyboardInterrupt caught — saving emergency checkpoint.")
    except Exception as exc:
        logger.error(f"[{arm_key}] Training crashed: {exc}")
        traceback.print_exc()
    finally:
        # ── 7. Always persist the final model ────────────────────────────────
        final_path = str(model_dir / "final_model")
        model.save(final_path)
        save_train_state(arm_key, int(model.num_timesteps) + steps_done, run_id)
        logger.info(
            f"[{arm_key}] ✓  Final model saved → {final_path}.zip  "
            f"({int(model.num_timesteps) + steps_done:,} total steps)"
        )
        train_env.close()
        eval_env.close()


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(train_path: str, val_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads train and validation Parquet files.
    Expects MultiIndex (Date, Ticker) exactly as produced by trading_env4.py.
    """
    logger.info(f"Loading training data  : {train_path}")
    train_df = pd.read_parquet(train_path)

    logger.info(f"Loading validation data: {val_path}")
    val_df   = pd.read_parquet(val_path)

    for name, df in [("train", train_df), ("val", val_df)]:
        if not isinstance(df.index, pd.MultiIndex):
            # Try to set index if columns named Date / Ticker exist
            if {"Date", "Ticker"}.issubset(df.columns):
                df = df.set_index(["Date", "Ticker"]).sort_index()
            else:
                raise ValueError(
                    f"{name} DataFrame must have a (Date, Ticker) MultiIndex "
                    f"or 'Date' and 'Ticker' columns."
                )
        logger.info(
            f"  {name:5s}: {len(df):,} rows  |  "
            f"dates={df.index.get_level_values('Date').nunique()}  |  "
            f"tickers={df.index.get_level_values('Ticker').nunique()}"
        )

    return train_df, val_df


# ═══════════════════════════════════════════════════════════════════════════════
# SUBPROCESS WORKER  (one per ablation arm)
# ═══════════════════════════════════════════════════════════════════════════════

def _worker(
    arm_key:     str,
    label:       str,
    env_class:   type,
    seed:        int,
    total_steps: int,
    train_df:    pd.DataFrame,
    val_df:      pd.DataFrame,
) -> None:
    """
    Thin wrapper so train_agent() runs in its own process.
    Catches and logs any top-level exception so the other arms keep running.
    """
    try:
        train_agent(
            arm_key     = arm_key,
            label       = label,
            env_class   = env_class,
            seed        = seed,
            total_steps = total_steps,
            train_df    = train_df,
            val_df      = val_df,
        )
    except Exception as exc:
        logger.error(
            f"[{arm_key}] Subprocess crashed with unhandled exception:\n"
            f"{traceback.format_exc()}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def print_banner(arms: List[Tuple], total_steps: int) -> None:
    sep = "═" * 70
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n{sep}")
    print(f"  train_v4.py  —  V4 Ablation Study")
    print(f"  {now}")
    print(sep)
    print(f"  {'Agent':<36}  {'Steps':>12}  {'Seed':>6}")
    print(f"  {'─'*36}  {'─'*12}  {'─'*6}")
    for arm_key, label, _, seed in arms:
        print(f"  {label:<36}  {total_steps:>12,}  {seed:>6}")
    print(sep)
    print(f"\n  TensorBoard:  tensorboard --logdir {LOG_ROOT}")
    print(f"  Models:       {MODEL_ROOT}/<arm>/best_model.zip")
    print(f"  Checkpoints:  {MODEL_ROOT}/<arm>/checkpoints/\n")
    print(sep + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="train_v4.py — V4 Ablation Study Training Harness"
    )
    parser.add_argument(
        "--arm",
        choices=[a[0] for a in ABLATION_ARMS] + ["all"],
        default="all",
        help="Which ablation arm to train (default: all)",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help=f"Total timesteps per agent (default: {TOTAL_TIMESTEPS:,})",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Quick smoke-test run: 50k steps, sequential (no multiprocessing)",
    )
    parser.add_argument(
        "--train-data",
        default=DATA_TRAIN,
        help=f"Path to training Parquet (default: {DATA_TRAIN})",
    )
    parser.add_argument(
        "--val-data",
        default=DATA_VAL,
        help=f"Path to validation Parquet (default: {DATA_VAL})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Select arms ──────────────────────────────────────────────────────────
    if args.arm == "all":
        arms_to_run = ABLATION_ARMS
    else:
        arms_to_run = [a for a in ABLATION_ARMS if a[0] == args.arm]

    total_steps = 50_000 if args.smoke_test else args.total_steps

    if args.smoke_test:
        logger.info("🔥 SMOKE TEST MODE — 50k steps, sequential, no multiprocessing.")

    # ── Load data (once, shared across all arms) ──────────────────────────────
    train_df, val_df = load_data(args.train_data, args.val_data)

    print_banner(arms_to_run, total_steps)

    # ── Launch ────────────────────────────────────────────────────────────────
    if args.smoke_test or len(arms_to_run) == 1:
        # Sequential mode: easier to debug, smoke tests, single-arm runs
        for arm_key, label, env_class, seed in arms_to_run:
            train_agent(
                arm_key     = arm_key,
                label       = label,
                env_class   = env_class,
                seed        = seed,
                total_steps = total_steps,
                train_df    = train_df,
                val_df      = val_df,
            )
    else:
        # ── Parallel mode: one subprocess per arm ─────────────────────────────
        # Using "spawn" start method for clean process isolation.
        # Each child process gets its own copy of train_df / val_df
        # (pickled once at launch — acceptable for DataFrames of this size).
        ctx = mp.get_context("spawn")
        processes: List[mp.Process] = []

        for arm_key, label, env_class, seed in arms_to_run:
            p = ctx.Process(
                target = _worker,
                args   = (arm_key, label, env_class, seed, total_steps, train_df, val_df),
                name   = arm_key,
                daemon = False,  # Non-daemon: we want clean shutdown on SIGINT
            )
            p.start()
            logger.info(f"Launched subprocess PID={p.pid}  arm={arm_key}")
            processes.append(p)

        # ── Graceful SIGINT handler ───────────────────────────────────────────
        def _sigint_handler(sig, frame):
            logger.warning("\nSIGINT received — sending SIGTERM to all agents…")
            for p in processes:
                if p.is_alive():
                    p.terminate()
            logger.warning("All agents signalled. Waiting for clean shutdown…")

        signal.signal(signal.SIGINT, _sigint_handler)

        # ── Wait for all arms to finish ───────────────────────────────────────
        t_start = time.time()
        while any(p.is_alive() for p in processes):
            time.sleep(10)
            alive = [p.name for p in processes if p.is_alive()]
            if alive:
                elapsed = timedelta(seconds=int(time.time() - t_start))
                logger.info(f"Still running ({elapsed} elapsed): {', '.join(alive)}")

        # ── Exit codes ────────────────────────────────────────────────────────
        sep = "═" * 70
        print(f"\n{sep}")
        print("  TRAINING COMPLETE — EXIT CODES")
        print(sep)
        all_ok = True
        for p in processes:
            status = "✓ OK" if p.exitcode == 0 else f"✗ FAILED (exit {p.exitcode})"
            print(f"  {p.name:<26}  {status}")
            if p.exitcode != 0:
                all_ok = False
        print(sep)
        print(f"\n  TensorBoard:  tensorboard --logdir {LOG_ROOT}\n")

        sys.exit(0 if all_ok else 1)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Required for multiprocessing on macOS / Windows
    mp.freeze_support()
    main()