# FinX — Multimodal RL Portfolio Optimization & Financial News RAG

**FinX** is a quantitative trading research platform and quad-arm ablation framework that combines **26 years of equity market technicals** with **zero-lookahead Retrieval-Augmented Generation (RAG) financial news embeddings** to train and evaluate Proximal Policy Optimization (PPO) portfolio allocation agents.

---

## Key Highlights

- **Zero-Lookahead News RAG (`rag_v3.py`, `generate_sentiment_csvs.py`)**: Indexes historical news articles (`merged.csv`) into ChromaDB (`all-MiniLM-L6-v2`) and enforces a strict trailing 30-day retrieval filter (`doc_date <= target_date` and `(target_dt - doc_dt).days <= 30`) before encoding sentiment with `ProsusAI/finbert`.
- **Dual Information Regimes**:
  - **Gaussian Signal**: Broad market & macroeconomic sentiment (`"stock market economy finance news"`, `top_k=15`).
  - **Power Law (Fat-Tail) Signal**: Tail-risk, crash, and anomaly detection (`"financial risk crash anomaly"`, `top_k=20`).
- **Multimodal Feature Pipeline (`build_datasets.py`, `build_dataset.py`)**: Compresses 768-dimensional macro and ticker FinBERT `[CLS]` embeddings down to 64 dimensions each via PCA, applies day-over-day delta encoding, and merges them with 18 OHLCV & technical features (146 features per asset across 8 assets).
- **V4 Trading Environment (`trading_env4.py`)**: Gymnasium environment featuring continuous quadratic turnover inertia penalties, quadratic drawdown velocity penalties, recurring drawdown taxes, and 10 bps transaction cost + 5 bps slippage modeling.
- **Quad-Core Ablation Study (`train_v4.py`)**: Trains 4 parallel PPO agents (`MultiInputPolicy` with `[256, 256, 256]` actor/critic MLPs) across Sharpe vs. Sortino objectives with RAG enabled vs. masked.
- **Visualization & Telemetry (`stream_app.py`)**: Interactive Streamlit dashboard comparing out-of-sample (2022–2026) returns, Sharpe/Sortino ratios, max drawdown, turnover, and RAG alpha decomposition.

---

## Architecture

```mermaid
flowchart TD
    A["Historical News (merged.csv)"] --> B["ChromaDB Vector Index (all-MiniLM-L6-v2)"]
    B -- "Trailing 30-day Query (Zero Look-ahead)" --> C["ProsusAI/finbert 768d [CLS]"]
    C --> D["macro_gaussian.csv / ticker_gaussian.csv"]
    C --> E["macro_power.csv / ticker_power.csv"]
    D & E --> F["PCA (768d -> 64d) + Day-over-Day Delta (128d)"]
    G["Yahoo Finance OHLCV + 13 Technical Indicators"] --> H["Multimodal Parquet Datasets (146 features/ticker)"]
    F --> H
    H --> I["TradeEnvV4 (Gymnasium)"]
    I --> J["PPO Ablation Training (train_v4.py)"]
    J --> K["Inference & Sanity Checks"]
    K --> L["Streamlit Dashboard (stream_app.py)"]
```

---

## Asset Universe & Chronological Splits

- **Tickers (8 assets)**: `AAPL`, `MSFT`, `NVDA`, `TSLA`, `KO`, `JPM`, `XOM`, `SPY`
- **Chronological Regimes (`build_datasets.py`)**:
  - **Train** (`<= 2017-12-31`): GFC & post-crisis bull market
  - **Validation** (`2018-01-01` – `2021-12-31`): Volatility spikes & COVID-19 crash/recovery
  - **Test / Out-of-Sample** (`>= 2022-01-01` – `2026-04-10`): Inflation tightening & AI cycle

---

## Quad-Arm Ablation Setup (`trading_env4.py`)

| Arm | Environment Class | Model Key | Reward Objective | RAG Features | Inertia λ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm A** | `GaussianTradeEnv` | `gaussian_rag` | Rolling 60-day Sharpe | Enabled (128d) | `0.15` |
| **Arm B** | `FatTailTradeEnv` | `fattail_rag` | Rolling 60-day Sortino | Enabled (128d) | `0.05` |
| **Arm C** | `GaussianNoRAGTradeEnv` | `gaussian_no_rag` | Rolling 60-day Sharpe | Masked (`0.0`) | `0.15` |
| **Arm D** | `FatTailNoRAGTradeEnv` | `fattail_no_rag` | Rolling 60-day Sortino | Masked (`0.0`) | `0.05` |

### Out-of-Sample Results (2022–2026, from `stream_app.py`)

| Agent | Final Portfolio Value | Total Return | Sharpe Ratio | Sortino Ratio | Max Drawdown | Avg Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian (RAG)** | $213,820.63 | +113.82% | 0.7303 | 0.7138 | 25.20% | 0.0020 |
| **FatTail (RAG)** | $210,814.56 | +110.81% | 0.7163 | 0.7020 | 25.42% | 0.0104 |
| **FatTail (no RAG)** | $209,407.67 | +109.41% | 0.7104 | 0.6946 | 25.23% | 0.0147 |
| **Gaussian (no RAG)** | $205,646.85 | +105.65% | 0.6842 | 0.6682 | 25.30% | 0.0166 |

- **Gaussian RAG Alpha**: **+8.17%** total return over `Gaussian (no RAG)`
- **FatTail RAG Alpha**: **+1.41%** total return over `FatTail (no RAG)`

---

## Repository Structure

```text
finx/
├── rag_v3.py                    # ChromaDB + SentenceTransformer + FinBERT RAG engine (v1/v2 also retained)
├── trigger_indexing.py          # Indexes merged.csv into ./news_db2 ChromaDB store
├── generate_sentiment_csvs.py   # Generates macro/ticker Gaussian & Power Law 768d FinBERT CSVs
├── build_datasets.py            # Builds 2000-2026 train/val/test Parquet files (PCA + delta encoding)
├── build_dataset.py             # Builds 2022-2026 full_*.parquet inference datasets
├── main.py                      # Technical-only baseline dataset builder (with zero RAG placeholders)
├── trading_env4.py              # V4 Gymnasium environments (v1/v2/v3 also retained for reference)
├── train_v4.py                  # Multiprocess PPO training harness with checkpoint resume & TensorBoard
├── inference.py                 # Runs 2000-2026 inference across all 4 trained V4 models
├── inference_data.py            # Clean inference runner -> agent_weights_history.{csv,parquet}
├── create_agent.py              # Quick inference runner -> quick_weights.{csv,parquet}
├── frontend_data.py             # Fetches 2022-2026 OHLCV + SMA60/BBands + headlines -> frontend_master_data
├── frontend_final.py            # Merges frontend_master_data with quick_weights -> frontend_master_final
├── stitch_dashboard.py          # Merges market/news data with agent_weights_history -> dashboard_master_data.csv
├── split_data.py                # Splits dashboard_master_data.csv into price, portfolio, and weights CSVs
├── check_data.py                # Validates agent_weights_history.parquet structure, NaNs, and weights
├── check_inference_data.py      # Extended sanity checks for agent_weights_history.parquet
├── check_master.py              # Validates date alignment between price_data.csv and portfolio_data.csv
├── sanity_quick.py              # Validates quick_weights.parquet
├── stream_app.py                # Streamlit out-of-sample performance & ablation dashboard
└── frontend/                    # Next.js 16 + Tailwind + Recharts/Lightweight-Charts frontend workspace
```

---

## Setup & Installation

### 1. Python Environment

Create and activate a Python virtual environment (Python 3.10+ recommended), then install the dependencies used across the RAG, dataset, RL, and dashboard scripts:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install numpy pandas pandas-ta-classic yfinance scikit-learn scipy torch transformers sentence-transformers chromadb gymnasium stable-baselines3 tensorboard pyarrow streamlit plotly
```

### 2. Frontend Dependencies (Optional / `frontend/`)

```bash
cd frontend
npm install
```

---

## End-to-End Usage

### Step 1: Index News & Generate Sentiment Vectors

If starting from raw news data (`merged.csv`):

```bash
# 1. Build the ChromaDB vector store (./news_db2)
python trigger_indexing.py

# 2. Generate 768d FinBERT sentiment CSVs (macro_gaussian.csv, ticker_gaussian.csv, macro_power.csv, ticker_power.csv)
# Use --dry-run for a quick 2-day sanity check
python generate_sentiment_csvs.py --dry-run
python generate_sentiment_csvs.py
```

### Step 2: Build Multimodal Parquet Datasets

```bash
# Build 2000-2026 train/val/test Parquet splits (tech_only_*, multimodal_gaussian_*, multimodal_power_*)
python build_datasets.py

# Or build 2022-2026 full datasets for out-of-sample inference (full_tech_only.parquet, full_multimodal_*.parquet)
python build_dataset.py
```

### Step 3: Train the V4 PPO Agents

`train_v4.py` trains all 4 arms in parallel by default (`10,000,000` steps per arm) with automatic checkpoint recovery under `./models/V4/<arm>/checkpoints/`.

```bash
# Quick 50k-step smoke test (sequential)
python train_v4.py --smoke-test

# Train a single arm
python train_v4.py --arm gaussian_rag --total-steps 2000000

# Full 4-arm parallel training
python train_v4.py
```

Monitor training progress with TensorBoard:

```bash
tensorboard --logdir ./logs/V4
```

### Step 4: Run Inference & Verify Outputs

```bash
# Generate agent_weights_history.csv and agent_weights_history.parquet
python inference_data.py

# Verify weights sum to 1, no NaNs, and dynamic portfolio evolution
python check_inference_data.py
```

To assemble dashboard datasets (`dashboard_master_data.csv`, `price_data.csv`, `portfolio_data.csv`, `weights_data.csv`):

```bash
python frontend_data.py
python stitch_dashboard.py
python split_data.py
python check_master.py
```

### Step 5: Launch the Streamlit Dashboard

```bash
streamlit run stream_app.py
```
