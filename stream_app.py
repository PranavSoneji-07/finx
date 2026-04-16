import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# --- PAGE CONFIG ---
st.set_page_config(page_title="V4 Quant Engine", layout="wide", initial_sidebar_state="expanded")

# --- DATA (Hardcoded from your inference.py run for instant rendering) ---
# In the future, you can have Streamlit run inference.py on the fly or read a CSV
results_data = {
    "Agent": ["Gaussian (RAG)", "FatTail (RAG)", "Gaussian (no RAG)", "FatTail (no RAG)"],
    "Final PV ($)": [213820.63, 210814.56, 205646.85, 209407.67],
    "Total Return (%)": [113.82, 110.81, 105.65, 109.41],
    "Sharpe Ratio": [0.7303, 0.7163, 0.6842, 0.7104],
    "Sortino Ratio": [0.7138, 0.7020, 0.6682, 0.6946],
    "Max Drawdown (%)": [25.20, 25.42, 25.30, 25.23],
    "Avg Turnover": [0.0020, 0.0104, 0.0166, 0.0147]
}
df_results = pd.DataFrame(results_data)

# --- SIDEBAR ---
st.sidebar.title("⚡ V4 Engine")
st.sidebar.markdown("Multimodal RL Portfolio Optimization")
selected_agent = st.sidebar.selectbox("Select Agent Profile", df_results["Agent"].tolist())
st.sidebar.divider()
st.sidebar.markdown("**Alpha Decomposition**")
st.sidebar.success("Gaussian RAG Alpha: **+8.17%**")
st.sidebar.success("FatTail RAG Alpha: **+1.41%**")

# --- MAIN DASHBOARD ---
st.title("Out-of-Sample Performance (2022-2026)")
st.markdown("Evaluating Large Language Model (LLM) sentiment embeddings on Reinforcement Learning asset allocation.")

# Filter data for selected agent
agent_data = df_results[df_results["Agent"] == selected_agent].iloc[0]

# --- METRICS ROW ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Final Portfolio Value", f"${agent_data['Final PV ($)']:,.2f}")
col2.metric("Total Return", f"+{agent_data['Total Return (%)']}%")
col3.metric("Sharpe Ratio", f"{agent_data['Sharpe Ratio']:.4f}")
col4.metric("Max Drawdown", f"-{agent_data['Max Drawdown (%)']}%")

st.divider()

# --- CHARTS ROW ---
st.markdown("### Ablation Study Comparison")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    # Bar chart for Total Returns
    fig_returns = px.bar(
        df_results, 
        x="Agent", 
        y="Total Return (%)", 
        color="Agent",
        title="Total Return by Agent Architecture",
        color_discrete_sequence=["#00F0FF", "#8A2BE2", "#3A3A3A", "#6A6A6A"]
    )
    fig_returns.update_layout(template="plotly_dark", showlegend=False)
    st.plotly_chart(fig_returns, use_container_width=True)

with chart_col2:
    # Scatter plot for Risk vs Reward (Sharpe vs Max Drawdown)
    fig_risk = px.scatter(
        df_results,
        x="Max Drawdown (%)",
        y="Sharpe Ratio",
        color="Agent",
        size="Total Return (%)",
        hover_name="Agent",
        title="Risk vs. Reward Efficiency",
        color_discrete_sequence=["#00F0FF", "#8A2BE2", "#3A3A3A", "#6A6A6A"]
    )
    # Reverse X axis because lower drawdown is better
    fig_risk.update_xaxes(autorange="reversed")
    fig_risk.update_layout(template="plotly_dark")
    st.plotly_chart(fig_risk, use_container_width=True)

# --- DATA TABLE ---
st.markdown("### Raw Inference Results")
st.dataframe(
    df_results.style.highlight_max(subset=["Total Return (%)", "Sharpe Ratio"], color="#004400")
                    .highlight_min(subset=["Max Drawdown (%)", "Avg Turnover"], color="#004400"),
    use_container_width=True
)