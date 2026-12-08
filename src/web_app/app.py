import pandas as pd
import plotly.express as px
import streamlit as st
from src.data.market_data import MarketDataClient
from src.utils.portfolio_math import analyze_holdings, project_goal_growth
from src.workflow.graph import FinanceAssistantWorkflow

st.set_page_config(page_title="AI Finance Assistant", page_icon="📈", layout="wide")


@st.cache_resource
def get_workflow() -> FinanceAssistantWorkflow:
    return FinanceAssistantWorkflow()


workflow = get_workflow()

# Sidebar: Persistent User Profile & Holdings
with st.sidebar:
    st.header("Investor Profile")
    exp_level = st.selectbox("Knowledge Level", ["beginner", "intermediate", "advanced"], index=0)
    risk_tol = st.selectbox("Risk Appetite", ["conservative", "moderate", "aggressive"], index=1)
    horizon = st.slider("Investment Horizon (Years)", min_value=1, max_value=40, value=15)
    monthly_contrib = st.number_input("Monthly Contribution ($)", min_value=0, value=500, step=50)

    st.subheader("Sample Portfolio ($)")
    voo_amt = st.number_input("VOO (S&P 500 ETF)", min_value=0, value=6000, step=500)
    vxus_amt = st.number_input("VXUS (Total Intl ETF)", min_value=0, value=2500, step=500)
    bnd_amt = st.number_input("BND (Total Bond ETF)", min_value=0, value=1500, step=500)

user_profile = {
    "experience_level": exp_level,
    "risk_tolerance": risk_tol,
    "investment_horizon_years": horizon,
    "monthly_contribution": float(monthly_contrib),
    "holdings": {"VOO": float(voo_amt), "VXUS": float(vxus_amt), "BND": float(bnd_amt)},
}

st.title("AI Finance Assistant")
st.caption("Democratizing Financial Literacy Through Multi-Agent Conversational AI")

tab_chat, tab_portfolio, tab_market, tab_goals = st.tabs(
    ["💬 AI Advisor Chat", "📊 Portfolio X-Ray", "🌐 Market Pulse", "🎯 Goal Simulator"]
)

# --- TAB 1: CONVERSATIONAL MULTI-AGENT CHAT ---
with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg.get("agents"):
                st.caption(f"Routed Agents: {', '.join(msg['agents'])}")
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about ETFs, Roth IRAs, your portfolio risk, or market trends...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Routing to specialized financial agents..."):
                result = workflow.ask(prompt, user_profile=user_profile)
                agents_used = result.get("selected_agents", [])
                answer = result.get("final_response", "")
                st.caption(f"Routed Agents: {', '.join(agents_used)}")
                st.markdown(answer)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer, "agents": agents_used}
                )

# --- TAB 2: PORTFOLIO X-RAY DASHBOARD ---
with tab_portfolio:
    st.subheader("Portfolio Diversification & Risk Diagnostics")
    holdings = {k: v for k, v in user_profile["holdings"].items() if v > 0}
    if holdings:
        closes = MarketDataClient.get_historical_closes(list(holdings.keys()), period="1y")
        metrics = analyze_holdings(holdings, closes)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Value", f"${metrics['total_value']:,.2f}")
        c2.metric("Diversification Score", f"{metrics['diversification_score']}/100")
        c3.metric("Annualized Volatility", f"{metrics.get('annualized_volatility_pct', 'N/A')}%")
        c4.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 'N/A')}")

        alloc_df = pd.DataFrame(
            [{"Ticker": k, "Allocation (%)": v} for k, v in metrics["weights_pct"].items()]
        )
        fig = px.pie(alloc_df, names="Ticker", values="Allocation (%)", hole=0.45, title="Asset Weights")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Enter positive holding amounts in the sidebar to inspect portfolio metrics.")

# --- TAB 3: LIVE MARKET PULSE ---
with tab_market:
    st.subheader("Real-Time Benchmark & ETF Quotes")
    watchlist = st.multiselect(
        "Watchlist Tickers",
        ["SPY", "QQQ", "VTI", "BND", "GLD", "AAPL", "MSFT"],
        default=["SPY", "QQQ", "VTI", "BND"],
    )
    if watchlist:
        quotes = [MarketDataClient.get_quote(t) for t in watchlist]
        st.dataframe(pd.DataFrame(quotes), use_container_width=True)

# --- TAB 4: GOAL PLANNING SIMULATOR ---
with tab_goals:
    st.subheader("Compound Wealth Trajectory")
    initial_val = sum(holdings.values())
    proj = project_goal_growth(initial_val, float(monthly_contrib), horizon, risk_tol)

    g1, g2, g3 = st.columns(3)
    g1.metric("Assumed Annual Return", f"{proj['assumed_annual_return_pct']}%")
    g2.metric("Total Contributions", f"${proj['total_contributed']:,.2f}")
    g3.metric("Projected Ending Balance", f"${proj['final_projected_balance']:,.2f}")

    sched_df = pd.DataFrame(proj["yearly_schedule"])
    if not sched_df.empty:
        fig_goal = px.area(
            sched_df,
            x="year",
            y="projected_balance",
            title=f"{horizon}-Year Growth Projection ({risk_tol.title()} Profile)",
        )
        st.plotly_chart(fig_goal, use_container_width=True)
