import re
from typing import Any, Dict, List
from src.agents.base import BaseFinanceAgent
from src.core.state import AssistantState
from src.data.market_data import MarketDataClient
from src.utils.portfolio_math import analyze_holdings, project_goal_growth


def _extract_tickers(text: str) -> List[str]:
    stopwords = {"IRA", "ETF", "APR", "APY", "USD", "SEC", "IRS", "AI", "FAQ", "GDP", "CPI", "CEO"}
    candidates = re.findall(r"\b[A-Z]{2,5}\b", text)
    return [c for c in dict.fromkeys(candidates) if c not in stopwords][:5]


class FinanceQAAgent(BaseFinanceAgent):
    name = "finance_qa"
    rag_category = None
    system_prompt = (
        "You are the Finance Q&A Educator. Explain financial concepts clearly without jargon, "
        "adapting to the user's experience level. Always cite retrieved knowledge base IDs "
        "like [KB-001] when grounding explanations."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        query = state["user_query"]
        level = state.get("user_profile", {}).get("experience_level", "beginner")
        docs = self.retrieve_context(query)
        context = self.format_rag_context(docs)
        prompt = (
            f"User Experience Level: {level}\n"
            f"Retrieved Knowledge Base:\n{context}\n\n"
            f"User Question: {query}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }


class PortfolioAnalysisAgent(BaseFinanceAgent):
    name = "portfolio_analysis"
    rag_category = "portfolio_theory"
    system_prompt = (
        "You are the Portfolio Analysis Educator. Interpret portfolio allocation weights, "
        "diversification score, annualized volatility, and Sharpe ratio objectively. "
        "Never recommend buying or selling specific securities; focus on diversification principles."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        profile = state.get("user_profile", {})
        holdings = profile.get("holdings") or {"VOO": 6000.0, "VXUS": 2000.0, "BND": 2000.0}
        docs = self.retrieve_context(state["user_query"])
        prices = MarketDataClient.get_historical_closes(list(holdings.keys()), period="1y")
        metrics = analyze_holdings(holdings, prices)

        prompt = (
            f"Holdings (USD): {holdings}\n"
            f"Computed Portfolio Diagnostics: {metrics}\n"
            f"Reference Principles:\n{self.format_rag_context(docs)}\n\n"
            f"User Request: {state['user_query']}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }


class MarketAnalysisAgent(BaseFinanceAgent):
    name = "market_analysis"
    rag_category = "market_mechanics"
    system_prompt = (
        "You are the Market Analysis Educator. Present live market quotes with timestamps "
        "and explain what price movements and valuation metrics mean in plain English."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        tickers = _extract_tickers(state["user_query"]) or ["SPY", "QQQ"]
        quotes = [MarketDataClient.get_quote(t) for t in tickers]
        docs = self.retrieve_context(state["user_query"])

        prompt = (
            f"Live Market Telemetry: {quotes}\n"
            f"Macro Context:\n{self.format_rag_context(docs)}\n\n"
            f"User Question: {state['user_query']}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }


class GoalPlanningAgent(BaseFinanceAgent):
    name = "goal_planning"
    rag_category = "goal_planning"
    system_prompt = (
        "You are the Financial Goal Planning Educator. Walk users through compound growth projections, "
        "savings rate trade-offs, and risk-tolerance alignment with clear caveats."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        profile = state.get("user_profile", {})
        years = int(profile.get("investment_horizon_years", 15))
        monthly = float(profile.get("monthly_contribution", 500.0))
        risk = profile.get("risk_tolerance", "moderate")
        initial = sum(profile.get("holdings", {}).values()) or 2500.0

        projection = project_goal_growth(initial, monthly, years, risk)
        docs = self.retrieve_context(state["user_query"])

        prompt = (
            f"User Profile: horizon={years}y, monthly=${monthly}, risk={risk}, starting=${initial}\n"
            f"Deterministic Projection: {projection}\n"
            f"Educational Context:\n{self.format_rag_context(docs)}\n\n"
            f"User Request: {state['user_query']}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }


class NewsSynthesizerAgent(BaseFinanceAgent):
    name = "news_synthesizer"
    rag_category = "market_mechanics"
    system_prompt = (
        "You are the Financial News Synthesizer. Summarize recent headlines objectively, "
        "separate facts from market sentiment, and link events to foundational economic concepts."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        tickers = _extract_tickers(state["user_query"])
        focus_ticker = tickers[0] if tickers else "SPY"
        headlines = MarketDataClient.get_recent_news(focus_ticker, limit=5)
        docs = self.retrieve_context(state["user_query"])

        prompt = (
            f"Recent News Headlines ({focus_ticker}): {headlines}\n"
            f"Economic Concepts:\n{self.format_rag_context(docs)}\n\n"
            f"User Query: {state['user_query']}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }


class TaxEducationAgent(BaseFinanceAgent):
    name = "tax_education"
    rag_category = "tax_accounts"
    system_prompt = (
        "You are the Tax Education Specialist. Explain tax-advantaged accounts (Roth IRA, 401(k), HSA) "
        "and capital gains rules clearly. Remind users to verify personal filing rules with a CPA."
    )

    def run(self, state: AssistantState) -> Dict[str, Any]:
        docs = self.retrieve_context(state["user_query"])
        prompt = (
            f"IRS & Tax Reference Knowledge:\n{self.format_rag_context(docs)}\n\n"
            f"User Question: {state['user_query']}"
        )
        answer = self.invoke_llm(prompt)
        return {
            "retrieved_docs": docs,
            "agent_outputs": {self.name: answer},
            "citations": [f"{d['id']}: {d['title']} ({d['source']})" for d in docs],
        }