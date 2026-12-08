from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

AgentName = Literal[
    "finance_qa",
    "portfolio_analysis",
    "market_analysis",
    "goal_planning",
    "news_synthesizer",
    "tax_education",
]


class UserProfile(TypedDict, total=False):
    experience_level: Literal["beginner", "intermediate", "advanced"]
    risk_tolerance: Literal["conservative", "moderate", "aggressive"]
    investment_horizon_years: int
    monthly_contribution: float
    holdings: Dict[str, float]  # e.g., {"VOO": 5000.0, "BND": 2000.0}


class AssistantState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: str
    selected_agents: List[AgentName]
    user_profile: UserProfile
    retrieved_docs: List[Dict[str, Any]]
    agent_outputs: Dict[str, str]
    final_response: str
    citations: List[str]