from typing import Any, Dict, List
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from src.agents.specialized import (
    FinanceQAAgent,
    GoalPlanningAgent,
    MarketAnalysisAgent,
    NewsSynthesizerAgent,
    PortfolioAnalysisAgent,
    TaxEducationAgent,
)
from src.core.config import CONFIG, get_llm
from src.core.state import AgentName, AssistantState, UserProfile
from src.rag.retriever import FinancialKnowledgeRetriever
from src.utils.compliance import attach_disclaimer


def classify_intents(query: str) -> List[AgentName]:
    """Deterministic + keyword intent router supporting single and compound multi-agent queries."""
    q = query.lower()
    selected: List[AgentName] = []

    if any(k in q for k in ["portfolio", "allocation", "sharpe", "diversif", "holdings", "rebalance"]):
        selected.append("portfolio_analysis")
    if any(k in q for k in ["price", "quote", "stock", "ticker", "market", "sp500", "s&p", "etf price"]):
        selected.append("market_analysis")
    if any(k in q for k in ["goal", "retire", "save", "compound", "horizon", "monthly", "projection"]):
        selected.append("goal_planning")
    if any(k in q for k in ["news", "headline", "fed", "inflation", "earnings", "latest"]):
        selected.append("news_synthesizer")
    if any(k in q for k in ["tax", "roth", "401k", "401(k)", "ira", "capital gain", "hsa", "irs"]):
        selected.append("tax_education")

    if not selected:
        selected.append("finance_qa")
    return selected


class FinanceAssistantWorkflow:
    def __init__(self, persist_dir: str | None = None):
        self.retriever = FinancialKnowledgeRetriever(persist_dir=persist_dir)
        self.agents = {
            "finance_qa": FinanceQAAgent(self.retriever),
            "portfolio_analysis": PortfolioAnalysisAgent(self.retriever),
            "market_analysis": MarketAnalysisAgent(self.retriever),
            "goal_planning": GoalPlanningAgent(self.retriever),
            "news_synthesizer": NewsSynthesizerAgent(self.retriever),
            "tax_education": TaxEducationAgent(self.retriever),
        }
        self.synthesizer_llm = get_llm(temperature=0.2)
        self.graph = self._build_graph()

    def _router_node(self, state: AssistantState) -> Dict[str, Any]:
        agents = classify_intents(state["user_query"])
        return {
            "selected_agents": agents,
            "agent_outputs": {},
            "citations": [],
            "retrieved_docs": [],
        }

    def _execute_agents_node(self, state: AssistantState) -> Dict[str, Any]:
        outputs: Dict[str, str] = {}
        citations: List[str] = []
        docs: List[Dict[str, Any]] = []

        for agent_name in state["selected_agents"]:
            agent = self.agents[agent_name]
            res = agent.run(state)
            outputs.update(res.get("agent_outputs", {}))
            citations.extend(res.get("citations", []))
            docs.extend(res.get("retrieved_docs", []))

        unique_citations = list(dict.fromkeys(citations))
        return {
            "agent_outputs": outputs,
            "citations": unique_citations,
            "retrieved_docs": docs,
        }

    def _synthesize_node(self, state: AssistantState) -> Dict[str, Any]:
        outputs = state["agent_outputs"]
        if len(outputs) == 1:
            raw_answer = next(iter(outputs.values()))
        else:
            combined = "\n\n".join(
                f"### {name.replace('_', ' ').title()} Perspective\n{text}"
                for name, text in outputs.items()
            )
            prompt = (
                "Synthesize the specialized agent analyses below into one cohesive, clear, "
                "non-repetitive educational response for the user:\n\n"
                f"User Query: {state['user_query']}\n\n{combined}"
            )
            raw_answer = str(self.synthesizer_llm.invoke([HumanMessage(content=prompt)]).content)

        if state["citations"]:
            refs = "\n".join(f"- {c}" for c in state["citations"])
            raw_answer = f"{raw_answer}\n\n**Verified Sources:**\n{refs}"

        final_text = attach_disclaimer(
            raw_answer, enforce=CONFIG["compliance"].get("enforce_disclaimer", True)
        )
        return {
            "final_response": final_text,
            "messages": [AIMessage(content=final_text)],
        }

    def _build_graph(self):
        builder = StateGraph(AssistantState)
        builder.add_node("router", self._router_node)
        builder.add_node("execute_agents", self._execute_agents_node)
        builder.add_node("synthesize", self._synthesize_node)

        builder.add_edge(START, "router")
        builder.add_edge("router", "execute_agents")
        builder.add_edge("execute_agents", "synthesize")
        builder.add_edge("synthesize", END)
        return builder.compile()

    def ask(self, query: str, user_profile: UserProfile | None = None) -> Dict[str, Any]:
        initial_state: AssistantState = {
            "messages": [HumanMessage(content=query)],
            "user_query": query,
            "selected_agents": [],
            "user_profile": user_profile or {},
            "retrieved_docs": [],
            "agent_outputs": {},
            "final_response": "",
            "citations": [],
        }
        return self.graph.invoke(initial_state)