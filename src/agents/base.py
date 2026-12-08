from abc import ABC, abstractmethod
from typing import Any, Dict, List
from langchain_core.messages import HumanMessage, SystemMessage
from src.core.config import get_llm
from src.core.state import AssistantState
from src.rag.retriever import FinancialKnowledgeRetriever


class BaseFinanceAgent(ABC):
    name: str = "base_agent"
    rag_category: str | None = None
    system_prompt: str = "You are a helpful financial literacy educator."

    def __init__(self, retriever: FinancialKnowledgeRetriever):
        self.retriever = retriever
        self.llm = get_llm()

    def retrieve_context(self, query: str) -> List[Dict[str, Any]]:
        return self.retriever.search(query=query, category=self.rag_category, k=3)

    def format_rag_context(self, docs: List[Dict[str, Any]]) -> str:
        if not docs:
            return "No specific knowledge base documents retrieved."
        blocks = [
            f"[{d['id']}] {d['title']} (Source: {d['source']}): {d['content']}"
            for d in docs
        ]
        return "\n".join(blocks)

    def invoke_llm(self, user_prompt: str, extra_system: str = "") -> str:
        sys_text = f"{self.system_prompt}\n{extra_system}".strip()
        response = self.llm.invoke(
            [SystemMessage(content=sys_text), HumanMessage(content=user_prompt)]
        )
        return str(response.content)

    @abstractmethod
    def run(self, state: AssistantState) -> Dict[str, Any]:
        """Execute agent logic and return partial state updates."""