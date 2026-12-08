import logging
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions
from src.core.config import CONFIG
from src.rag.knowledge_seed import SEED_ARTICLES

logger = logging.getLogger(__name__)


class FinancialKnowledgeRetriever:
    """ChromaDB vector retriever with metadata filtering and source attribution."""

    def __init__(self, persist_dir: Optional[str] = None):
        rag_cfg = CONFIG["rag"]
        db_path = persist_dir or rag_cfg.get("persist_directory", "./chroma_db")
        self.top_k = rag_cfg.get("top_k", 4)
        self.client = chromadb.PersistentClient(path=db_path)
        self.embed_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=rag_cfg.get("collection_name", "financial_literacy_kb"),
            embedding_function=self.embed_fn,
        )
        if self.collection.count() == 0:
            self.ingest_articles(SEED_ARTICLES)

    def ingest_articles(self, articles: List[Dict[str, str]]) -> int:
        if not articles:
            return 0
        self.collection.upsert(
            ids=[a["id"] for a in articles],
            documents=[f"{a['title']}: {a['content']}" for a in articles],
            metadatas=[
                {
                    "id": a["id"],
                    "title": a["title"],
                    "category": a["category"],
                    "difficulty": a["difficulty"],
                    "source": a["source"],
                }
                for a in articles
            ],
        )
        return len(articles)

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        n_results = min(k or self.top_k, max(1, self.collection.count()))
        where_filter = {"category": category} if category else None

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
            )
        except Exception as exc:
            logger.warning("Filtered RAG query fallback: %s", exc)
            results = self.collection.query(query_texts=[query], n_results=n_results)

        docs: List[Dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        texts = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        for doc_id, text, meta in zip(ids, texts, metas):
            docs.append(
                {
                    "id": doc_id,
                    "title": meta.get("title", "Reference"),
                    "category": meta.get("category", "general"),
                    "source": meta.get("source", "Financial Knowledge Base"),
                    "content": text,
                }
            )
        return docs