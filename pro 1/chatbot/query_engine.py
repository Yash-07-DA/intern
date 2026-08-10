import logging
from typing import Dict, Any, Optional, List

from config import config
from ingestion.vector_store import VectorStore
from reasoning.engine import MultiModalReasoningEngine

logger = logging.getLogger(__name__)


class QueryEngine:
    """
    Unified Multi-Modal Query Engine.
    Wraps vector search and MultiModalReasoningEngine for end-to-end multi-modal interaction.
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.reasoning_engine = MultiModalReasoningEngine(vector_store)

    def query(
        self,
        question: str,
        image_data: Optional[str] = None,
        filename: Optional[str] = None,
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        k = top_k or config.top_k
        result = self.reasoning_engine.process_query(
            question=question,
            image_data=image_data,
            filename=filename,
            top_k=k
        )
        return result

    def clear_context(self):
        self.reasoning_engine.clear_memory()

    def stats(self) -> Dict[str, Any]:
        return self.vector_store.get_stats()
