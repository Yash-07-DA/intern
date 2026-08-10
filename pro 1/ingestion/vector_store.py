import logging
from typing import List, Optional, Dict
from datetime import datetime

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from chromadb.errors import NotFoundError

from config import config

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.embedding_model
        )
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        try:
            return self.client.get_collection(
                name=config.collection_name,
                embedding_function=self.embedding_fn,
            )
        except (ValueError, NotFoundError):
            return self.client.create_collection(
                name=config.collection_name,
                embedding_function=self.embedding_fn,
            )

    def add_documents(self, chunks: List[str], metadatas: List[Dict]) -> int:
        if not chunks:
            return 0
        ids = []
        all_metadatas = []
        for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
            doc_id = f"{meta.get('source', 'unknown')}_{datetime.now().timestamp()}_{i}"
            ids.append(doc_id)
            meta["ingested_at"] = datetime.now().isoformat()
            all_metadatas.append(meta)

        existing = self.collection.get(ids=ids)
        if existing and existing["ids"]:
            self.collection.delete(ids=existing["ids"])

        self.collection.add(
            documents=chunks,
            metadatas=all_metadatas,
            ids=ids,
        )
        logger.info(f"Added {len(chunks)} document chunks to vector store")
        return len(chunks)

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        k = top_k or config.top_k
        results = self.collection.query(
            query_texts=[query],
            n_results=k,
        )
        output = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                output.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None,
                })
        return output

    def get_stats(self) -> Dict:
        count = self.collection.count()
        return {"total_chunks": count, "collection": config.collection_name}

    def reset(self):
        self.client.delete_collection(config.collection_name)
        self.collection = self._get_or_create_collection()
        logger.info("Vector store reset complete")
