import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    db_path: str = os.path.join(os.path.dirname(__file__), "data", "chroma_db")
    collection_name: str = "knowledge_base"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    update_interval_hours: int = 6
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    sources_file: str = os.path.join(os.path.dirname(__file__), "sources", "sources.json")
    request_timeout: int = 15
    user_agent: str = "Mozilla/5.0 (compatible; KnowledgeBot/1.0)"


config = Config()
