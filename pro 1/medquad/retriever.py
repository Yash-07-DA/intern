import logging
from typing import Dict, List, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from medquad.dataset import MedQuADDataset
from medquad.ner import MedicalNER

logger = logging.getLogger(__name__)


class MedQuADRetriever:
    """
    Hybrid Medical Q&A Retrieval Engine.
    Combines TF-IDF n-gram keyword indexing and vector search over MedQuAD corpus entries.
    Computes relevancy match scores and extracts clinical entities via MedicalNER.
    """

    def __init__(self, dataset: Optional[MedQuADDataset] = None):
        self.dataset = dataset or MedQuADDataset()
        self.ner = MedicalNER()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.corpus_items = self.dataset.get_all_items()
        self._build_tfidf_index()

    def _build_tfidf_index(self):
        documents = []
        for item in self.corpus_items:
            doc_text = f"{item['focus_disease']} {item['category']} {item['question']} {item['answer']}"
            documents.append(doc_text)

        if documents:
            self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        else:
            self.tfidf_matrix = None

    def search(self, query: str, top_k: int = 3, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search MedQuAD corpus for top matching Q&A entries."""
        if not self.tfidf_matrix is not None or not self.corpus_items:
            return []

        query_ner = self.ner.extract_entities(query)
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]

        # Rank items by similarity score
        ranked_indices = similarities.argsort()[::-1]

        results = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            item = self.corpus_items[idx]

            # Category filtering if specified
            if category_filter and category_filter.lower() != "all":
                if category_filter.lower() not in item["category"].lower():
                    continue

            # Boost score if query diseases/symptoms match item focus
            boost = 0.0
            if any(d in item["focus_disease"].lower() for d in query_ner["diseases"]):
                boost += 0.25
            if any(s in item["answer"].lower() for s in query_ner["symptoms"]):
                boost += 0.15

            final_score = min(score + boost, 1.0)
            if final_score < 0.05 and len(results) > 0:
                break

            answer_ner = self.ner.extract_entities(item["answer"])

            results.append({
                "id": item["id"],
                "focus_disease": item["focus_disease"],
                "question": item["question"],
                "answer": item["answer"],
                "category": item["category"],
                "source": item["source"],
                "relevancy_score": round(final_score, 2),
                "confidence_pct": int(min(final_score * 100, 99)),
                "question_entities": query_ner,
                "answer_entities": answer_ner,
            })

            if len(results) >= top_k:
                break

        return results
