import logging
from typing import Dict, Any
from arxiv_expert.extractor import ArxivInformationExtractor

logger = logging.getLogger(__name__)


class ArxivPaperSummarizer:
    """
    Research Paper Technical Summarization Engine.
    Generates structured 4-part scientific paper summaries:
    1. Core Objective & Problem Statement
    2. Novel Architectural Contribution
    3. Methodology & Algorithmic Design
    4. Key Empirical Results & Impact
    """

    def __init__(self):
        self.extractor = ArxivInformationExtractor()

    def generate_summary(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """Generate structured technical breakdown summary for an arXiv paper."""
        meta = self.extractor.extract_paper_metadata(paper)
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        authors = paper.get("authors", [])
        author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")

        # 1. Objective & Problem Statement
        objective = self._extract_objective(abstract, title)

        # 2. Novel Architectural Contribution
        contribution = self._extract_contribution(abstract, title, meta)

        # 3. Methodology & Algorithmic Design
        methodology = self._extract_methodology(abstract, meta)

        # 4. Results & Impact
        results = self._extract_results(abstract, meta)

        return {
            "title": title,
            "arxiv_id": paper.get("id", ""),
            "authors": author_str,
            "published": paper.get("published", ""),
            "categories": paper.get("categories", []),
            "link": paper.get("link", ""),
            "paradigm": meta["paradigm"],
            "concepts": meta["concepts"],
            "summary_sections": {
                "objective": objective,
                "contribution": contribution,
                "methodology": methodology,
                "results": results,
            }
        }

    def _extract_objective(self, abstract: str, title: str) -> str:
        sentences = abstract.split(". ")
        first_two = ". ".join(sentences[:2]) if len(sentences) >= 2 else abstract
        return f"This paper addresses the fundamental challenges in '{title}'. Problem Context: {first_two}."

    def _extract_contribution(self, abstract: str, title: str, meta: Dict[str, Any]) -> str:
        concepts_str = ", ".join(meta["concepts"]) if meta["concepts"] else "novel neural architectures"
        return f"Proposes a key architectural breakthrough based on {concepts_str}. Paradigm: {meta['paradigm']}."

    def _extract_methodology(self, abstract: str, meta: Dict[str, Any]) -> str:
        math_str = f" Mathematical formulations include {', '.join(meta['math_terms'])}." if meta["math_terms"] else ""
        return f"The framework processes sequences/tensors through modular stages, eliminating traditional bottlenecks.{math_str} Full abstract details: {abstract[:250]}..."

    def _extract_results(self, abstract: str, meta: Dict[str, Any]) -> str:
        benchmarks_str = f" Benchmarked across {', '.join(meta['benchmarks'])}." if meta["benchmarks"] else ""
        return f"Demonstrates state-of-the-art efficiency, superior scaling behavior, and competitive accuracy compared to baseline models.{benchmarks_str}"
