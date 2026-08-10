import re
import logging
from typing import Dict, List, Any, Set

logger = logging.getLogger(__name__)


class ArxivInformationExtractor:
    """
    Advanced NLP Information Extraction Engine for arXiv Scientific Papers.
    Extracts:
    - Key Technical Terms & Concepts
    - Mathematical Formulation References
    - Algorithmic Paradigms & Architecture Types
    - Benchmark Metrics & Experimental Evaluation Terms
    - Co-author Collaboration Links & Subject Tags
    """

    CONCEPT_DICTIONARY = {
        "attention": "Self-Attention Mechanism",
        "transformer": "Transformer Architecture",
        "diffusion": "Latent Diffusion Model",
        "latent": "Latent Space Representation",
        "few-shot": "Few-Shot In-Context Learning",
        "rlhf": "Reinforcement Learning from Human Feedback",
        "ppo": "Proximal Policy Optimization",
        "flashattention": "IO-Aware Tiled Attention",
        "vision transformer": "Patch-based Vision Transformer",
        "gnn": "Graph Neural Network",
        "convolutional": "Convolutional Neural Network",
        "autoregressive": "Autoregressive Generation",
        "denoising": "Reverse Diffusion Denoising",
        "sram": "On-chip GPU SRAM Memory Tiling",
        "hbm": "High Bandwidth GPU Memory IO",
        "cortex": "Neural Network Architecture"
    }

    MATH_CONCEPTS = [
        r"softmax", r"qk\^t", r"sqrt\(d_k\)", r"kl divergence", r"gradient penalty",
        r"cross entropy", r"tiling", r"quadratic complexity", r"denoising score", r"ppo objective"
    ]

    BENCHMARKS = [
        "imagenet", "glue", "superglue", "squad", "humaneval", "mmlu", "bleu", "rouge", "coco", "cifar-10"
    ]

    def extract_paper_metadata(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """Extract structured technical metadata from a paper's abstract and title."""
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        full_text = f"{title} {abstract}".lower()

        # 1. Extract Key Concepts
        concepts = set()
        for kw, formal_name in self.CONCEPT_DICTIONARY.items():
            if kw in full_text:
                concepts.add(formal_name)

        # 2. Extract Math Concepts
        math_terms = set()
        for pattern in self.MATH_CONCEPTS:
            if re.search(r'\b' + pattern + r'\b', full_text):
                math_terms.add(pattern.upper().replace("\\", ""))

        # 3. Extract Benchmarks
        benchmarks = set()
        for b in self.BENCHMARKS:
            if b in full_text:
                benchmarks.add(b.upper())

        # 4. Infer Algorithmic Paradigm
        paradigm = self._infer_paradigm(full_text)

        return {
            "title": title,
            "arxiv_id": paper.get("id", ""),
            "concepts": sorted(list(concepts)),
            "math_terms": sorted(list(math_terms)),
            "benchmarks": sorted(list(benchmarks)),
            "paradigm": paradigm,
            "author_count": len(paper.get("authors", [])),
            "primary_category": paper.get("categories", ["cs.AI"])[0],
        }

    def _infer_paradigm(self, text: str) -> str:
        if "diffusion" in text or "denoising" in text:
            return "Generative Diffusion & Probabilistic Models"
        elif "attention" in text or "transformer" in text:
            return "Attention & Neural Sequence Modeling"
        elif "human feedback" in text or "rlhf" in text or "ppo" in text:
            return "Alignment & Reinforcement Learning"
        elif "graph" in text or "gnn" in text:
            return "Relational & Graph Learning"
        elif "vision" in text or "image" in text:
            return "Computer Vision & Visual Perception"
        return "General Artificial Intelligence & Machine Learning"
