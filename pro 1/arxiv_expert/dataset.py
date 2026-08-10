import os
import json
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class ArxivDataset:
    """
    arXiv Computer Science (CS) Research Paper Dataset Manager.
    Handles loading, parsing, and filtering of arXiv CS papers across subfields:
    - cs.CL: Computation and Language (NLP, LLMs, Transformers)
    - cs.LG: Machine Learning (Deep Learning, RL, Optimization)
    - cs.CV: Computer Vision (Vision Transformers, Diffusion Models)
    - cs.AI: Artificial Intelligence (Reasoning, Knowledge Graphs)
    - cs.NE: Neural and Evolutionary Computing
    """

    def __init__(self, dataset_path: Optional[str] = None):
        self.dataset_path = dataset_path or os.path.join(os.path.dirname(__file__), "..", "data", "arxiv_cs.json")
        self.papers: List[Dict[str, Any]] = []
        self._load_dataset()

    def _load_dataset(self):
        if os.path.exists(self.dataset_path):
            self._parse_json_file(self.dataset_path)

        if not self.papers:
            logger.info("Loading curated arXiv Computer Science baseline paper dataset")
            self.papers = self._get_curated_arxiv_corpus()

        logger.info(f"Loaded {len(self.papers)} arXiv Computer Science research papers")

    def _parse_json_file(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for entry in data:
                        self.papers.append(self._format_entry(entry))
        except Exception as e:
            logger.error(f"Error reading dataset file {path}: {e}")

    def _format_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": entry.get("id", f"arxiv_{len(self.papers)+1}"),
            "title": entry.get("title", "").strip(),
            "authors": entry.get("authors", []),
            "categories": entry.get("categories", ["cs.AI"]),
            "abstract": entry.get("abstract", "").strip(),
            "published": entry.get("published", "2024"),
            "doi": entry.get("doi", ""),
            "link": f"https://arxiv.org/abs/{entry.get('id', '')}" if entry.get('id') else "https://arxiv.org",
        }

    def search_papers(
        self,
        query: str,
        category_filter: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search papers by keyword match in title, abstract, or categories."""
        q_lower = query.lower().strip()
        words = [w for w in q_lower.split() if len(w) > 2]

        results = []
        for paper in self.papers:
            # Filter by category if requested
            if category_filter and category_filter != "All Subfields":
                if not any(category_filter.lower() in cat.lower() for cat in paper["categories"]):
                    continue

            text_to_search = f"{paper['title']} {paper['abstract']} {' '.join(paper['categories'])}".lower()

            # Compute match score
            score = 0
            if q_lower in paper["title"].lower():
                score += 5
            if q_lower in paper["abstract"].lower():
                score += 3
            for w in words:
                if w in text_to_search:
                    score += 1

            if score > 0 or not words:
                results.append((score, paper))

        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in results[:top_k]]

    def get_all_categories(self) -> List[str]:
        cats = set()
        for p in self.papers:
            for c in p.get("categories", []):
                cats.add(c)
        return sorted(list(cats))

    def _get_curated_arxiv_corpus(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "1706.03762",
                "title": "Attention Is All You Need",
                "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones", "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin"],
                "categories": ["cs.CL", "cs.LG"],
                "published": "2017-06-12",
                "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks in an encoder-decoder configuration. We propose the Transformer, a novel network architecture based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.",
                "doi": "10.48550/arXiv.1706.03762",
                "link": "https://arxiv.org/abs/1706.03762"
            },
            {
                "id": "2005.14165",
                "title": "Language Models are Few-Shot Learners (GPT-3)",
                "authors": ["Tom B. Brown", "Benjamin Mann", "Nick Ryder", "Melanie Subbiah", "Jared Kaplan", "Prafulla Dhariwal", "Arvind Neelakantan", "Pranav Shyam", "Girish Sastry", "Amanda Askell", "Dario Amodei", "Ilya Sutskever"],
                "categories": ["cs.CL", "cs.AI"],
                "published": "2020-05-28",
                "abstract": "We demonstrate that scaling up language models greatly improves task-agnostic, few-shot performance. We train GPT-3, an autoregressive language model with 175 billion parameters, 10x more parameters than any previous non-sparse language model. For all tasks, GPT-3 is evaluated without any gradient updates or fine-tuning, with few-shot demonstrations specified purely via text interaction with the model.",
                "doi": "10.48550/arXiv.2005.14165",
                "link": "https://arxiv.org/abs/2005.14165"
            },
            {
                "id": "2112.10752",
                "title": "High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion)",
                "authors": ["Robin Rombach", "Andreas Blattmann", "Dominik Lorenz", "Patrick Esser", "Björn Ommer"],
                "categories": ["cs.CV", "cs.LG"],
                "published": "2021-12-20",
                "abstract": "By decomposing the image formation process into a sequential application of denoising autoencoders, diffusion models achieve state-of-the-art synthesis results. To enable DM training on limited computational resources while retaining quality, we apply them in the latent space of powerful pretrained autoencoders. Latent Diffusion Models (LDMs) achieve state-of-the-art image inpainting, class-conditional synthesis, and text-to-image conversion.",
                "doi": "10.48550/arXiv.2112.10752",
                "link": "https://arxiv.org/abs/2112.10752"
            },
            {
                "id": "2010.11929",
                "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)",
                "authors": ["Alexey Dosovitskiy", "Lucas Beyer", "Alexander Kolesnikov", "Dirk Weissenborn", "Xiaohua Zhai", "Thomas Unterthiner", "Mostafa Dehghani", "Matthias Minderer", "Georg Heigold", "Sylvain Gelly", "Jakob Uszkoreit", "Neil Houlsby"],
                "categories": ["cs.CV", "cs.LG"],
                "published": "2020-10-22",
                "abstract": "While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. We show that a pure Transformer applied directly to sequences of image patches performs extremely well on image classification tasks, outperforming state-of-the-art convolutional networks while requiring substantially fewer computational resources to train.",
                "doi": "10.48550/arXiv.2010.11929",
                "link": "https://arxiv.org/abs/2010.11929"
            },
            {
                "id": "2203.02155",
                "title": "Training Language Models to Follow Instructions with Human Feedback (InstructGPT / RLHF)",
                "authors": ["Long Ouyang", "Jeff Wu", "Xu Jiang", "Diogo Almeida", "Carroll L. Wainwright", "Pamela Mishkin", "Chong Zhang", "Sandhini Agarwal", "Katarina Slama", "Alex Ray", "John Schulman", "Jacob Hilton", "Fraser Kelton", "Luke Miller", "Maddie Simens", "Amanda Askell", "Peter Welinder", "Paul Christiano", "Jan Leike", "Ryan Lowe"],
                "categories": ["cs.CL", "cs.AI", "cs.LG"],
                "published": "2022-03-04",
                "abstract": "Making language models larger does not inherently make them better at following a user's intent. We show fine-tuning language models with human feedback (RLHF) aligns outputs with user intent. We train reward models from human preference comparisons to fine-tune GPT-3 using PPO reinforcement learning. InstructGPT generates outputs preferred over GPT-3 while displaying improvements in truthfulness and reductions in toxic output generation.",
                "doi": "10.48550/arXiv.2203.02155",
                "link": "https://arxiv.org/abs/2203.02155"
            },
            {
                "id": "2302.13971",
                "title": "LLaMA: Open and Efficient Foundation Language Models",
                "authors": ["Hugo Touvron", "Thibaut Lavril", "Gautier Izacard", "Xavier Martinet", "Marie-Anne Lachaux", "Timothée Lacroix", "Baptiste Rozière", "Naman Goyal", "Eric Hambro", "Faisal Azhar", "Aurelien Rodriguez", "Armand Joulin", "Edouard Grave", "Guillaume Lample"],
                "categories": ["cs.CL", "cs.LG"],
                "published": "2023-02-27",
                "abstract": "We introduce LLaMA, a collection of foundation language models ranging from 7B to 65B parameters. We train our models on trillions of tokens, showing that it is possible to train state-of-the-art models using publicly available datasets exclusively without resorting to proprietary datasets. LLaMA-13B outperforms GPT-3 (175B) on most benchmarks, while LLaMA-65B is competitive with Chinchilla-70B and PaLM-540B.",
                "doi": "10.48550/arXiv.2302.13971",
                "link": "https://arxiv.org/abs/2302.13971"
            },
            {
                "id": "1901.00596",
                "title": "Graph Neural Networks: A Review of Methods and Applications",
                "authors": ["Jie Zhou", "Ganqu Cui", "Shengding Hu", "Zhengyan Zhang", "Cheng Yang", "Zhiyuan Liu", "Lifeng Wang", "Changcheng Li", "Maosong Sun"],
                "categories": ["cs.LG", "cs.AI"],
                "published": "2019-01-02",
                "abstract": "Lots of learning tasks require processing graph data which contains rich relation information among elements. Graph Neural Networks (GNNs) are neural models that capture the dependence of graphs via message passing between nodes of graphs. We present a comprehensive survey of graph neural networks categorized into graph recurrent networks, graph convolutional networks, graph autoencoders, and graph spatial-temporal networks.",
                "doi": "10.48550/arXiv.1901.00596",
                "link": "https://arxiv.org/abs/1901.00596"
            },
            {
                "id": "2205.14135",
                "title": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
                "authors": ["Tri Dao", "Daniel Y. Fu", "Stefano Ermon", "Atri Rudra", "Christopher Ré"],
                "categories": ["cs.LG", "cs.CL"],
                "published": "2022-05-27",
                "abstract": "Transformers are slow and memory-intensive on long sequences, as the time and memory complexity of self-attention is quadratic in sequence length. We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high-bandwidth memory (HBM) and GPU on-chip SRAM. FlashAttention speeds up Transformer training up to 3x while scaling context length to 64k tokens.",
                "doi": "10.48550/arXiv.2205.14135",
                "link": "https://arxiv.org/abs/2205.14135"
            }
        ]
