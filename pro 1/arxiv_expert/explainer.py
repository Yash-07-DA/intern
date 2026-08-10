import logging
from typing import Dict, List, Any, Optional

from arxiv_expert.dataset import ArxivDataset
from arxiv_expert.extractor import ArxivInformationExtractor

logger = logging.getLogger(__name__)


class ArxivConceptExplainer:
    """
    Open LLM / Cognitive Domain Expert Explainer for arXiv Computer Science.
    Answers complex scientific queries, breaks down mathematical concepts,
    provides intuitive analogies, and maintains multi-turn follow-up conversation history.
    """

    def __init__(self, dataset: Optional[ArxivDataset] = None):
        self.dataset = dataset or ArxivDataset()
        self.extractor = ArxivInformationExtractor()
        self.conversation_history: List[Dict[str, Any]] = []

    def clear_history(self):
        self.conversation_history = []
        logger.info("Cleared arXiv concept explainer conversation history")

    def answer_query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Process user scientific query, retrieve relevant arXiv papers, and synthesize expert explanation."""
        # Search relevant arXiv papers
        matching_papers = self.dataset.search_papers(question, top_k=top_k)

        # Extract paper metadata
        paper_metas = [self.extractor.extract_paper_metadata(p) for p in matching_papers]

        # Synthesize domain expert explanation
        explanation = self._synthesize_explanation(question, matching_papers, paper_metas)

        # Record interaction in memory for follow-up questions
        turn_data = {
            "question": question,
            "explanation": explanation,
            "matched_papers": [p["title"] for p in matching_papers],
            "turn_index": len(self.conversation_history) + 1
        }
        self.conversation_history.append(turn_data)

        return {
            "question": question,
            "explanation": explanation,
            "matched_papers": matching_papers,
            "paper_metadata": paper_metas,
            "history_depth": len(self.conversation_history)
        }

    def _synthesize_explanation(
        self,
        question: str,
        papers: List[Dict[str, Any]],
        paper_metas: List[Dict[str, Any]]
    ) -> str:
        q_lower = question.lower().strip()
        lines = []

        # Check if question is a follow-up
        is_followup = len(self.conversation_history) > 0 and any(
            p in q_lower for p in ["it", "this", "how does that", "why", "what about", "scale", "differ"]
        )

        if is_followup:
            last_turn = self.conversation_history[-1]
            lines.append(f"*(Continuing discussion from Turn {last_turn['turn_index']} regarding '{last_turn['question']}')*\n")

        lines.append("### 🧠 Scientific Concept & Architectural Analysis")

        if "attention" in q_lower or "transformer" in q_lower:
            lines.append("#### 1. Core Intuition & Mathematical Formulation")
            lines.append("Self-Attention allows a model to dynamically weigh the importance of every token relative to every other token in a sequence, regardless of distance.")
            lines.append("$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$")
            lines.append("Where $Q$ (Query), $K$ (Key), and $V$ (Value) are linear projections of the input sequence, and $d_k$ is the scaling dimension.")

            lines.append("\n#### 2. Key arXiv References")
            for p in papers[:2]:
                lines.append(f"- **{p['title']}** ([arXiv:{p['id']}]({p['link']})): *\"{p['abstract'][:160]}...\"*")

            lines.append("\n#### 3. Complexity & Practical Trade-offs")
            lines.append("- **Computational Complexity**: $\\mathcal{O}(N^2)$ in sequence length $N$ for both time and memory.")
            lines.append("- **Modern Optimization**: Techniques like **FlashAttention** use GPU SRAM tiling to bypass global memory IO bottlenecks.")

        elif "diffusion" in q_lower or "stable diffusion" in q_lower:
            lines.append("#### 1. Generative Process Overview")
            lines.append("Diffusion models generate data by modeling a two-step stochastic process:")
            lines.append("1. **Forward Noising Process**: Gradually adding Gaussian noise to an image until it becomes pure noise.")
            lines.append("2. **Reverse Denoising Process**: Training a U-Net neural network to predict and remove noise step-by-step.")

            lines.append("\n#### 2. Latent Space Efficiency (Latent Diffusion)")
            lines.append("Instead of running diffusion directly in high-dimensional pixel space ($H \\times W \\times C$), **Latent Diffusion Models (LDMs)** operate in a compressed latent space via an autoencoder, reducing computation by over 10x.")

            lines.append("\n#### 3. Key arXiv References")
            for p in papers[:2]:
                lines.append(f"- **{p['title']}** ([arXiv:{p['id']}]({p['link']}))")

        elif "rlhf" in q_lower or "instructgpt" in q_lower or "alignment" in q_lower:
            lines.append("#### 1. Alignment Methodology")
            lines.append("Reinforcement Learning from Human Feedback (RLHF) aligns Large Language Models with human preferences through 3 main stages:")
            lines.append("1. **Supervised Fine-Tuning (SFT)**: Fine-tuning baseline LLM on high-quality instruction demonstrations.")
            lines.append("2. **Reward Model Training**: Training a classifier on human pairwise preference comparisons.")
            lines.append("3. **PPO Optimization**: Optimizing the SFT policy via Proximal Policy Optimization (PPO) with KL-divergence penalties to prevent policy drift.")

            lines.append("\n#### 2. Key arXiv References")
            for p in papers[:2]:
                lines.append(f"- **{p['title']}** ([arXiv:{p['id']}]({p['link']}))")

        elif "flashattention" in q_lower or "sram" in q_lower or "io" in q_lower:
            lines.append("#### 1. Hardware IO Bottlenecks in Transformers")
            lines.append("Standard self-attention materializes the $N \\times N$ attention matrix in GPU High-Bandwidth Memory (HBM), causing slow memory read/write cycles.")

            lines.append("\n#### 2. The FlashAttention Innovation")
            lines.append("**FlashAttention** uses GPU SRAM tiling and online softmax re-normalization to compute exact attention in blocks without writing intermediate $N \\times N$ matrices to HBM. This yields up to 3x speedups and enables 64k+ context windows.")

        else:
            lines.append(f"Analyzing computer science research query regarding **'{question}'**.")
            lines.append("\n#### Key Relevant arXiv Research Papers:")
            for p in papers:
                lines.append(f"- **[{p['title']}]({p['link']})** (arXiv:{p['id']}) — *{', '.join(p['categories'])}*")
                lines.append(f"  > *\"{p['abstract'][:200]}...\"*")

        return "\n".join(lines)
