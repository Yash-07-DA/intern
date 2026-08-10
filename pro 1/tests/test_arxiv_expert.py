import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from arxiv_expert.dataset import ArxivDataset
from arxiv_expert.extractor import ArxivInformationExtractor
from arxiv_expert.summarizer import ArxivPaperSummarizer
from arxiv_expert.explainer import ArxivConceptExplainer
from arxiv_expert.visualizer import ArxivConceptVisualizer


class TestArxivExpertBot(unittest.TestCase):

    def setUp(self):
        self.dataset = ArxivDataset()
        self.extractor = ArxivInformationExtractor()
        self.summarizer = ArxivPaperSummarizer()
        self.explainer = ArxivConceptExplainer(self.dataset)
        self.visualizer = ArxivConceptVisualizer()

    def test_dataset_search(self):
        results = self.dataset.search_papers("Attention Transformer", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertIn("Attention Is All You Need", [r["title"] for r in results])

    def test_information_extractor(self):
        paper = self.dataset.papers[0]  # Attention Is All You Need
        meta = self.extractor.extract_paper_metadata(paper)
        self.assertIn("Self-Attention Mechanism", meta["concepts"])
        self.assertIn("Transformer Architecture", meta["concepts"])

    def test_paper_summarizer(self):
        paper = self.dataset.papers[0]
        summary = self.summarizer.generate_summary(paper)
        self.assertEqual(summary["title"], "Attention Is All You Need")
        self.assertIn("objective", summary["summary_sections"])
        self.assertIn("contribution", summary["summary_sections"])

    def test_explainer_and_followup_memory(self):
        # Turn 1
        res1 = self.explainer.answer_query("Explain Self-Attention mathematically")
        self.assertGreater(len(res1["matched_papers"]), 0)
        self.assertEqual(res1["history_depth"], 1)

        # Turn 2: Follow-up question
        res2 = self.explainer.answer_query("How does it scale with sequence length?")
        self.assertEqual(res2["history_depth"], 2)
        self.assertIn("Turn 1", res2["explanation"])

    def test_visualizer_graph_generation(self):
        graph = self.visualizer.generate_concept_graph_data(self.dataset.papers)
        self.assertGreater(graph["total_nodes"], 4)
        self.assertGreater(graph["total_edges"], 4)


if __name__ == "__main__":
    unittest.main()
