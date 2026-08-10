import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from medquad.dataset import MedQuADDataset
from medquad.ner import MedicalNER
from medquad.retriever import MedQuADRetriever


class TestMedQuADChatbot(unittest.TestCase):

    def setUp(self):
        self.dataset = MedQuADDataset()
        self.ner = MedicalNER()
        self.retriever = MedQuADRetriever(self.dataset)

    def test_dataset_loading(self):
        items = self.dataset.get_all_items()
        self.assertGreaterEqual(len(items), 10)
        first = items[0]
        self.assertIn("focus_disease", first)
        self.assertIn("question", first)
        self.assertIn("answer", first)
        self.assertIn("category", first)

    def test_medical_ner_extraction(self):
        text = "Type 2 Diabetes causes polydipsia and polyuria. Metformin and Insulin are common treatments."
        entities = self.ner.extract_entities(text)

        self.assertIn("type 2 diabetes", entities["diseases"])
        self.assertIn("polydipsia", entities["symptoms"])
        self.assertIn("polyuria", entities["symptoms"])
        self.assertIn("metformin", entities["treatments"])
        self.assertIn("insulin", entities["treatments"])

    def test_retriever_query(self):
        results = self.retriever.search("What are the symptoms of Diabetes?", top_k=2)
        self.assertGreater(len(results), 0)
        top = results[0]
        self.assertEqual(top["focus_disease"], "Type 2 Diabetes Mellitus")
        self.assertGreater(top["relevancy_score"], 0.3)

    def test_retriever_treatment_query(self):
        results = self.retriever.search("How is Asthma treated?", top_k=2)
        self.assertGreater(len(results), 0)
        top = results[0]
        self.assertEqual(top["focus_disease"], "Asthma")


if __name__ == "__main__":
    unittest.main()
