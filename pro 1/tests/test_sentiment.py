import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentiment.analyzer import SentimentAnalyzer


class TestSentimentAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = SentimentAnalyzer()

    def test_positive_sentiment(self):
        res = self.analyzer.analyze_sentiment("This feature is amazing and very helpful, thank you!")
        self.assertIn(res["category"], ["POSITIVE", "ENTHUSIASTIC"])
        self.assertGreater(res["compound_score"], 0.2)

    def test_frustrated_sentiment(self):
        res = self.analyzer.analyze_sentiment("I am extremely frustrated with this error, it is completely wrong!")
        self.assertEqual(res["category"], "FRUSTRATED")
        self.assertLess(res["compound_score"], 0.0)
        self.assertIn("Empathetic", res["adaptive_guidance"]["tone"])

    def test_neutral_sentiment(self):
        res = self.analyzer.analyze_sentiment("What is the resolution of this chest x-ray?")
        self.assertEqual(res["category"], "NEUTRAL")

    def test_csat_trend_tracking(self):
        self.analyzer.analyze_sentiment("I hate this issue, it failed completely")
        trend1 = self.analyzer.get_conversation_csat_trend()

        self.analyzer.analyze_sentiment("Oh wait, this fixed it! This is brilliant, thank you!")
        trend2 = self.analyzer.get_conversation_csat_trend()

        self.assertGreater(trend2["csat_score"], trend1["csat_score"])
        self.assertIn("Improving", trend2["trajectory"])


if __name__ == "__main__":
    unittest.main()
