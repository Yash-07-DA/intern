import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from multilingual.detector import LanguageDetector
from multilingual.translator import CrossLingualTranslator


class TestMultilingualEngine(unittest.TestCase):

    def setUp(self):
        self.detector = LanguageDetector()
        self.translator = CrossLingualTranslator()

    def test_spanish_detection(self):
        res = self.detector.detect_language("¿Cuáles son los síntomas de la diabetes en este análisis?")
        self.assertEqual(res["iso"], "es")
        self.assertIn("Spanish", res["name"])

    def test_french_detection(self):
        res = self.detector.detect_language("Quels sont les symptômes de la maladie?")
        self.assertEqual(res["iso"], "fr")
        self.assertIn("French", res["name"])

    def test_german_detection(self):
        res = self.detector.detect_language("Was sind die Symptome und Behandlung dieser Krankheit?")
        self.assertEqual(res["iso"], "de")
        self.assertIn("German", res["name"])

    def test_hindi_detection(self):
        res = self.detector.detect_language("मधुमेह के लक्षण और इलाज क्या हैं?")
        self.assertEqual(res["iso"], "hi")
        self.assertIn("Hindi", res["name"])

    def test_code_switching_detection(self):
        res = self.detector.detect_language("What are symptoms de la enfermedad en español?")
        self.assertTrue(res["is_code_switched"])

    def test_query_normalization(self):
        norm = self.translator.normalize_query_to_english("¿cuáles son los síntomas y el tratamiento?")
        self.assertIn("symptoms", norm)
        self.assertIn("treatment", norm)


if __name__ == "__main__":
    unittest.main()
