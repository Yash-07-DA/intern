import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from vision.processor import VisionProcessor
from reasoning.ambiguity import AmbiguityDetector
from reasoning.validator import ResponseValidator


class TestMultiModalPipeline(unittest.TestCase):

    def setUp(self):
        self.vision_processor = VisionProcessor()
        self.ambiguity_detector = AmbiguityDetector()
        self.validator = ResponseValidator()
        self.assets_dir = os.path.join(os.path.dirname(__file__), "..", "web", "assets")

    def test_vision_processor_medical(self):
        xray_path = os.path.join(self.assets_dir, "medical_xray.jpg")
        if os.path.exists(xray_path):
            analysis = self.vision_processor.process_image(xray_path, "medical_xray.jpg")
            self.assertEqual(analysis["domain"], "Medical Diagnostic Imaging")
            self.assertGreater(len(analysis["detected_objects"]), 0)
            self.assertGreater(len(analysis["ocr_regions"]), 0)

    def test_vision_processor_blueprint(self):
        blueprint_path = os.path.join(self.assets_dir, "architecture_blueprint.jpg")
        if os.path.exists(blueprint_path):
            analysis = self.vision_processor.process_image(blueprint_path, "architecture_blueprint.jpg")
            self.assertEqual(analysis["domain"], "Architectural Schematic & Blueprint")

    def test_ambiguity_detector_triggers(self):
        # Test vague spatial reference on ambiguity detector
        res = self.ambiguity_detector.analyze_ambiguity(
            "What is this in the corner?",
            {"domain": "medical_xray", "detected_objects": [{"label": "Right Lung Field"}]},
            []
        )
        self.assertTrue(res["is_ambiguous"])
        self.assertGreaterEqual(res["ambiguity_score"], 0.4)

    def test_response_validator(self):
        val = self.validator.validate_response(
            answer="Right Lung Field shows clear pulmonary expansion and Patient ID: PX-88492 is noted.",
            visual_analysis={
                "detected_objects": [{"label": "Right Lung Field", "confidence": 0.95}],
                "ocr_regions": [{"text": "PATIENT ID: PX-88492", "confidence": 0.98}]
            },
            retrieved_chunks=[]
        )
        self.assertGreaterEqual(val["overall_confidence"], 0.8)
        self.assertEqual(val["status"], "VALIDATED")


if __name__ == "__main__":
    unittest.main()
