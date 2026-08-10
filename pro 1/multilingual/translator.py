import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class CrossLingualTranslator:
    """
    Cross-Lingual Intent Normalization & Multilingual Response Engine.
    - Normalizes multilingual queries into unified semantic representations.
    - Translates response sections into Spanish, French, German, and Hindi.
    """

    TRANSLATED_HEADINGS = {
        "es": {
            "visual_analysis": "Análisis Visual",
            "observation_summary": "Resumen de Observación",
            "entities_identified": "Entidades Visuales Identificadas",
            "extracted_text": "Texto y Datos Extraídos (OCR)",
            "cognitive_reasoning": "Razonamiento Cognitivo y Síntesis de Evidencia",
            "confidence": "Confianza",
            "grounding": "Fundamentación Visual"
        },
        "fr": {
            "visual_analysis": "Analyse Visuelle",
            "observation_summary": "Résumé de l'Observation",
            "entities_identified": "Entités Visuelles Identifiées",
            "extracted_text": "Texte et Données Extraits (OCR)",
            "cognitive_reasoning": "Raisonnement Cognitif et Synthèse des Preuves",
            "confidence": "Confiance",
            "grounding": "Ancrage Visuel"
        },
        "de": {
            "visual_analysis": "Visuelle Analyse",
            "observation_summary": "Zusammenfassung der Beobachtung",
            "entities_identified": "Identifizierte Visuelle Entitäten",
            "extracted_text": "Extrahierter Text und Daten (OCR)",
            "cognitive_reasoning": "Kognitive Beweisführung und Synthese",
            "confidence": "Vertrauen",
            "grounding": "Visuelle Verankerung"
        },
        "hi": {
            "visual_analysis": "दृश्य विश्लेषण (Visual Analysis)",
            "observation_summary": "अवलोकन सारांश (Observation Summary)",
            "entities_identified": "पहचाने गए दृश्य तत्व (Identified Entities)",
            "extracted_text": "निकालेंगे पाठ और डेटा (OCR Text)",
            "cognitive_reasoning": "संज्ञानात्मक तर्क और साक्ष्य संश्लेषण (Reasoning & Evidence)",
            "confidence": "विश्वास (Confidence)",
            "grounding": "दृश्य ग्राउंडिंग (Visual Grounding)"
        }
    }

    QUERY_TRANSLATIONS = {
        "sintomas": "symptoms", "síntomas": "symptoms", "tratamiento": "treatment",
        "symptômes": "symptoms", "traitement": "treatment", "symptome": "symptoms",
        "behandlung": "treatment", "lakshan": "symptoms", "ilaj": "treatment",
        "लक्षण": "symptoms", "इलाज": "treatment", "resumen": "summary", "diagnostico": "diagnosis"
    }

    def normalize_query_to_english(self, query: str) -> str:
        """Translate non-English keywords to English for vector search normalization."""
        q_lower = query.lower()
        normalized_words = []
        for word in q_lower.split():
            clean_word = word.strip("?,.!")
            if clean_word in self.QUERY_TRANSLATIONS:
                normalized_words.append(self.QUERY_TRANSLATIONS[clean_word])
            else:
                normalized_words.append(word)
        return " ".join(normalized_words)

    def translate_response_headings(self, markdown_text: str, target_iso: str) -> str:
        """Translate Markdown headings into target language (es, fr, de, hi)."""
        if target_iso == "en" or target_iso not in self.TRANSLATED_HEADINGS:
            return markdown_text

        headings = self.TRANSLATED_HEADINGS[target_iso]
        translated = markdown_text

        translated = translated.replace("### 🔍 Visual Analysis:", f"### 🔍 {headings['visual_analysis']}:")
        translated = translated.replace("**Observation Summary:**", f"**{headings['observation_summary']}:**")
        translated = translated.replace("**Key Visual Entities Identified:**", f"**{headings['entities_identified']}:**")
        translated = translated.replace("**Extracted Text & Data (OCR):**", f"**{headings['extracted_text']}:**")
        translated = translated.replace("### 🧠 Cognitive Reasoning & Evidence Synthesis", f"### 🧠 {headings['cognitive_reasoning']}")

        return translated
