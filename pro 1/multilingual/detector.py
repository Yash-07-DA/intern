import re
import logging
from typing import Dict, List, Any, Tuple

logger = logging.getLogger(__name__)


class LanguageDetector:
    """
    Automatic Multilingual & Code-Switching Identification Engine.
    Detects input text language across 5 primary target languages:
    - English (en)
    - Spanish (es - Español)
    - French (fr - Français)
    - German (de - Deutsch)
    - Hindi (hi - हिन्दी / Hinglish)
    """

    LANG_MARKERS = {
        "en": [
            "what", "how", "why", "where", "which", "symptoms", "treatment", "diagnosis",
            "disease", "summary", "this", "that", "with", "for", "from", "the", "and",
            "thanks", "hello", "please"
        ],
        "es": [
            "qué", "que", "cuáles", "cuales", "cómo", "como", "dónde", "donde", "por qué",
            "síntomas", "tratamiento", "diagnóstico", "enfermedad", "resumen", "esta", "este",
            "para", "con", "por", "del", "las", "los", "una", "uno", "gracias", "hola", "por favor"
        ],
        "fr": [
            "qu'est-ce", "que", "quels", "quelles", "comment", "où", "pourquoi",
            "symptômes", "traitement", "diagnostic", "maladie", "cette", "ce", "dans", "avec",
            "pour", "sur", "des", "les", "une", "un", "merci", "bonjour", "s'il vous plaît"
        ],
        "de": [
            "was", "wie", "welche", "welcher", "wo", "warum", "symptome", "behandlung",
            "diagnose", "krankheit", "zusammenfassung", "dieses", "diese", "mit", "für",
            "auf", "aus", "das", "die", "der", "ein", "eine", "danke", "hallo", "bitte"
        ],
        "hi": [
            "क्या", "कैसे", "कहाँ", "क्यों", "लक्षण", "इलाज", "बीमारी", "उपचार", "धन्यवाद",
            "नमस्ते", "कृपया", "kya", "kaise", "kahan", "kyun", "lakshan", "ilaj", "beemari"
        ]
    }

    LANG_NAMES = {
        "en": {"name": "English", "flag": "🇬🇧", "iso": "en"},
        "es": {"name": "Spanish (Español)", "flag": "🇪🇸", "iso": "es"},
        "fr": {"name": "French (Français)", "flag": "🇫🇷", "iso": "fr"},
        "de": {"name": "German (Deutsch)", "flag": "🇩🇪", "iso": "de"},
        "hi": {"name": "Hindi (हिन्दी)", "flag": "🇮🇳", "iso": "hi"},
    }

    def detect_language(self, text: str) -> Dict[str, Any]:
        """Detect primary language and code-switching markers in input text."""
        text_lower = text.lower().strip()

        scores = {"en": 0.2, "es": 0, "fr": 0, "de": 0, "hi": 0}

        # Check Unicode script for Devanagari Hindi
        if re.search(r'[\u0900-\u097F]', text):
            scores["hi"] += 5.0

        for lang, markers in self.LANG_MARKERS.items():
            for m in markers:
                if re.search(r'\b' + re.escape(m) + r'\b', text_lower):
                    scores[lang] += 1.2

        # Determine dominant language
        detected_lang = max(scores, key=scores.get)
        max_score = scores[detected_lang]

        if max_score <= 0.2:
            detected_lang = "en"

        # Check for mixed-language / code-switching
        detected_langs = [l for l, s in scores.items() if s >= 1.0]
        is_code_switched = len(detected_langs) > 1

        lang_info = self.LANG_NAMES.get(detected_lang, self.LANG_NAMES["en"])

        return {
            "iso": detected_lang,
            "name": lang_info["name"],
            "flag": lang_info["flag"],
            "confidence": round(min(0.7 + max_score * 0.1, 0.99), 2),
            "is_code_switched": is_code_switched,
            "detected_languages": detected_langs if detected_langs else [detected_lang]
        }
