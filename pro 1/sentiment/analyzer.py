import re
import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Real-Time Customer Sentiment & Emotion Analysis Engine.
    Evaluates valence polarity (-1.0 to +1.0), emotion intensity, and sentiment drivers.
    Classifies user messages into 5 emotional categories:
    - POSITIVE 😀
    - ENTHUSIASTIC 🌟
    - NEUTRAL 😐
    - NEGATIVE 😟
    - FRUSTRATED / URGENT 🚨
    """

    POSITIVE_WORDS = {
        "great", "good", "excellent", "amazing", "awesome", "fantastic", "wonderful",
        "love", "helpful", "thanks", "thank you", "perfect", "brilliant", "happy",
        "impressed", "pleased", "valuable", "superb", "delighted", "kudos"
    }

    NEGATIVE_WORDS = {
        "bad", "terrible", "horrible", "poor", "wrong", "error", "fail", "failed",
        "unhelpful", "useless", "annoying", "hate", "disappointed", "slow", "broken",
        "hard", "difficult", "confused", "frustrated", "frustrating", "issue", "bug"
    }

    FRUSTRATION_INDICATORS = {
        "frustrated", "furious", "urgent", "asap", "immediately", "waste of time",
        "horrible experience", "not working", "completely wrong", "angry", "cancel",
        "fed up", "ridiculous", "fix this"
    }

    def __init__(self):
        self.turn_history: List[Dict[str, Any]] = []

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze text and return sentiment score, category, confidence, and adaptive tone guidance."""
        text_lower = text.lower().strip()
        words = re.findall(r'\b\w+\b', text_lower)

        pos_count = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        frust_count = sum(1 for phrase in self.FRUSTRATION_INDICATORS if phrase in text_lower)

        # Check punctuation signals (exclamation marks, ALL CAPS)
        has_exclamation = "!" in text
        is_caps = len(text) > 6 and text.isupper()

        # Compute sentiment compound score (-1.0 to +1.0)
        total_matched = pos_count + neg_count + (frust_count * 2)
        if total_matched == 0:
            compound_score = 0.0
        else:
            raw_val = pos_count - (neg_count + frust_count * 1.5)
            compound_score = round(max(min(raw_val / max(total_matched, 1), 1.0), -1.0), 2)

        # Classify Sentiment Category
        if frust_count >= 1 or (neg_count >= 2 and (has_exclamation or is_caps)):
            category = "FRUSTRATED"
            emoji = "🚨"
            label = "Frustrated / Urgent"
            confidence = 0.95
        elif compound_score <= -0.25 or neg_count > pos_count:
            category = "NEGATIVE"
            emoji = "😟"
            label = "Negative / Dissatisfied"
            confidence = min(0.75 + (neg_count * 0.1), 0.98)
        elif compound_score >= 0.5 or (pos_count >= 2 and has_exclamation):
            category = "ENTHUSIASTIC"
            emoji = "🌟"
            label = "Enthusiastic / Delighted"
            confidence = 0.96
        elif compound_score >= 0.2 or pos_count > neg_count:
            category = "POSITIVE"
            emoji = "😀"
            label = "Positive / Satisfied"
            confidence = 0.88
        else:
            category = "NEUTRAL"
            emoji = "😐"
            label = "Neutral / Informational"
            confidence = 0.90

        # Guidance Strategy
        adaptive_guidance = self._get_adaptive_guidance(category)

        result = {
            "compound_score": compound_score,
            "category": category,
            "label": label,
            "emoji": emoji,
            "confidence": round(confidence, 2),
            "confidence_pct": int(confidence * 100),
            "pos_hits": pos_count,
            "neg_hits": neg_count,
            "frust_hits": frust_count,
            "adaptive_guidance": adaptive_guidance
        }

        self.turn_history.append(result)
        return result

    def get_conversation_csat_trend(self) -> Dict[str, Any]:
        """Calculate conversation-level CSAT trend trajectory across interaction turns."""
        if not self.turn_history:
            return {"csat_score": 85, "trajectory": "Stable", "csat_label": "Satisfied"}

        avg_score = sum(t["compound_score"] for t in self.turn_history) / len(self.turn_history)

        # Estimate CSAT score out of 100
        csat_score = int(min(max((avg_score + 1.0) * 45 + 10, 20), 100))

        if len(self.turn_history) > 1:
            recent_delta = self.turn_history[-1]["compound_score"] - self.turn_history[0]["compound_score"]
            if recent_delta > 0.2:
                trajectory = "Improving 📈"
            elif recent_delta < -0.2:
                trajectory = "Declining 📉"
            else:
                trajectory = "Stable ➡️"
        else:
            trajectory = "Baseline ➡️"

        if csat_score >= 85:
            csat_label = "Highly Satisfied"
        elif csat_score >= 70:
            csat_label = "Satisfied"
        elif csat_score >= 50:
            csat_label = "Neutral"
        else:
            csat_label = "Needs Attention"

        return {
            "csat_score": csat_score,
            "trajectory": trajectory,
            "csat_label": csat_label,
            "turn_count": len(self.turn_history)
        }

    def _get_adaptive_guidance(self, category: str) -> Dict[str, str]:
        if category == "FRUSTRATED":
            return {
                "tone": "Empathetic, De-escalating, Priority Action",
                "prefix": "I understand your frustration, and I am here to help resolve this immediately.",
                "policy": "Acknowledge inconvenience, present clear step-by-step solutions, offer direct follow-up assistance."
            }
        elif category == "NEGATIVE":
            return {
                "tone": "Supportive, Attentive, Reassuring",
                "prefix": "I appreciate you sharing this concern with me. Let me clarify this right away.",
                "policy": "Acknowledge issue, provide accurate corrective evidence, offer options."
            }
        elif category == "ENTHUSIASTIC":
            return {
                "tone": "Warm, Enthusiastic, Encouraging",
                "prefix": "Thank you for the wonderful feedback! I am delighted to assist you.",
                "policy": "Express genuine appreciation, provide bonus insights, maintain high energy."
            }
        elif category == "POSITIVE":
            return {
                "tone": "Friendly, Helpful, Affirmative",
                "prefix": "Glad to hear that! Here is the information you requested.",
                "policy": "Affirm positive sentiment, deliver clean results, offer next steps."
            }
        else:
            return {
                "tone": "Professional, Direct, Informational",
                "prefix": "",
                "policy": "Deliver concise, structured information directly without unnecessary embellishments."
            }
