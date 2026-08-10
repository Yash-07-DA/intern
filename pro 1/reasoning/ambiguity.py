import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class AmbiguityDetector:
    """
    Evaluates visual and textual queries for potential ambiguity, missing spatial references,
    domain mismatches, and underspecified requests.
    """

    SPATIAL_PRONOUNS = ["this", "that", "it", "here", "there", "the object", "the corner", "the top one", "the bottom one"]

    def analyze_ambiguity(
        self,
        question: str,
        visual_analysis: Optional[Dict[str, Any]],
        conversation_history: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        question_lower = question.lower().strip()

        ambiguity_reasons = []
        clarification_options = []
        score = 0.0

        # Check 1: Vague spatial pronouns without active context
        has_spatial_ref = any(p in question_lower for p in self.SPATIAL_PRONOUNS)
        has_active_visual_target = False
        if conversation_history:
            last_msg = conversation_history[-1]
            if last_msg.get("selected_target") or last_msg.get("visual_analysis"):
                has_active_visual_target = True

        if has_spatial_ref and not has_active_visual_target and visual_analysis:
            score += 0.5
            ambiguity_reasons.append("Query uses demonstrative pronouns ('this'/'that') without specifying a target visual region.")
            detected_objs = visual_analysis.get("detected_objects", [])
            for obj in detected_objs[:3]:
                clarification_options.append(f"Do you mean the {obj['label']}?")

        # Check 2: Extremely short/vague query
        words = question_lower.split()
        if len(words) <= 2 and question_lower not in ["/stats", "/update", "/sources", "/help"]:
            score += 0.35
            ambiguity_reasons.append("Very short or underspecified prompt.")
            if visual_analysis:
                domain = visual_analysis.get("domain", "image")
                clarification_options.append(f"Provide a full structural summary of this {domain}.")
                clarification_options.append(f"Extract all key OCR numbers and figures.")
                clarification_options.append(f"Identify potential anomalies or key findings.")

        # Check 3: Visual & Domain Mismatch
        if visual_analysis:
            domain = visual_analysis.get("domain", "").lower()
            if "xray" in domain or "medical" in domain:
                if any(w in question_lower for w in ["invoice", "dollar", "price", "profit", "living room", "bedroom"]):
                    score += 0.6
                    ambiguity_reasons.append(f"Query concepts mismatch detected visual content domain ({visual_analysis.get('domain')}).")
                    clarification_options.append("Analyze cardiac & pulmonary structures in this chest X-Ray.")
                    clarification_options.append("Check for costophrenic angle clarity.")
            elif "blueprint" in domain:
                if any(w in question_lower for w in ["patient", "x-ray", "tax", "revenue"]):
                    score += 0.6
                    ambiguity_reasons.append(f"Query concepts mismatch architectural blueprint domain.")
                    clarification_options.append("Calculate total square footage of living & bedroom areas.")
                    clarification_options.append("Verify wall positioning and room dimensions.")
            elif "chart" in domain:
                if any(w in question_lower for w in ["lungs", "ribs", "bedroom", "kitchen"]):
                    score += 0.6
                    ambiguity_reasons.append(f"Query concepts mismatch financial chart domain.")
                    clarification_options.append("Analyze Q3 revenue growth performance.")
                    clarification_options.append("Compare Q1 through Q4 revenue trajectory.")

        is_ambiguous = score >= 0.5

        return {
            "is_ambiguous": is_ambiguous,
            "ambiguity_score": round(min(score, 1.0), 2),
            "reasons": ambiguity_reasons,
            "clarification_options": clarification_options[:4],
        }
