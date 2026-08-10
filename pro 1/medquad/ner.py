import re
import logging
from typing import Dict, List, Any, Set, Tuple

logger = logging.getLogger(__name__)


class MedicalNER:
    """
    Medical Entity Recognition (NER) Engine.
    Identifies, extracts, and annotates key medical entities across 5 clinical categories:
    - Diseases & Pathological Conditions
    - Clinical Symptoms & Signs
    - Pharmacological Treatments & Medications
    - Diagnostic Procedures & Anatomical Structures
    - Environmental & Genetic Risk Factors
    """

    DISEASES = [
        "type 2 diabetes", "diabetes mellitus", "diabetes", "hypertension", "high blood pressure",
        "asthma", "melanoma", "skin cancer", "alzheimer's disease", "alzheimer's", "dementia",
        "covid-19", "sars-cov-2", "migraine", "headache", "rheumatoid arthritis", "arthritis",
        "pneumonia", "bronchospasm", "cancer", "kidney disease", "sleep apnea", "heart failure"
    ]

    SYMPTOMS = [
        "polydipsia", "polyuria", "thirst", "frequent urination", "weight loss", "fatigue",
        "blurred vision", "sores", "wheezing", "shortness of breath", "dyspnea", "chest tightness",
        "coughing", "cough", "cyanosis", "chest retraction", "fever", "chills", "body aches",
        "headache", "anosmia", "loss of taste", "sore throat", "nausea", "diarrhea", "throbbing head pain",
        "photophobia", "phonophobia", "aura", "flashing lights", "joint swelling", "morning stiffness",
        "asymmetry", "mole", "bleeding", "memory loss", "confusion"
    ]

    TREATMENTS = [
        "metformin", "glp-1", "sglt2", "insulin", "sphygmomanometer", "corticosteroids",
        "fluticasone", "budesonide", "montelukast", "albuterol", "beta-agonists", "inhalers",
        "biopsy", "braf inhibitors", "dabrafenib", "immunotherapy", "pembrolizumab", "nivolumab",
        "radiation therapy", "donepezil", "rivastigmine", "galantamine", "memantine", "lecanemab",
        "donanemab", "acetaminophen", "paxlovid", "nirmatrelvir", "remdesivir", "dexamethasone",
        "triptans", "sumatriptan", "rizatriptan", "nsaids", "ibuprofen", "naproxen", "cgrp",
        "rimegepant", "erenumab", "propranolol", "topiramate", "botox", "chemotherapy"
    ]

    DIAGNOSTICS_ANATOMY = [
        "sphygmomanometer", "electrocardiogram", "ecg", "urinalysis", "lipid panel",
        "biopsy", "sentinel node", "pet scan", "ct scan", "mri", "blood pressure",
        "lungs", "pulmonary fields", "cardiac silhouette", "clavicles", "ribcage", "skin",
        "brain", "neurotransmitter", "glutamate", "amyloid plaque", "joints", "wrists"
    ]

    RISK_FACTORS = [
        "genetics", "family history", "sodium", "obesity", "inactivity", "alcohol",
        "stress", "age", "tobacco", "smoking", "uv radiation", "sun exposure"
    ]

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract medical entities categorized by entity type."""
        text_lower = text.lower()

        found_diseases = self._match_terms(text_lower, self.DISEASES)
        found_symptoms = self._match_terms(text_lower, self.SYMPTOMS)
        found_treatments = self._match_terms(text_lower, self.TREATMENTS)
        found_diagnostics = self._match_terms(text_lower, self.DIAGNOSTICS_ANATOMY)
        found_risks = self._match_terms(text_lower, self.RISK_FACTORS)

        return {
            "diseases": sorted(list(found_diseases)),
            "symptoms": sorted(list(found_symptoms)),
            "treatments": sorted(list(found_treatments)),
            "diagnostics_anatomy": sorted(list(found_diagnostics)),
            "risk_factors": sorted(list(found_risks)),
            "total_count": len(found_diseases) + len(found_symptoms) + len(found_treatments) + len(found_diagnostics) + len(found_risks)
        }

    def annotate_text(self, text: str) -> str:
        """Annotate recognized medical entities with HTML badges for rich UI rendering."""
        annotated = text
        entities = self.extract_entities(text)

        # Apply HTML span highlights (longest terms first to avoid partial replacement)
        all_matches: List[Tuple[str, str]] = []
        for d in entities["diseases"]:
            all_matches.append((d, "disease"))
        for s in entities["symptoms"]:
            all_matches.append((s, "symptom"))
        for t in entities["treatments"]:
            all_matches.append((t, "treatment"))
        for diag in entities["diagnostics_anatomy"]:
            all_matches.append((diag, "diagnostic"))

        all_matches.sort(key=lambda x: len(x[0]), reverse=True)

        replaced_spans: Set[str] = set()
        for term, etype in all_matches:
            if term in replaced_spans:
                continue
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            badge_class = f"med-badge med-{etype}"
            replacement = f'<span class="{badge_class}">{term.title()}</span>'
            annotated = pattern.sub(replacement, annotated)
            replaced_spans.add(term)

        return annotated

    def _match_terms(self, text_lower: str, term_list: List[str]) -> Set[str]:
        found = set()
        for term in term_list:
            if re.search(r'\b' + re.escape(term) + r'\b', text_lower):
                found.add(term)
        return found
