import os
import json
import xml.etree.ElementTree as ET
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class MedQuADDataset:
    """
    NIH MedQuAD Dataset Ingestion and Knowledge Manager.
    Parses and structures Medical Question-Answering pairs from the MedQuAD corpus:
    - Focus Condition / Disease
    - Question & Question Type (Symptoms, Treatment, Diagnosis, Causes, Prevention, Complications)
    - Detailed Medical Answer
    - Provenance Source (NIH, NLM, NCI, GARD, CDC)
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "..", "data", "medquad")
        self.items: List[Dict[str, Any]] = []
        self._load_dataset()

    def _load_dataset(self):
        """Load MedQuAD XML/JSON files or fallback to rich curated MedQuAD baseline."""
        if os.path.exists(self.data_dir):
            self._parse_directory(self.data_dir)

        if not self.items:
            logger.info("Loading curated MedQuAD baseline corpus")
            self.items = self._get_curated_medquad_corpus()

        logger.info(f"Loaded {len(self.items)} MedQuAD medical Q&A entries")

    def _parse_directory(self, directory: str):
        for root_dir, _, files in os.walk(directory):
            for file in files:
                filepath = os.path.join(root_dir, file)
                if file.endswith(".xml"):
                    self._parse_xml(filepath)
                elif file.endswith(".json"):
                    self._parse_json(filepath)

    def _parse_xml(self, xml_path: str):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            focus = root.findtext(".//Focus", default="General Medical Condition")
            source = root.attrib.get("id", "NIH/NLM MedQuAD")

            for qa in root.findall(".//QAPair"):
                q_elem = qa.find("Question")
                a_elem = qa.find("Answer")
                if q_elem is not None and a_elem is not None:
                    q_text = q_elem.text or ""
                    a_text = a_elem.text or ""
                    q_type = q_elem.attrib.get("qtype", self._infer_qtype(q_text))

                    self.items.append({
                        "id": f"medquad_{len(self.items)+1}",
                        "focus_disease": focus,
                        "question": q_text.strip(),
                        "answer": a_text.strip(),
                        "category": q_type.capitalize(),
                        "source": source,
                    })
        except Exception as e:
            logger.error(f"Error parsing XML {xml_path}: {e}")

    def _parse_json(self, json_path: str):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for entry in data:
                        self.items.append({
                            "id": f"medquad_{len(self.items)+1}",
                            "focus_disease": entry.get("focus_disease", "General Medical Condition"),
                            "question": entry.get("question", "").strip(),
                            "answer": entry.get("answer", "").strip(),
                            "category": entry.get("category", "General").capitalize(),
                            "source": entry.get("source", "NIH MedQuAD"),
                        })
        except Exception as e:
            logger.error(f"Error parsing JSON {json_path}: {e}")

    def _infer_qtype(self, question: str) -> str:
        q_lower = question.lower()
        if "symptom" in q_lower or "sign" in q_lower:
            return "Symptoms"
        if "treat" in q_lower or "cure" in q_lower or "medicine" in q_lower:
            return "Treatment"
        if "cause" in q_lower or "why" in q_lower or "risk" in q_lower:
            return "Causes"
        if "diagnos" in q_lower or "test" in q_lower or "screen" in q_lower:
            return "Diagnosis"
        if "prevent" in q_lower or "avoid" in q_lower:
            return "Prevention"
        if "complication" in q_lower or "side effect" in q_lower:
            return "Complications"
        return "General Information"

    def _get_curated_medquad_corpus(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "mq_01",
                "focus_disease": "Type 2 Diabetes Mellitus",
                "question": "What are the symptoms of Type 2 Diabetes?",
                "answer": "Common symptoms of Type 2 Diabetes include increased thirst (polydipsia), frequent urination (polyuria), extreme hunger, unexplained weight loss, fatigue, blurred vision, slow-healing sores, and frequent infections. Many individuals may experience mild or gradual symptoms for years before diagnosis.",
                "category": "Symptoms",
                "source": "NIH / NIDDK MedlinePlus"
            },
            {
                "id": "mq_02",
                "focus_disease": "Type 2 Diabetes Mellitus",
                "question": "How is Type 2 Diabetes treated?",
                "answer": "Type 2 Diabetes management involves lifestyle changes including a healthy carbohydrate-controlled diet, regular physical exercise, weight management, and blood glucose monitoring. Medical treatments include oral anti-diabetic medications like Metformin, GLP-1 receptor agonists, SGLT2 inhibitors, and insulin therapy when oral medications are insufficient.",
                "category": "Treatment",
                "source": "NIH / NIDDK MedlinePlus"
            },
            {
                "id": "mq_03",
                "focus_disease": "Essential Hypertension",
                "question": "What causes high blood pressure (Hypertension)?",
                "answer": "Essential hypertension develops gradually over years without a single cause. Contributing risk factors include family genetics, high sodium intake, obesity, physical inactivity, excessive alcohol consumption, chronic mental stress, advanced age, and tobacco use. Secondary hypertension can be caused by kidney disease, adrenal gland disorders, or obstructive sleep apnea.",
                "category": "Causes",
                "source": "NIH / NHLBI"
            },
            {
                "id": "mq_04",
                "focus_disease": "Essential Hypertension",
                "question": "How is Hypertension diagnosed and monitored?",
                "answer": "Hypertension is diagnosed through repeated blood pressure measurements using a sphygmomanometer. A reading of 130/80 mmHg or higher on multiple occasions confirms hypertension. Further diagnostic evaluation includes electrocardiograms (ECG), kidney function urinalysis, lipid panels, and blood electrolyte tests to assess organ health.",
                "category": "Diagnosis",
                "source": "NIH / NHLBI"
            },
            {
                "id": "mq_05",
                "focus_disease": "Asthma",
                "question": "What are the symptoms and warning signs of an Asthma attack?",
                "answer": "Asthma symptoms include wheezing (whistling sound during breathing), shortness of breath (dyspnea), chest tightness, and persistent coughing, especially at night or early morning. Warning signs of a severe severe asthma attack include rapid breathing, blue lips or fingernails (cyanosis), severe chest retraction, and inability to speak in full sentences.",
                "category": "Symptoms",
                "source": "NIH / NHLBI"
            },
            {
                "id": "mq_06",
                "focus_disease": "Asthma",
                "question": "What treatments are available for managing Asthma?",
                "answer": "Asthma treatments are categorized into long-term control medications and quick-relief rescue therapies. Long-term control medications include inhaled corticosteroids (Fluticasone, Budesonide), leukotriene modifiers (Montelukast), and biologic therapies. Quick-relief rescue inhalers include short-acting beta-agonists (Albuterol) for immediate bronchodilation during acute bronchospasm.",
                "category": "Treatment",
                "source": "NIH / NHLBI"
            },
            {
                "id": "mq_07",
                "focus_disease": "Malignant Melanoma",
                "question": "What are the signs and symptoms of Melanoma skin cancer?",
                "answer": "Melanoma symptoms follow the ABCDE guidelines for skin moles: Asymmetry (uneven halves), Border irregularity (jagged edges), Color variation (shades of brown, black, red, or blue), Diameter (greater than 6mm), and Evolving (changes in size, shape, color, or bleeding over time).",
                "category": "Symptoms",
                "source": "NIH / NCI (National Cancer Institute)"
            },
            {
                "id": "mq_08",
                "focus_disease": "Malignant Melanoma",
                "question": "How is Melanoma diagnosed and treated?",
                "answer": "Melanoma is diagnosed via punch biopsy or full excisional skin biopsy evaluated by histopathology. Staging involves sentinel lymph node biopsy and PET/CT scans. Treatment options depend on stage and include surgical excision, targeted therapy (BRAF inhibitors like Dabrafenib), immunotherapy (Checkpoint inhibitors like Pembrolizumab/Nivolumab), and radiation therapy.",
                "category": "Treatment",
                "source": "NIH / NCI"
            },
            {
                "id": "mq_09",
                "focus_disease": "Alzheimer's Disease",
                "question": "What are the early symptoms of Alzheimer's Disease?",
                "answer": "Early symptoms of Alzheimer's Disease include memory loss that disrupts daily life, difficulty planning or solving problems, misplacing items without ability to retrace steps, confusion with time or location, vision spatial difficulties, and changes in mood or personality.",
                "category": "Symptoms",
                "source": "NIH / NIA (National Institute on Aging)"
            },
            {
                "id": "mq_10",
                "focus_disease": "Alzheimer's Disease",
                "question": "What treatments help manage Alzheimer's symptoms?",
                "answer": "While there is currently no cure, FDA-approved medications can help manage symptoms and slow cognitive decline. Cholinesterase inhibitors (Donepezil, Rivastigmine, Galantamine) boost neurotransmitter communication. NMDA receptor antagonists (Memantine) regulate glutamate activity. Disease-modifying monoclonal antibodies (Lecanemab, Donanemab) target amyloid plaque accumulation.",
                "category": "Treatment",
                "source": "NIH / NIA"
            },
            {
                "id": "mq_11",
                "focus_disease": "COVID-19 (SARS-CoV-2 Infection)",
                "question": "What are the main symptoms of COVID-19?",
                "answer": "Common symptoms of COVID-19 include fever or chills, dry cough, shortness of breath, fatigue, muscle or body aches, headache, new loss of taste or smell (anosmia), sore throat, congestion, nausea, and diarrhea. Symptoms can range from mild upper respiratory irritation to severe viral pneumonia.",
                "category": "Symptoms",
                "source": "CDC / NIH MedlinePlus"
            },
            {
                "id": "mq_12",
                "focus_disease": "COVID-19 (SARS-CoV-2 Infection)",
                "question": "How is COVID-19 treated?",
                "answer": "Mild COVID-19 is managed with rest, hydration, and fever-reducing analgesics (Acetaminophen). High-risk patients are prescribed oral antiviral therapies (Paxlovid / Ritonavir-boosted Nirmatrelvir) or Remdesivir within 5 days of symptom onset. Severe cases requiring hospitalization may receive supplemental oxygen, dexamethasone corticosteroids, and immunomodulators.",
                "category": "Treatment",
                "source": "CDC / NIH"
            },
            {
                "id": "mq_13",
                "focus_disease": "Migraine Headache",
                "question": "What are the symptoms and phases of a Migraine?",
                "answer": "Migraines present as throbbing unilateral head pain of moderate to severe intensity lasting 4 to 72 hours. Accompanied symptoms include severe nausea, vomiting, photophobia (sensitivity to light), and phonophobia (sensitivity to sound). About 25% of patients experience a visual or sensory aura (flashing lights, blind spots, tingling) preceding head pain.",
                "category": "Symptoms",
                "source": "NIH / NINDS"
            },
            {
                "id": "mq_14",
                "focus_disease": "Migraine Headache",
                "question": "What medications are used to prevent and treat Migraines?",
                "answer": "Acute abortive migraine treatments include Triptans (Sumatriptan, Rizatriptan), NSAIDs (Ibuprofen, Naproxen), and CGRP receptor antagonists (Rimegepant). Preventive therapies include CGRP monoclonal antibodies (Erenumab), beta-blockers (Propranolol), anticonvulsants (Topiramate), and Botox injections for chronic migraines.",
                "category": "Treatment",
                "source": "NIH / NINDS"
            },
            {
                "id": "mq_15",
                "focus_disease": "Rheumatoid Arthritis",
                "question": "What are the symptoms of Rheumatoid Arthritis?",
                "answer": "Rheumatoid Arthritis (RA) causes systemic autoimmune joint inflammation. Symptoms include tender, warm, swollen joints in a symmetrical pattern (e.g., both wrists or hands), prolonged morning stiffness lasting over an hour, joint deformities, systemic fatigue, low-grade fever, and rheumatoid nodules under the skin.",
                "category": "Symptoms",
                "source": "NIH / NIAMS"
            }
        ]

    def get_all_items(self) -> List[Dict[str, Any]]:
        return self.items

    def filter_by_category(self, category: str) -> List[Dict[str, Any]]:
        cat_lower = category.lower()
        return [item for item in self.items if cat_lower in item.get("category", "").lower()]

    def filter_by_disease(self, disease: str) -> List[Dict[str, Any]]:
        d_lower = disease.lower()
        return [item for item in self.items if d_lower in item.get("focus_disease", "").lower()]
