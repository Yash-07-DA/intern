# 🌟 AURA — Multi-Modal AI Reasoning Engine & Domain Expert Suite

> An enterprise-grade AI Assistant platform combining multi-modal visual reasoning, MedQuAD medical Q&A with clinical entity recognition, arXiv computer science research paper intelligence, real-time sentiment adaptation, and cross-lingual multilingual context retention.

---

## 🚀 Key System Features

### 👁️ 1. Multi-Modal Vision & Reasoning Engine (`vision/` & `reasoning/`)
- **Visual Content Analysis**: Automatically extracts spatial bounding boxes `[x, y, w, h]`, OCR text regions with confidence scores, HSL color palettes, and domain scene classifications (Medical X-Ray, Architecture Blueprint, Financial Chart, Commercial Invoice).
- **Interactive Canvas Viewport**: Drag-and-drop image upload viewport with toggleable bounding box highlights and OCR overlays.
- **Ambiguity Detection**: Detects spatial pronoun ambiguity ("this", "that", "in the corner") and domain concept mismatches; generates interactive clarification prompts.
- **Evidence Validator**: Cross-checks generated factual claims against visual coordinate bounds and vector knowledge chunks, computing factual confidence scores (0% - 100%).

### 🩺 2. MedQuAD Medical Q&A Chatbot (`medquad/`)
- **NIH MedQuAD Knowledge Base**: Ingests structured NIH MedQuAD Q&A pairs covering *Symptoms*, *Treatment*, *Causes*, *Diagnosis*, *Prevention*, and *Complications*.
- **5-Category Medical Entity Recognition (NER)**: Extracts and highlights clinical entities with inline HTML badge rendering:
  - 🩺 **Diseases & Conditions** (*Diabetes, Hypertension, Asthma, Melanoma, Alzheimer's, COVID-19, Migraine*)
  - 🤒 **Symptoms & Signs** (*Polydipsia, Polyuria, Dyspnea, Wheezing, Anosmia, Photophobia*)
  - 💊 **Treatments & Medications** (*Metformin, Insulin, Albuterol, Fluticasone, Pembrolizumab, Sumatriptan*)
  - 🔬 **Diagnostics & Anatomy** (*Biopsy, ECG, Sphygmomanometer, PET/CT Scan, Lungs*)
  - ⚠️ **Risk Factors** (*Genetics, High Sodium, UV Exposure, Tobacco*)
- **Hybrid Retrieval Engine**: Integrates ChromaDB dense vector embeddings (`all-MiniLM-L6-v2`) with TF-IDF keyword indexing.
- **Streamlit Medical App**: Live interactive Streamlit UI on `http://localhost:8501`.

### 🔬 3. arXiv Computer Science Domain Expert (`arxiv_expert/`)
- **arXiv CS Paper Corpus**: Covers computer science subfields `cs.CL`, `cs.LG`, `cs.CV`, `cs.AI`, and `cs.NE` (*Attention Is All You Need, GPT-3, Stable Diffusion, ViT, InstructGPT/RLHF, LLaMA, Graph Neural Networks, FlashAttention*).
- **NLP Information Extraction**: Extracts mathematical formulations ($\text{Attention}(Q,K,V) = \text{softmax}(QK^T / \sqrt{d_k})V$), algorithmic paradigms, and benchmark metrics (*ImageNet*, *GLUE*, *HumanEval*, *MMLU*).
- **4-Part Technical Paper Summarizer**: Generates structured summaries (*1. Objective*, *2. Novelty*, *3. Methodology*, *4. Results*).
- **Multi-Turn Concept Explainer**: Answers complex queries and maintains conversation memory for multi-turn follow-up questions.
- **Concept Network Visualizer**: Interactive network graph mapping subfield hubs, paper nodes, and concept connections.
- **Streamlit 4-Tab Dashboard**: Live interactive Streamlit app on `http://localhost:8502`.

### 😀 4. Sentiment Analysis & Adaptive Emotion Policy (`sentiment/`)
- **Real-Time Emotion Classifier**: Evaluates valence compound polarity (-1.0 to +1.0) and categorizes user messages into 5 emotional states:
  - 😀 **Positive** (*Satisfied*)
  - 🌟 **Enthusiastic** (*Delighted*)
  - 😐 **Neutral** (*Informational*)
  - 😟 **Negative** (*Dissatisfied*)
  - 🚨 **Frustrated / Urgent** (*High Urgency*)
- **Empathetic De-escalation Policy**: Injects de-escalation prefixes for negative/frustrated users (*"I understand your frustration, and I am here to help resolve this immediately."*).
- **CSAT Trajectory Tracker**: Tracks turn-by-turn sentiment velocity (*Improving 📈*, *Declining 📉*, *Stable ➡️*) and CSAT scores (0-100).

### 🌐 5. Multilingual Conversation Engine (`multilingual/`)
- **5-Language Automatic Identification (LID)**: Supports **English (en)**, **Spanish (es)**, **French (fr)**, **German (de)**, and **Hindi (hi)**.
- **Code-Switching Parser**: Handles mixed-language user inputs (e.g. *"What are the symptoms de la enfermedad en español?"*).
- **Cross-Lingual Context Retention**: Preserves conversation history, visual bounding box entities, and sentiment state across language switches.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[User Input: Text / Image / Multilingual Query] --> B[Language Identification: en, es, fr, de, hi]
    B --> C[Sentiment & Emotion Analyzer]
    C --> D[Visual Feature Processor & Bounding Box Inspector]
    D --> E[Hybrid Vector Store: ChromaDB + all-MiniLM-L6-v2]
    E --> F[Multi-Stage Cognitive Reasoning Engine]
    F --> G1[MedQuAD Medical Retriever & Clinical NER]
    F --> G2[arXiv CS Summarizer & Concept Explainer]
    G1 --> H[Response & Grounding Validator]
    G2 --> H
    H --> I1[AURA Web Dashboard - Port 8000]
    H --> I2[MedQuAD Streamlit App - Port 8501]
    H --> I3[arXiv CS Streamlit App - Port 8502]
```

---

## 📁 Repository Directory Structure

```
pro 1/
├── config.py                 # Central configuration (DB paths, model names, API ports)
├── main.py                   # Main FastAPI REST server & CLI launcher
├── scheduler.py              # Background update scheduler for vector ingestion
├── requirements.txt          # Python dependencies manifest
├── app_streamlit.py          # MedQuAD Medical Chatbot Streamlit UI
├── app_arxiv_expert.py       # arXiv CS Science Expert Streamlit UI
│
├── vision/                   # Multi-Modal Visual Analysis
│   └── processor.py          # Bounding boxes, OCR regions, colors, domain classification
│
├── reasoning/                # Cognitive Reasoning & Validation
│   ├── engine.py             # Multi-stage cognitive reasoning pipeline
│   ├── ambiguity.py          # Spatial pronoun ambiguity & clarification detector
│   └── validator.py          # Factual evidence & visual grounding validator
│
├── sentiment/                # Emotion & Sentiment Analysis
│   └── analyzer.py           # Polarity scoring, 5-class emotion classifier & CSAT tracker
│
├── multilingual/             # Cross-Lingual Multilingual Support
│   ├── detector.py           # 5-Language automatic detection & code-switching parser
│   └── translator.py         # Cross-lingual intent normalizer & heading translator
│
├── medquad/                  # MedQuAD Medical Q&A Subsystem
│   ├── dataset.py            # NIH MedQuAD Q&A corpus loader & category parser
│   ├── ner.py                # 5-Category clinical NER engine (Diseases, Symptoms, Treatments)
│   └── retriever.py          # Hybrid vector + TF-IDF medical retriever
│
├── arxiv_expert/             # arXiv Computer Science Expert Subsystem
│   ├── dataset.py            # arXiv CS research paper dataset manager
│   ├── extractor.py          # NLP Information extraction for math & algorithms
│   ├── summarizer.py         # 4-Part technical research paper summarizer
│   ├── explainer.py          # Multi-turn concept explainer & follow-up Q&A engine
│   └── visualizer.py         # Interactive concept network topology graph visualizer
│
├── web/                      # AURA Main Web Application
│   ├── index.html            # Semantic HTML5 glassmorphic structure
│   ├── styles.css            # Custom CSS custom properties, micro-animations & badges
│   ├── app.js                # Frontend SPA controller & canvas bounding box overlay engine
│   └── assets/               # Generated scenario visual demonstration assets
│
└── tests/                    # Unit Test Suite (100% Pass Rate)
    ├── test_multimodal.py    # Vision processor & reasoning tests
    ├── test_medquad.py       # MedQuAD dataset, NER & retriever tests
    ├── test_arxiv_expert.py  # arXiv paper search, summarizer & explainer tests
    ├── test_sentiment.py     # Sentiment classification & CSAT trend tests
    └── test_multilingual.py  # Multilingual LID & code-switching tests
```

---

## 💻 Installation & Setup Guide

### 1. Prerequisites
Ensure you have **Python 3.10 or higher** installed on your system.

### 2. Install Dependencies
Install all required packages via `pip`:
```bash
pip install chromadb sentence-transformers requests beautifulsoup4 schedule rich fastapi uvicorn pillow streamlit scikit-learn
```

---

## 🏃 Running the Applications

### Mode A: Launch AURA Web App & REST API Server (Port 8000)
Runs the main FastAPI REST server and serves the modern glassmorphism web dashboard:
```bash
python main.py --mode api
```
- **Web Dashboard**: [http://localhost:8000/](http://localhost:8000/)
- **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### Mode B: Launch MedQuAD Medical Streamlit Chatbot (Port 8501)
Runs the specialized NIH MedQuAD Medical Q&A Chatbot with Clinical NER:
```bash
streamlit run app_streamlit.py --server.port 8501
```
- **Medical Dashboard**: [http://localhost:8501/](http://localhost:8501/)

### Mode C: Launch arXiv CS Expert Streamlit Dashboard (Port 8502)
Runs the arXiv Computer Science Domain Expert with paper search, 4-part summaries, and concept graphs:
```bash
streamlit run app_arxiv_expert.py --server.port 8502
```
- **arXiv Expert Dashboard**: [http://localhost:8502/](http://localhost:8502/)

---

## 🧪 Running Unit Tests

Run the complete test suite across all subsystems:
```bash
python -m unittest discover tests
```

Or run individual test files:
```bash
python -m unittest tests/test_multimodal.py
python -m unittest tests/test_medquad.py
python -m unittest tests/test_arxiv_expert.py
python -m unittest tests/test_sentiment.py
python -m unittest tests/test_multilingual.py
```

---

## 📑 License & Acknowledgments

- **NIH MedQuAD Dataset**: Courtesy of [Abachaa et al., NLM / NIH](https://github.com/abachaa/MedQuAD).
- **arXiv Dataset**: Courtesy of [Cornell University / Kaggle arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv).
- **ChromaDB & Sentence Transformers**: Powered by open-source vector search and embedding models.
