import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medquad.retriever import MedQuADRetriever
from medquad.ner import MedicalNER

# Page Configuration
st.set_page_config(
    page_title="MedQuAD Medical Q&A Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium UI
st.markdown("""
<style>
    /* Dark Glassmorphism Styling */
    .stApp {
        background-color: #0b0f19;
        color: #f8fafc;
    }
    
    .med-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.8));
        padding: 24px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        margin-bottom: 24px;
    }
    
    .med-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    
    .med-sub {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 4px;
    }
    
    /* Entity Badge Highlights */
    .med-badge {
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
        display: inline-block;
        margin: 2px;
    }
    
    .med-disease {
        background: rgba(56, 189, 248, 0.18);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
    }
    
    .med-symptom {
        background: rgba(244, 63, 94, 0.18);
        color: #f43f5e;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    
    .med-treatment {
        background: rgba(52, 211, 153, 0.18);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.4);
    }
    
    .med-diagnostic {
        background: rgba(168, 85, 247, 0.18);
        color: #a855f7;
        border: 1px solid rgba(168, 85, 247, 0.4);
    }
    
    /* Q&A Response Cards */
    .qa-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(12px);
    }
    
    .qa-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        font-size: 0.8rem;
    }
    
    .source-tag {
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        padding: 4px 10px;
        border-radius: 20px;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_retriever():
    return MedQuADRetriever()


retriever = get_retriever()
ner = MedicalNER()

# Header Section
st.markdown("""
<div class="med-header">
    <div class="med-title">🩺 MedQuAD Medical Q&A AI Assistant</div>
    <div class="med-sub">NIH / NLM Medical Knowledge Base Retrieval & Clinical Entity Recognition</div>
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Controls & Filters")

    cat_filter = st.selectbox(
        "Medical Category Filter:",
        ["All Categories", "Symptoms", "Treatment", "Causes", "Diagnosis", "Prevention", "Complications"]
    )

    top_k = st.slider("Top Answer Matches:", min_value=1, max_value=5, value=3)

    st.markdown("---")
    st.header("❓ Sample Medical Questions")

    samples = [
        "What are the symptoms of Type 2 Diabetes?",
        "How is Essential Hypertension treated?",
        "What are the early signs of Alzheimer's Disease?",
        "How is Malignant Melanoma diagnosed?",
        "What are the symptoms of a Migraine attack?",
        "What causes Asthma flare-ups?"
    ]

    selected_sample = None
    for sample in samples:
        if st.button(sample, use_container_width=True):
            selected_sample = sample

    st.markdown("---")
    st.markdown("### 📊 Dataset Stats")
    st.info(f"Loaded **{len(retriever.corpus_items)}** MedQuAD NIH Q&A entries across major clinical domains.")

# Input Query Logic
user_query = st.chat_input("Ask a medical question (e.g. 'What are the symptoms of Diabetes?')...")

# Handle sample button click
if selected_sample:
    user_query = selected_sample

# Chat / Results Rendering
if user_query:
    st.subheader(f"🔍 Question Analysis: *\"{user_query}\"*")

    # 1. Medical Entity Extraction on User Query
    q_entities = ner.extract_entities(user_query)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🩺 Diseases Detected", len(q_entities["diseases"]))
    with col2:
        st.metric("🤒 Symptoms Detected", len(q_entities["symptoms"]))
    with col3:
        st.metric("💊 Treatments Detected", len(q_entities["treatments"]))
    with col4:
        st.metric("🔬 Diagnostics Detected", len(q_entities["diagnostics_anatomy"]))

    # Entity Chips Display
    if q_entities["total_count"] > 0:
        chips_html = ""
        for d in q_entities["diseases"]:
            chips_html += f'<span class="med-badge med-disease">Disease: {d.title()}</span>'
        for s in q_entities["symptoms"]:
            chips_html += f'<span class="med-badge med-symptom">Symptom: {s.title()}</span>'
        for t in q_entities["treatments"]:
            chips_html += f'<span class="med-badge med-treatment">Treatment: {t.title()}</span>'
        for diag in q_entities["diagnostics_anatomy"]:
            chips_html += f'<span class="med-badge med-diagnostic">Diagnostic/Anatomy: {diag.title()}</span>'

        st.markdown(f"**Extracted Entities:** {chips_html}", unsafe_allow_html=True)
    st.markdown("---")

    # 2. Perform Retrieval
    results = retriever.search(user_query, top_k=top_k, category_filter=cat_filter)

    if results:
        st.subheader(f"💡 MedQuAD Answers ({len(results)} Relevant Matches)")

        for i, res in enumerate(results, 1):
            with st.container():
                st.markdown(f"### Match #{i}: {res['focus_disease']} ({res['category']})")

                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.markdown(f"**Matched MedQuAD Question:** *\"{res['question']}\"*")
                with col_b:
                    st.progress(res["relevancy_score"], text=f"{res['confidence_pct']}% Relevancy")

                # Display Annotated Medical Answer
                annotated_ans = ner.annotate_text(res["answer"])
                st.markdown(f"**Answer:** {annotated_ans}", unsafe_allow_html=True)

                # Entities breakdown sidebar within card
                ans_ner = res["answer_entities"]
                if ans_ner["total_count"] > 0:
                    with st.expander("🔬 Medical Entity Recognition Breakdown"):
                        e_col1, e_col2, e_col3 = st.columns(3)
                        with e_col1:
                            if ans_ner["diseases"]:
                                st.write("**Diseases:**", ", ".join([d.title() for d in ans_ner["diseases"]]))
                        with e_col2:
                            if ans_ner["symptoms"]:
                                st.write("**Symptoms:**", ", ".join([s.title() for s in ans_ner["symptoms"]]))
                        with e_col3:
                            if ans_ner["treatments"]:
                                st.write("**Treatments:**", ", ".join([t.title() for t in ans_ner["treatments"]]))

                st.caption(f"📌 **Source Dataset:** {res['source']} | **Entry ID:** {res['id']}")
                st.markdown("---")
    else:
        st.warning("No matching MedQuAD entries found for your query. Try broadening your terms or resetting category filters.")

# Disclaimer Footer
st.markdown("---")
st.warning("⚠️ **Medical Disclaimer:** This chatbot uses the NIH MedQuAD dataset for educational and informational question-answering only. It does not provide clinical diagnosis or treatment advice. Always consult a qualified healthcare professional.")
