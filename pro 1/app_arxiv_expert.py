import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arxiv_expert.dataset import ArxivDataset
from arxiv_expert.extractor import ArxivInformationExtractor
from arxiv_expert.summarizer import ArxivPaperSummarizer
from arxiv_expert.explainer import ArxivConceptExplainer
from arxiv_expert.visualizer import ArxivConceptVisualizer

# Page Configuration
st.set_page_config(
    page_title="arXiv CS Domain Expert AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism Theme
st.markdown("""
<style>
    .stApp {
        background-color: #070a12;
        color: #f8fafc;
    }
    .header-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.85));
        padding: 24px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        margin-bottom: 20px;
    }
    .header-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(to right, #38bdf8, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .header-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 4px;
    }
    .paper-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
        backdrop-filter: blur(12px);
    }
    .cat-badge {
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.3);
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_components():
    ds = ArxivDataset()
    ext = ArxivInformationExtractor()
    sum_eng = ArxivPaperSummarizer()
    exp_eng = ArxivConceptExplainer(ds)
    viz = ArxivConceptVisualizer()
    return ds, ext, sum_eng, exp_eng, viz


dataset, extractor, summarizer, explainer, visualizer = load_components()

# Header Banner
st.markdown("""
<div class="header-box">
    <div class="header-title">🔬 arXiv Computer Science Domain Expert AI</div>
    <div class="header-sub">Scientific Paper Intelligence, Information Extraction, Technical Summarization & Concept Graphs</div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Paper Search & Index",
    "💬 Expert Concept Explainer",
    "📄 Research Paper Summarizer",
    "🌐 Concept Relationship Graph"
])

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ arXiv CS Filters")
    subfield_filter = st.selectbox(
        "Subfield Category:",
        ["All Subfields", "cs.CL", "cs.LG", "cs.CV", "cs.AI", "cs.NE"]
    )

    st.markdown("---")
    st.markdown("### 📊 Corpus Metrics")
    st.info(f"Loaded **{len(dataset.papers)}** baseline computer science research papers across **{len(dataset.get_all_categories())}** subfield categories.")

    st.markdown("---")
    if st.button("🗑️ Clear Conversation Memory", use_container_width=True):
        explainer.clear_history()
        st.success("Follow-up memory cleared!")

# TAB 1: PAPER SEARCH
with tab1:
    st.subheader("🔍 Search Scientific Papers")
    search_query = st.text_input("Enter search keywords (e.g. 'Transformer Attention', 'Diffusion', 'RLHF', 'GNN')...", value="Attention Transformer")

    matched_papers = dataset.search_papers(search_query, category_filter=subfield_filter, top_k=6)

    st.markdown(f"Found **{len(matched_papers)}** matching research papers:")

    for p in matched_papers:
        meta = extractor.extract_paper_metadata(p)
        cats_badges = "".join([f'<span class="cat-badge">{c}</span>' for c in p['categories']])

        with st.container():
            st.markdown(f"""
            <div class="paper-card">
                <h3>{p['title']} <span style="font-size:0.8rem; color:#818cf8;">(arXiv:{p['id']})</span></h3>
                <p style="font-size:0.82rem; color:#94a3b8;"><strong>Authors:</strong> {', '.join(p['authors'][:4])}{' et al.' if len(p['authors']) > 4 else ''} | <strong>Published:</strong> {p['published']}</p>
                <div style="margin-bottom:8px;">{cats_badges}</div>
                <p style="font-size:0.9rem; line-height:1.5;">{p['abstract']}</p>
                <p style="font-size:0.8rem; color:#fbbf24;"><strong>Extracted Concepts:</strong> {', '.join(meta['concepts'])}</p>
                <a href="{p['link']}" target="_blank" style="color:#38bdf8; text-decoration:none; font-weight:600; font-size:0.85rem;">🔗 Read Full Paper on arXiv.org →</a>
            </div>
            """, unsafe_allow_html=True)

# TAB 2: CONCEPT EXPLAINER
with tab2:
    st.subheader("💬 Domain Expert Concept Explainer & Follow-up Q&A")
    st.caption("Ask complex computer science questions. The assistant maintains conversation memory to answer multi-turn follow-up queries.")

    # Preset Question Chips
    col_q1, col_q2, col_q3 = st.columns(3)
    preset_q = None
    with col_q1:
        if st.button("💡 Explain Self-Attention mathematically", use_container_width=True):
            preset_q = "Explain Self-Attention mathematically"
    with col_q2:
        if st.button("💡 How do Latent Diffusion Models work?", use_container_width=True):
            preset_q = "How do Latent Diffusion Models work?"
    with col_q3:
        if st.button("💡 What is RLHF and PPO alignment?", use_container_width=True):
            preset_q = "What is RLHF and PPO alignment?"

    user_q = st.chat_input("Ask a complex CS question (e.g. 'How does FlashAttention optimize memory IO?')...")
    if preset_q:
        user_q = preset_q

    # Render History
    if explainer.conversation_history:
        st.markdown("### 📜 Multi-Turn Discussion History")
        for turn in explainer.conversation_history:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.markdown(turn["explanation"])

    # Process New Query
    if user_q:
        with st.chat_message("user"):
            st.write(user_q)

        with st.spinner("Analyzing computer science literature & generating explanation..."):
            res = explainer.answer_query(user_q)

        with st.chat_message("assistant"):
            st.markdown(res["explanation"])
            st.info(f"Retained context depth: {res['history_depth']} turn(s). You can now ask follow-up questions!")

# TAB 3: PAPER SUMMARIZER
with tab3:
    st.subheader("📄 1-Click Research Paper Summarizer")
    st.caption("Select a paper to generate a 4-part structured technical summary (Objective, Novelty, Methodology, Key Results).")

    paper_titles = [p["title"] for p in dataset.papers]
    selected_title = st.selectbox("Select Research Paper:", paper_titles)

    target_paper = next((p for p in dataset.papers if p["title"] == selected_title), dataset.papers[0])

    if st.button("✨ Generate Structured Technical Summary", use_container_width=True):
        summary = summarizer.generate_summary(target_paper)

        st.markdown(f"## {summary['title']}")
        st.markdown(f"**Authors:** {summary['authors']} | **Published:** {summary['published']} | **Categories:** {', '.join(summary['categories'])}")
        st.markdown(f"**Primary Paradigm:** `{summary['paradigm']}`")

        sec = summary["summary_sections"]

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("### 🎯 1. Core Objective & Problem Statement")
            st.info(sec["objective"])

            st.markdown("### ⚙️ 3. Methodology & Algorithmic Design")
            st.write(sec["methodology"])

        with col_s2:
            st.markdown("### 💡 2. Novel Architectural Contribution")
            st.success(sec["contribution"])

            st.markdown("### 📈 4. Key Empirical Results & Impact")
            st.warning(sec["results"])

# TAB 4: CONCEPT GRAPH
with tab4:
    st.subheader("🌐 Concept Relationship & Paper Network Graph")
    st.caption("Interactive visualization mapping subfield category hubs, research paper nodes, and core technical concepts.")

    graph_data = visualizer.generate_concept_graph_data(dataset.papers)

    col_g1, col_g2, col_g3 = st.columns(3)
    with col_g1:
        st.metric("Total Graph Nodes", graph_data["total_nodes"])
    with col_g2:
        st.metric("Total Concept Edges", graph_data["total_edges"])
    with col_g3:
        st.metric("Subfield Hubs", 4)

    # Render Visual HTML Canvas
    graph_html = visualizer.render_html_graph(graph_data)
    st.components.v1.html(graph_html, height=480)

    # Node Details Table
    with st.expander("📋 View Detailed Network Node Index"):
        st.dataframe(graph_data["nodes"], use_container_width=True)
