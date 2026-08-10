import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from ingestion.vector_store import VectorStore
from chatbot.query_engine import QueryEngine
from scheduler import UpdateScheduler, run_update, load_sources
from vision.processor import VisionProcessor
from medquad.retriever import MedQuADRetriever
from medquad.ner import MedicalNER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("aura_multimodal")


def print_welcome(vector_store, scheduler):
    stats = vector_store.get_stats()
    sources = load_sources()
    print("=" * 60)
    print("       AURA Multi-Modal & MedQuAD Intelligence Engine")
    print("=" * 60)
    print(f"Collection:            {config.collection_name}")
    print(f"Vector Chunks:         {stats['total_chunks']}")
    print(f"Configured Sources:    {len(sources)}")
    print(f"Embedding Model:       {config.embedding_model}")
    print(f"Top-K Retrieval:       {config.top_k}")
    print("=" * 60)
    if scheduler.get_last_summary():
        last = scheduler.get_last_summary()
        print(f"Last update: {last['timestamp']} ({last['total_added']} chunks added)")
    print()


def cli_mode(vector_store, scheduler):
    engine = QueryEngine(vector_store)
    medquad_retriever = MedQuADRetriever()
    print_welcome(vector_store, scheduler)
    print("Interactive Multi-Modal & MedQuAD Medical Chatbot")
    print("Commands: /stats, /update, /sources, /medquad <query>, /quit")
    print()

    while True:
        try:
            question = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        cmd = question.strip()

        if cmd.lower() == "/quit":
            print("Goodbye!")
            break
        elif cmd.lower() == "/stats":
            print_welcome(vector_store, scheduler)
        elif cmd.lower() == "/update":
            print("Updating knowledge base...")
            summary = run_update(vector_store)
            print(f"Update complete: {summary['total_added']} chunks added")
        elif cmd.lower() == "/sources":
            sources = load_sources()
            if sources:
                for i, s in enumerate(sources, 1):
                    print(f"{i}. {s.get('title', '')} | {s['url']}")
            else:
                print("No sources configured")
        elif cmd.lower().startswith("/medquad"):
            med_q = cmd[8:].strip()
            if not med_q:
                med_q = "What are the symptoms of Type 2 Diabetes?"
            results = medquad_retriever.search(med_q, top_k=2)
            print(f"\n--- MedQuAD Medical Results for: '{med_q}' ---")
            for res in results:
                print(f"[{res['focus_disease']} - {res['category']}] ({res['confidence_pct']}% Relevancy)")
                print(f"Q: {res['question']}")
                print(f"A: {res['answer']}\n")
        elif cmd:
            print("Performing reasoning pipeline...")
            result = engine.query(cmd)
            print("\n--- Answer ---")
            print(result["answer"])
            if result.get("retrieved_sources"):
                print(f"\nSources: {', '.join(result['retrieved_sources'])}")
            print()


def api_mode(vector_store, scheduler):
    try:
        from fastapi import FastAPI
        from fastapi.staticfiles import StaticFiles
        from fastapi.responses import FileResponse
        from pydantic import BaseModel
        import uvicorn
    except ImportError:
        print("fastapi and uvicorn required for API mode. Install with: pip install fastapi uvicorn")
        sys.exit(1)

    app = FastAPI(title="AURA Multi-Modal & MedQuAD Medical API", version="2.5.0")
    engine = QueryEngine(vector_store)
    vision_processor = VisionProcessor()
    medquad_retriever = MedQuADRetriever()
    ner = MedicalNER()

    class MultiModalQueryRequest(BaseModel):
        question: str
        image_data: str = None
        filename: str = None
        top_k: int = config.top_k

    class VisualAnalyzeRequest(BaseModel):
        image_data: str
        filename: str = None

    class MedQuADQueryRequest(BaseModel):
        question: str
        top_k: int = 3
        category: str = "All Categories"

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "collection": config.collection_name,
            "mode": "multi-modal + medquad medical",
            "medquad_entries": len(medquad_retriever.corpus_items)
        }

    @app.get("/stats")
    def stats():
        st = engine.stats()
        st["sources_count"] = len(load_sources())
        st["update_interval_hours"] = config.update_interval_hours
        st["last_update"] = scheduler.get_last_summary().get("timestamp", "never")
        st["medquad_entries"] = len(medquad_retriever.corpus_items)
        return st

    @app.post("/api/multimodal/query")
    def multi_modal_query(req: MultiModalQueryRequest):
        return engine.query(
            question=req.question,
            image_data=req.image_data,
            filename=req.filename,
            top_k=req.top_k
        )

    @app.post("/api/multimodal/analyze")
    def analyze_visual(req: VisualAnalyzeRequest):
        return vision_processor.process_image(req.image_data, req.filename)

    @app.post("/api/medquad/query")
    def medquad_query(req: MedQuADQueryRequest):
        results = medquad_retriever.search(req.question, top_k=req.top_k, category_filter=req.category)
        query_ner = ner.extract_entities(req.question)
        return {
            "query": req.question,
            "query_entities": query_ner,
            "category_filter": req.category,
            "match_count": len(results),
            "results": results
        }

    @app.get("/api/medquad/corpus")
    def get_medquad_corpus():
        return {
            "total_items": len(medquad_retriever.corpus_items),
            "items": medquad_retriever.corpus_items
        }

    @app.post("/api/multimodal/reset")
    def reset_context():
        engine.clear_context()
        return {"status": "success", "message": "Multi-modal conversation context reset"}

    @app.get("/sources")
    def list_sources():
        return {"sources": load_sources()}

    # Serve static web interface
    web_dir = os.path.join(os.path.dirname(__file__), "web")
    if os.path.exists(web_dir):
        app.mount("/assets", StaticFiles(directory=os.path.join(web_dir, "assets")), name="assets")
        
        @app.get("/styles.css")
        def get_styles():
            return FileResponse(os.path.join(web_dir, "styles.css"))

        @app.get("/app.js")
        def get_js():
            return FileResponse(os.path.join(web_dir, "app.js"))

        @app.get("/")
        def serve_index():
            return FileResponse(os.path.join(web_dir, "index.html"))

    print(f"AURA Multi-Modal Reasoning Web Interface online at: http://localhost:{config.api_port}")
    print(f"API Documentation available at: http://localhost:{config.api_port}/docs")
    uvicorn.run(app, host=config.api_host, port=config.api_port)


def main():
    parser = argparse.ArgumentParser(description="AURA Multi-Modal & MedQuAD AI Reasoning Assistant")
    parser.add_argument("--mode", choices=["cli", "api", "streamlit"], default="api", help="Run mode (default: api)")
    parser.add_argument("--update-once", action="store_true", help="Run one update cycle then exit")
    parser.add_argument("--reset", action="store_true", help="Reset the vector database")
    args = parser.parse_args()

    vector_store = VectorStore()
    if args.reset:
        vector_store.reset()
        print("Vector store reset complete")

    scheduler = UpdateScheduler(vector_store)

    if args.update_once:
        print("Running one-time update...")
        summary = run_update(vector_store)
        print(f"Update complete: {summary['total_added']} chunks added")
        return

    scheduler.start(run_initial=False)

    if args.mode == "streamlit":
        import subprocess
        subprocess.run(["streamlit", "run", os.path.join(os.path.dirname(__file__), "app_streamlit.py")])
    elif args.mode == "api":
        api_mode(vector_store, scheduler)
    else:
        try:
            cli_mode(vector_store, scheduler)
        finally:
            scheduler.stop()


if __name__ == "__main__":
    main()
