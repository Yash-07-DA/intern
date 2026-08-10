import json
import logging
import threading
import time
from datetime import datetime
from typing import List, Dict

import schedule

from config import config
from ingestion.vector_store import VectorStore
from ingestion.scraper import scrape_source

logger = logging.getLogger(__name__)


def load_sources() -> List[Dict]:
    try:
        with open(config.sources_file, "r") as f:
            data = json.load(f)
            return data.get("sources", [])
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning(f"Could not load sources: {e}")
        return []


def run_update(vector_store: VectorStore) -> Dict:
    sources = load_sources()
    if not sources:
        logger.info("No sources configured, skipping update")
        return {"status": "skipped", "reason": "no sources", "total_added": 0}

    total_added = 0
    results = []
    for source in sources:
        try:
            chunk_meta_pairs = scrape_source(source)
            if chunk_meta_pairs:
                chunks, metadatas = zip(*chunk_meta_pairs)
                added = vector_store.add_documents(list(chunks), list(metadatas))
                total_added += added
                results.append({"source": source["url"], "chunks_added": added, "status": "ok"})
            else:
                results.append({"source": source["url"], "chunks_added": 0, "status": "empty"})
        except Exception as e:
            logger.exception(f"Failed to process source {source['url']}")
            results.append({"source": source["url"], "chunks_added": 0, "status": f"error: {e}"})

    summary = {
        "status": "completed",
        "timestamp": datetime.now().isoformat(),
        "total_added": total_added,
        "sources_processed": len(results),
        "details": results,
    }
    logger.info(f"Update complete: {total_added} chunks added from {len(results)} sources")
    return summary


class UpdateScheduler:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self._running = False
        self._thread = None
        self._last_summary = {}

    def start(self, run_initial: bool = False):
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        interval = config.update_interval_hours
        schedule.every(interval).hours.do(self._job)
        logger.info(f"Scheduler started (interval: {interval}h)")
        if run_initial:
            self._job()

    def stop(self):
        self._running = False
        logger.info("Scheduler stopped")

    def _job(self):
        logger.info("Scheduled update triggered")
        self._last_summary = run_update(self.vector_store)

    def _run_loop(self):
        while self._running:
            schedule.run_pending()
            time.sleep(60)

    def get_last_summary(self):
        return self._last_summary
