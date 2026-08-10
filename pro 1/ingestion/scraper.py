import logging
import re
from typing import List, Dict, Optional
from datetime import datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config import config

logger = logging.getLogger(__name__)


def fetch_url(url: str) -> Optional[str]:
    try:
        resp = requests.get(
            url,
            timeout=config.request_timeout,
            headers={"User-Agent": config.user_agent},
        )
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return None


def extract_text(html: str, source_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    chunks = chunk_text(cleaned)
    return [f"[Source: {source_url}]\n{chunk}" for chunk in chunks]


def chunk_text(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = []
    current_len = 0
    for sent in sentences:
        sent_len = len(sent)
        if current_len + sent_len > config.chunk_size and current:
            chunks.append(" ".join(current))
            overlap = []
            overlap_len = 0
            for s in reversed(current):
                if overlap_len + len(s) > config.chunk_overlap:
                    break
                overlap.insert(0, s)
                overlap_len += len(s)
            current = overlap
            current_len = overlap_len
        current.append(sent)
        current_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def scrape_source(source: Dict) -> List[Dict]:
    url = source["url"]
    logger.info(f"Scraping {url}")
    html = fetch_url(url)
    if not html:
        return []
    chunks = extract_text(html, url)
    domain = urlparse(url).netloc
    metadatas = []
    for chunk in chunks:
        metadatas.append({
            "source": url,
            "domain": domain,
            "title": source.get("title", domain),
            "scraped_at": datetime.now().isoformat(),
        })
    return list(zip(chunks, metadatas))
