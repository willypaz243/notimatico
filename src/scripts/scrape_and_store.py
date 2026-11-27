"""Command-line tool that scrapes Bolivia Verifica verifications and stores them in Qdrant."""

import sys

import requests
from qdrant_client import QdrantClient

from src.agents.factory import build_embeddings, build_sparse_embeddings
from src.config import get_settings
from src.db.store import ChunkStore
from src.scripts.lib.scraper import Scraper


def run(page_count: int, store: ChunkStore, session: requests.Session | None = None) -> None:
    """Collect verifications, store their chunks and print a summary.

    Args:
        page_count: Maximum number of listing pages to scan.
        store: Chunk store that receives the scraped chunks.
        session: HTTP session; a browser-like one is created when omitted.
    """
    scraper = Scraper(session)
    verifications = scraper.scrape(page_count)
    chunks = [chunk for verification in verifications for chunk in verification.chunks()]
    stored = store.store(chunks)
    print(f"Recolectadas: {len(verifications)} verificaciones · Almacenados: {stored} chunks")


def main() -> None:
    """Entry point: assemble the dependencies and scrape against the configured Qdrant."""
    page_count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    store = ChunkStore(
        QdrantClient(get_settings().qdrant.url),
        build_embeddings(),
        build_sparse_embeddings(),
    )
    run(page_count, store)


if __name__ == "__main__":
    main()
