"""Command-line tool that scrapes Bolivia Verifica verifications and stores them in Qdrant."""

import sys

import requests
from bs4 import BeautifulSoup
from qdrant_client import QdrantClient

from src.db.article import Verification
from src.db.store import ChunkStore

BASE_URL = "https://boliviaverifica.bo"
QDRANT_URL = "http://localhost:6333"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def collect(session: requests.Session, page_count: int) -> list[Verification]:
    """Collect verifications from the listing pages.

    Args:
        session: HTTP session used to fetch the pages.
        page_count: Maximum number of listing pages to scan; stops earlier
            when a page has no articles.

    Returns:
        The collected verifications, in listing order, without duplicates.
    """
    verifications: list[Verification] = []
    seen_urls: set[str] = set()
    for page in range(1, page_count + 1):
        urls = article_urls_on(session, page)
        if not urls:
            break
        for url in urls:
            if url in seen_urls:
                continue
            seen_urls.add(url)
            verifications.append(Verification.from_html(session.get(url).text, url))
    return verifications


def article_urls_on(session: requests.Session, page: int) -> list[str]:
    """Extract the article URLs from one listing page."""
    html = session.get(f"{BASE_URL}/ultimas-verificaciones/page/{page}/").text
    soup = BeautifulSoup(html, "html.parser")
    return [str(link["href"]) for link in soup.select("article h3 a[href]")]


def run(page_count: int, client: QdrantClient, session: requests.Session | None = None) -> None:
    """Collect verifications, store their chunks and print a summary.

    Args:
        page_count: Maximum number of listing pages to scan.
        client: Qdrant client that holds the stored chunks.
        session: HTTP session; a browser-like one is created when omitted.
    """
    session = session or requests.Session()
    session.headers["User-Agent"] = BROWSER_USER_AGENT
    verifications = collect(session, page_count)
    chunks = [chunk for verification in verifications for chunk in verification.chunks()]
    stored = ChunkStore(client).store(chunks)
    print(f"Recolectadas: {len(verifications)} verificaciones · Almacenados: {stored} chunks")


def main() -> None:
    """Entry point: scrape and store against the local Qdrant."""
    page_count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    run(page_count, QdrantClient(QDRANT_URL))


if __name__ == "__main__":
    main()
