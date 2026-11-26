import io
from contextlib import redirect_stdout

import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.db.store import ChunkStore
from src.scripts import scrape_and_store

ARTICLE_A = """
<html><body>
<h1 class="entry-title">Primera verificacion</h1>
<ul class="cat-links"><li class="meta-category"><a href="/category/falso/">Falso</a></li></ul>
<span class="item-metadata posts-date"><a href="/2026/11/18/">18-11-2026</a></span>
<div class="entry-content"><p>Texto A uno.</p><p>Texto A dos.</p></div>
</body></html>
"""

ARTICLE_B = """
<html><body>
<h1 class="entry-title">Segunda verificacion</h1>
<ul class="cat-links">
<li class="meta-category"><a href="/category/verdadero/">Verdadero</a></li>
</ul>
<span class="item-metadata posts-date"><a href="/2026/11/17/">17-11-2026</a></span>
<div class="entry-content"><p>Texto B uno.</p><p>Texto B dos.</p></div>
</body></html>
"""

LISTING_PAGE_1 = """
<html><body>
<article>
<h3><a href="https://boliviaverifica.bo/primera-verificacion/">Primera verificacion</a></h3>
</article>
<article>
<h3><a href="https://boliviaverifica.bo/segunda-verificacion/">Segunda verificacion</a></h3>
</article>
</body></html>
"""

EMPTY_PAGE = "<html><body></body></html>"


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeSession:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages
        self.headers: dict[str, str] = {}

    def get(self, url: str):
        return FakeResponse(self.pages[url])


@pytest.fixture
def session():
    return FakeSession(
        {
            "https://boliviaverifica.bo/ultimas-verificaciones/page/1/": LISTING_PAGE_1,
            "https://boliviaverifica.bo/ultimas-verificaciones/page/2/": EMPTY_PAGE,
            "https://boliviaverifica.bo/primera-verificacion/": ARTICLE_A,
            "https://boliviaverifica.bo/segunda-verificacion/": ARTICLE_B,
        }
    )


@pytest.fixture
def client():
    return QdrantClient(":memory:")


class FakeEmbeddings(Embeddings):
    """Returns a fixed vector for any text without loading a model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


def test_run_collect_store_prints_summary(session, client):
    """Running collect and store over a two-article corpus prints the summary.

    Given a listing with two articles (the second page empty), run()
    collects both articles, stores their four chunks and prints a summary
    reporting 2 verifications and 4 chunks.
    """
    buffer = io.StringIO()
    store = ChunkStore(client, FakeEmbeddings())

    with redirect_stdout(buffer):
        scrape_and_store.run(page_count=2, store=store, session=session)

    output = buffer.getvalue()
    assert "2 verificaciones" in output
    assert "4 chunks" in output
