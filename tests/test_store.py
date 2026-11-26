import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.db.article import Verification
from src.db.store import ChunkStore

ARTICLE_HTML = """
<html><body>
<h1 class="entry-title">Titulo de prueba</h1>
<ul class="cat-links"><li class="meta-category"><a href="/category/falso/">Falso</a></li></ul>
<span class="item-metadata posts-date"><a href="/2026/11/18/">18-11-2026</a></span>
<div class="entry-content"><p>Primera linea.</p><p>Segunda linea.</p></div>
</body></html>
"""

ARTICLE_URL = "https://boliviaverifica.bo/2026/11/18/titulo-de-prueba/"


class FakeEmbeddings(Embeddings):
    """Returns a fixed vector for any text without loading a model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


@pytest.fixture
def store():
    return ChunkStore(QdrantClient(":memory:"), FakeEmbeddings())


@pytest.fixture
def chunks():
    return Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()


def test_store_chunks_is_idempotent_by_url(store, chunks):
    """Re-storing the same chunks does not create duplicate points.

    Given a store holding the chunks of one article, storing the same
    chunks a second time replaces the previous points instead of adding
    new ones, so the total count stays equal to the original chunk count.
    """
    store.store(chunks)
    store.store(chunks)

    assert store.count() == len(chunks)
