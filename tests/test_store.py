import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.db.article import Article
from src.db.store import ChunkStore

ARTICLE_POST = {
    "title": {"rendered": "Titulo de prueba"},
    "content": {"rendered": "<p>Primera linea.</p><p>Segunda linea.</p>"},
    "date": "2026-11-18T09:00:00",
    "link": "https://www.umss.edu.bo/titulo-de-prueba/",
    "categories": [4],
}

ARTICLE_URL = "https://www.umss.edu.bo/titulo-de-prueba/"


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
    return Article.from_post(ARTICLE_POST, category="Noticias").chunks()


def test_store_chunks_is_idempotent_by_url(store, chunks):
    """Re-storing the same chunks does not create duplicate points.

    Given a store holding the chunks of one article, storing the same
    chunks a second time replaces the previous points instead of adding
    new ones, so the total count stays equal to the original chunk count.
    """
    store.store(chunks)
    store.store(chunks)

    assert store.count() == len(chunks)
