"""Tests of the date filter applied by the retriever factory."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.agents.agentic.date_range import DateRange
from src.agents.factory import build_retriever
from src.db.store import ChunkStore


class FakeEmbeddings(Embeddings):
    """Fixed vectors, so the only difference between documents is their date."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 383


def make_store() -> ChunkStore:
    """In-memory store holding one recent and one old article chunk."""
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbeddings())
    store.vector_store.add_documents(
        [
            Document(
                page_content="noticia reciente",
                metadata={
                    "title": "Reciente",
                    "category": "Noticias",
                    "published": "2026-09-18",
                    "url": "https://www.umss.edu.bo/reciente/",
                },
            ),
            Document(
                page_content="noticia antigua",
                metadata={
                    "title": "Antigua",
                    "category": "Noticias",
                    "published": "2022-03-04",
                    "url": "https://www.umss.edu.bo/antigua/",
                },
            ),
        ],
        ids=["11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"],
    )
    return store


def test_retriever_with_a_window_returns_only_that_period():
    """A chosen window excludes chunks published outside it."""
    store = make_store()

    found = build_retriever(store.vector_store, DateRange.from_text("2026")).invoke("noticias")

    assert [doc.page_content for doc in found] == ["noticia reciente"]


def test_retriever_without_a_window_keeps_all_periods():
    """No window means the ordinary top-k retrieval over the whole corpus."""
    store = make_store()

    found = build_retriever(store.vector_store).invoke("noticias")

    assert {doc.page_content for doc in found} == {"noticia reciente", "noticia antigua"}
