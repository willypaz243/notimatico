"""Tests of the lexical BM25 index over stored verification chunks."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.agents.advanced.lexical import LexicalIndex
from src.agents.factory import build_lexical_index
from src.db.article import Verification
from src.db.store import ChunkStore

ARTICLE_HTML = """
<html><body>
<h1 class="entry-title">Titulo de prueba</h1>
<ul class="cat-links"><li class="meta-category"><a href="/category/falso/">Falso</a></li></ul>
<span class="item-metadata posts-date"><a href="/2026-11-18/">18-11-2026</a></span>
<div class="entry-content"><p>Primera linea.</p><p>Segunda linea.</p></div>
</body></html>
"""
ARTICLE_URL = "https://boliviaverifica.bo/2026-11-18/titulo-de-prueba/"


class FakeEmbeddings(Embeddings):
    """Returns a fixed vector for any text without loading a model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


def make_documents() -> list[Document]:
    """Two chunks where only the first mentions Evo Morales."""
    return [
        Document(
            page_content="Los maestros protestaron durante el gobierno de Evo Morales.",
            metadata={
                "title": "Primera",
                "verdict": "Falso",
                "published": "2026-11-18",
                "url": "https://boliviaverifica.bo/primera/",
            },
        ),
        Document(
            page_content="Una verificación sobre la economía nacional.",
            metadata={
                "title": "Segunda",
                "verdict": "Verdadero",
                "published": "2026-11-17",
                "url": "https://boliviaverifica.bo/segunda/",
            },
        ),
    ]


def test_lexical_index_finds_exact_term():
    """Given two stored chunks, BM25 ranks the one with the exact term first.

    Given chunks where only the first mentions "Evo Morales", searching
    "Evo Morales protestaron" returns that chunk as the best lexical match.
    """
    index = LexicalIndex(make_documents())

    results = index.search("Evo Morales protestaron", k=2)

    assert results[0].page_content.startswith("Los maestros")


def test_lexical_index_built_from_vector_store_finds_the_chunks():
    """Given stored chunks, the index assembled from the vector store holds them.

    Given an in-memory collection holding the chunks of one article, when
    the lexical index is built from the vector store, then searching the
    article text returns its first chunk.
    """
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, FakeEmbeddings())
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    chunk_store.store([chunk])

    index = build_lexical_index(chunk_store.vector_store)

    results = index.search("Primera linea", k=1)

    assert results[0].page_content == chunk.text
