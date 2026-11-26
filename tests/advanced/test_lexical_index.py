"""Tests of the lexical BM25 retriever over stored verification chunks."""

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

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


def make_store(documents_text: list[str], urls: list[str]) -> ChunkStore:
    """In-memory Qdrant collection holding one chunk per given text."""
    chunk_store = ChunkStore(QdrantClient(":memory:"), FakeEmbeddings())
    for text, url in zip(documents_text, urls, strict=True):
        html = ARTICLE_HTML.replace("Primera linea.", text).replace(
            "https://boliviaverifica.bo/2026-11-18/titulo-de-prueba/", ""
        )
        chunk = Verification.from_html(html, url).chunks()[0]
        chunk_store.store([chunk])
    return chunk_store


def test_lexical_retriever_finds_exact_term_in_any_case():
    """Given stored chunks, BM25 ranks the exact-term chunk first, folds case.

    Given four stored chunks where only the first mentions "Evo Morales",
    a build_lexical_index retriever invoked with the term in uppercase
    returns that chunk first: its tokens are lowercased and accent-folded
    before the BM25 comparison. The corpus needs more than two documents
    because raw-Okapi idf zeroes out terms present in half of it.
    """
    store = make_store(
        [
            "Los maestros protestaron durante el gobierno de Evo Morales.",
            "Una verificación sobre la economía nacional.",
            "El precio del pan subió en los mercados de La Paz.",
            "La selección ganó el partido de fútbol en Quito.",
        ],
        [
            "https://boliviaverifica.bo/a/",
            "https://boliviaverifica.bo/b/",
            "https://boliviaverifica.bo/c/",
            "https://boliviaverifica.bo/d/",
        ],
    ).vector_store

    retriever = build_lexical_index(store, k=2)

    results = retriever.invoke("GOBIERNO DE EVO MORALES")

    assert results[0].page_content.startswith("Los maestros")


def test_lexical_retriever_built_from_vector_store_finds_the_chunks():
    """Given stored chunks, the index assembled from the vector store holds them.

    Given an in-memory collection holding the chunks of one article, when
    the lexical retriever is built from the vector store, then searching
    the article text returns its first chunk.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    store = make_store([chunk.text], [ARTICLE_URL]).vector_store

    retriever = build_lexical_index(store, k=1)

    results = retriever.invoke("Primera linea")

    assert results[0].page_content == chunk.text


def test_lexical_retriever_on_empty_store_finds_nothing():
    """Given an empty collection, the lexical retriever returns no documents.

    BM25 has no statistics over an empty corpus, so the factory guard must
    hand back a retriever that answers with an empty list, not a crash.
    """
    store = make_store([], []).vector_store

    retriever = build_lexical_index(store, k=5)

    assert retriever.invoke("cualquier cosa") == []
