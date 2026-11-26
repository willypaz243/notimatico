"""Tests of the assembled hybrid retriever: ensemble fusion + compression rerank."""

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.agents.factory import build_advanced_retriever, build_lexical_index
from src.db.article import Verification
from src.db.store import ChunkStore
from tests.advanced.test_lexical_index import ARTICLE_HTML

MAESTROS = "Los maestros protestaron durante el gobierno de Evo Morales."
ECONOMIA = "Una verificación sobre la economía nacional."
PAN = "El precio del pan subió en los mercados de La Paz."
FUTBOL = "La selección ganó el partido de fútbol en Quito."


# Each chunk gets its own axis in the configured 384-d space; the query
# vector points at ECONOMIA, so the vector side ranks deterministically and
# the lexical side can add the rest.
def axis(index: int) -> list[float]:
    return [1.0 if position == index else 0.0 for position in range(384)]


VECTORS = {MAESTROS: axis(0), ECONOMIA: axis(1), PAN: axis(2), FUTBOL: axis(3)}
QUERY_VECTOR = axis(1)


class MapEmbeddings(Embeddings):
    """Per-text vectors from a map, with a fixed query vector, no model.

    Unknown texts (the vector store probes dimensionality with a dummy) get
    the zero vector.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [VECTORS.get(text, axis(0)) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return list(QUERY_VECTOR)


def make_store() -> QdrantVectorStore:
    """In-memory Qdrant collection holding the four chunks above."""
    chunk_store = ChunkStore(QdrantClient(":memory:"), MapEmbeddings())
    for index, text in enumerate([MAESTROS, ECONOMIA, PAN, FUTBOL]):
        html = ARTICLE_HTML.replace("Primera linea.", text)
        url = f"https://boliviaverifica.bo/chunk-{index}/"
        chunk_store.store(Verification.from_html(html, url).chunks())
    return chunk_store.vector_store


class FirstNCompressor(BaseDocumentCompressor):
    """Compressor keeping the given order and cutting at top_n."""

    top_n: int = 2

    def compress_documents(self, documents, query, callbacks=None) -> list[Document]:
        return list(documents)[: self.top_n]


def test_hybrid_retriever_finds_the_lexical_only_chunk():
    """Given a vector side that misses the chunk, fusion still delivers it.

    Given four stored chunks where the vector side (k=1, fixed query vector)
    only ever returns the economy chunk, when the assembled retriever answers
    "EVO MORALES", then its results include the maestros chunk, which the
    vector side alone cannot return.
    """
    store = make_store()
    lexical = build_lexical_index(store, k=3)
    retriever = build_advanced_retriever(store, lexical, FirstNCompressor(top_n=10), candidates=1)

    results = retriever.invoke("EVO MORALES")

    vector_only = store.as_retriever(search_kwargs={"k": 1}).invoke("EVO MORALES")
    assert [document.page_content for document in vector_only] == [ECONOMIA]
    assert MAESTROS in [document.page_content for document in results]


def test_hybrid_retriever_returns_a_chunk_found_by_both_sides_once():
    """Given both sides find the economy chunk, fusion returns a single copy.

    Given the vector side and BM25 each returning the economy chunk (as
    separate Document objects), when the assembled retriever answers
    "economia nacional", then exactly one document carries that text.
    """
    store = make_store()
    lexical = build_lexical_index(store, k=3)
    retriever = build_advanced_retriever(store, lexical, FirstNCompressor(top_n=10), candidates=1)

    results = retriever.invoke("economia nacional")

    copies = [document for document in results if document.page_content == ECONOMIA]
    assert len(copies) == 1


def test_hybrid_retriever_returns_the_compressor_top_n():
    """Given candidates fused by rank, the compressor decides what survives.

    Given "economia nacional pan", fusion ranks the economy chunk first (hit
    by both sides) and the pan chunk second (lexical hit). When the assembled
    retriever answers with a FirstN compressor of top_n=2, then exactly those
    two chunks come back in that order.
    """
    store = make_store()
    lexical = build_lexical_index(store, k=2)
    retriever = build_advanced_retriever(store, lexical, FirstNCompressor(top_n=2), candidates=1)

    results = retriever.invoke("economia nacional pan")

    assert [document.page_content for document in results] == [ECONOMIA, PAN]
