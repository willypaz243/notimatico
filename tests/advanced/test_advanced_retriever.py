"""Tests of the assembled Advanced retriever: native Qdrant hybrid + rerank."""

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_qdrant import QdrantVectorStore
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

from src.agents.factory import build_advanced_retriever
from src.db.article import Verification
from src.db.store import ChunkStore

MAESTROS = "Los maestros protestaron durante el gobierno de Evo Morales."
ECONOMIA = "Una verificación sobre la economía nacional."
PAN = "El precio del pan subió en los mercados de La Paz."
FUTBOL = "La selección ganó el partido de fútbol en Quito."
ARTICLE_HTML = """
<html><body>
<h1 class="entry-title">Titulo de prueba</h1>
<ul class="cat-links"><li class="meta-category"><a href="/category/falso/">Falso</a></li></ul>
<span class="item-metadata posts-date"><a href="/2026-11-18/">18-11-2026</a></span>
<div class="entry-content"><p>{text}</p></div>
</body></html>
"""


# Each chunk gets its own axis in the configured 384-d space; the query
# vector points at ECONOMIA, so the dense side ranks deterministically and
# the sparse side can add the rest.
def axis(index: int) -> list[float]:
    return [1.0 if position == index else 0.0 for position in range(384)]


VECTORS = {MAESTROS: axis(0), ECONOMIA: axis(1), PAN: axis(2), FUTBOL: axis(3)}
# Queries keep a fixed ECONOMIA axis; the sub-queries used by the tests get
# their own axes so each search side ranks deterministically.
QUERY_AXES = {"seleccion futbol quito": axis(3), "pan": axis(2)}


class MapEmbeddings(Embeddings):
    """Per-text vectors from a map, with mapped query axes, no model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [VECTORS.get(text, axis(0)) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return list(QUERY_AXES.get(text, axis(1)))


class TokenOverlapSparse(SparseEmbeddings):
    """Toy sparse embedder: documents share indices with matching words."""

    def _vector(self, text: str) -> SparseVector:
        tokens = {token.lower().strip(".") for token in text.split()}
        indices = sorted(abs(hash(token)) % 100_000 for token in tokens)
        return SparseVector(indices=indices, values=[1.0] * len(indices))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._vector(text)


def make_store() -> QdrantVectorStore:
    """In-memory hybrid collection holding the four chunks above."""
    chunk_store = ChunkStore(QdrantClient(":memory:"), MapEmbeddings(), TokenOverlapSparse())
    for index, text in enumerate([MAESTROS, ECONOMIA, PAN, FUTBOL]):
        html = ARTICLE_HTML.format(text=text)
        url = f"https://boliviaverifica.bo/chunk-{index}/"
        chunk_store.store(Verification.from_html(html, url).chunks())
    return chunk_store.vector_store


class FirstNCompressor(BaseDocumentCompressor):
    """Compressor keeping the given order and cutting at top_n."""

    top_n: int = 2

    def compress_documents(self, documents, query, callbacks=None) -> list[Document]:
        return list(documents)[: self.top_n]


class RecordingGenerator(BaseChatModel):
    """Generator answering with fixed text, remembering every prompt it saw."""

    answer: str
    seen: list[str] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages[0].text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.answer))])

    @property
    def _llm_type(self) -> str:
        return "recording-generator"


def dense_only(store: QdrantVectorStore, k: int) -> list[Document]:
    """The same points searched with the dense vector alone."""
    dense_store = QdrantVectorStore(store.client, store.collection_name, embedding=MapEmbeddings())
    return dense_store.as_retriever(search_kwargs={"k": k}).invoke("EVO MORALES")


def without_subqueries(
    store: QdrantVectorStore, compressor: BaseDocumentCompressor, candidates: int
):
    """The assembled retriever with a generator that proposes no variants."""
    return build_advanced_retriever(
        store, compressor, FakeListChatModel(responses=[""]), candidates
    )


def test_hybrid_retriever_finds_the_lexical_only_chunk():
    """Given a dense side that misses the chunk, Qdrant fusion still delivers it.

    Given four stored chunks where the dense side (k=1, fixed query vector)
    only ever returns the economy chunk, when the assembled retriever
    (two fused slots) answers "EVO MORALES", then its results include the
    maestros chunk, which the dense side alone cannot return: the sparse
    (BM25) side carried it.
    """
    store = make_store()
    retriever = without_subqueries(store, FirstNCompressor(top_n=10), candidates=2)

    results = retriever.invoke("EVO MORALES")

    assert [document.page_content for document in dense_only(store, 1)] == [ECONOMIA]
    assert MAESTROS in [document.page_content for document in results]


def test_hybrid_retriever_returns_a_chunk_found_by_both_sides_once():
    """Given both sides hit the economy chunk, fusion returns a single copy.

    Given one stored point carries both the dense and the sparse hit for
    "economia nacional", when the assembled retriever answers, then exactly
    one document carries that text: Qdrant fuses per point, not per side.
    """
    store = make_store()
    retriever = without_subqueries(store, FirstNCompressor(top_n=10), candidates=3)

    results = retriever.invoke("economia nacional")

    copies = [document for document in results if document.page_content == ECONOMIA]
    assert len(copies) == 1


def test_hybrid_retriever_returns_the_compressor_top_n():
    """Given candidates fused by rank, the compressor decides what survives.

    Given "economia nacional pan", fusion ranks the economy chunk first (hit
    by both sides) and the pan chunk among the top (sparse hit). When the
    assembled retriever answers with a FirstN compressor of top_n=2, then
    exactly those two chunks come back, economy first.
    """
    store = make_store()
    retriever = without_subqueries(store, FirstNCompressor(top_n=2), candidates=2)

    results = retriever.invoke("economia nacional pan")

    contents = [document.page_content for document in results]
    assert contents[0] == ECONOMIA
    assert set(contents) == {ECONOMIA, PAN}


def test_hybrid_retriever_on_empty_collection_finds_nothing():
    """Given an empty collection, the assembled retriever answers with []."""
    chunk_store = ChunkStore(QdrantClient(":memory:"), MapEmbeddings(), TokenOverlapSparse())
    retriever = without_subqueries(
        chunk_store.vector_store, FirstNCompressor(top_n=5), candidates=5
    )

    assert retriever.invoke("cualquier cosa") == []


def test_subquery_recovers_a_chunk_the_original_query_misses():
    """Given a generated sub-query with its own angle, its chunk joins the results.

    Given "economia nacional" alone only ever retrieves the economy chunk
    (fixed dense axis, sparse overlap), when the assembled retriever also
    asks the generator — a fake answering "seleccion futbol quito" — then
    the results include the football chunk: the sub-query opened the door
    the original wording could not.
    """
    store = make_store()
    retriever = build_advanced_retriever(
        store,
        FirstNCompressor(top_n=10),
        FakeListChatModel(responses=["seleccion futbol quito"]),
        candidates=1,
    )

    baseline = store.as_retriever(search_kwargs={"k": 1}).invoke("economia nacional")
    results = retriever.invoke("economia nacional")

    assert [document.page_content for document in baseline] == [ECONOMIA]
    contents = [document.page_content for document in results]
    assert FUTBOL in contents
    assert ECONOMIA in contents


def test_subqueries_finding_the_same_chunk_yield_one_copy():
    """Given every query finds the economy chunk, the union keeps one copy.

    Given the generator answers with the very same wording as the question,
    when "economia nacional" is asked, then exactly one document carries
    the economy text: the multi-query union deduplicates identical chunks.
    """
    store = make_store()
    retriever = build_advanced_retriever(
        store,
        FirstNCompressor(top_n=10),
        FakeListChatModel(responses=["economia nacional"]),
        candidates=1,
    )

    results = retriever.invoke("economia nacional")

    copies = [document for document in results if document.page_content == ECONOMIA]
    assert len(copies) == 1


def test_compressor_cuts_the_subquery_union_to_its_top_n():
    """Given the union is bigger than top_n, only the union front survives.

    Given the sub-query finds the football chunk and the original query the
    economy one, when the compressor keeps just its first document, then
    the retriever returns the single football chunk: the sub-queries merge
    first and the compressor runs once over the whole union.
    """
    store = make_store()
    retriever = build_advanced_retriever(
        store,
        FirstNCompressor(top_n=1),
        FakeListChatModel(responses=["seleccion futbol quito"]),
        candidates=1,
    )

    results = retriever.invoke("economia nacional")

    assert [document.page_content for document in results] == [FUTBOL]


def test_generator_receives_the_question_in_the_spanish_prompt():
    """The reformulation prompt arrives in Spanish with the question inside.

    Given a generator that records its prompts, when the assembled
    retriever asks for sub-queries of "economia nacional", then the
    recorded prompt is the Spanish reformulation instruction with the
    question embedded in it.
    """
    store = make_store()
    generator = RecordingGenerator(answer="seleccion futbol quito")
    retriever = build_advanced_retriever(store, FirstNCompressor(top_n=10), generator, candidates=1)

    retriever.invoke("economia nacional")

    prompt = generator.seen[0]
    assert "economia nacional" in prompt
    assert "Pregunta original" in prompt
