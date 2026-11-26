"""Tests of the Naive agent against an in-memory Qdrant collection."""

from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from src.agents.factory import build_retriever
from src.agents.naive.agent import NO_MATCH_ANSWER, NaiveAgent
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

    def __init__(self) -> None:
        self.questions: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.questions.append(text)
        return [0.0] * 384


class FakeLLM:
    """Records the prompts and returns a fixed answer without calling a server."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: Any) -> AIMessage:
        self.prompts.append(str(prompt))
        return AIMessage(content="Es falso.")


@pytest.fixture(autouse=True)
def reset_agent():
    """Drop the shared agent so each test builds its own."""
    NaiveAgent.reset()
    yield
    NaiveAgent.reset()


def make_agent(embeddings: FakeEmbeddings, llm: FakeLLM) -> NaiveAgent:
    """Agent over a collection holding one stored chunk."""
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, embeddings)
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    chunk_store.store([chunk])
    return NaiveAgent(build_retriever(chunk_store.vector_store), RunnableLambda(llm))


def empty_agent(embeddings: FakeEmbeddings, llm: FakeLLM) -> NaiveAgent:
    """Agent over a collection with no chunks."""
    client = QdrantClient(":memory:")
    store = ChunkStore(client, embeddings).vector_store
    return NaiveAgent(build_retriever(store), RunnableLambda(llm))


def test_answers_with_source():
    """Given one stored chunk, the agent answers with its source.

    Given a collection holding one chunk, when the agent answers a
    question, then it embeds the question, stuffs the chunk text into
    the LLM prompt, and returns the LLM's answer together with the
    chunk's citation (title, verdict, published and url).
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = make_agent(embeddings, llm).answer("¿Es cierto?")

    assert result.answer == "Es falso."
    assert result.source is not None
    assert result.source.title == chunk.title
    assert result.source.verdict == chunk.verdict
    assert result.source.published == chunk.published.isoformat()
    assert result.source.url == chunk.url
    # The question is embedded twice: once for the source, once in the chain.
    assert embeddings.questions == ["¿Es cierto?", "¿Es cierto?"]
    prompt = llm.prompts[0]
    assert chunk.text in prompt
    assert "¿Es cierto?" in prompt
    assert "español" in prompt


def test_answer_includes_the_retrieved_chunk():
    """Given one stored chunk, the answer carries the chunk text.

    Given a collection holding one chunk, when the agent answers a
    question, then the answer includes the exact text of the chunk it
    was grounded on.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = make_agent(embeddings, llm).answer("¿Es cierto?")

    assert result.chunk == chunk.text


def test_no_match_when_collection_is_empty():
    """Given an empty collection, the agent says it found nothing.

    Given a collection with no chunks, when the agent answers, then it
    returns the "no match" message with no source and does not call
    the LLM.
    """
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = empty_agent(embeddings, llm).answer("algo")

    assert result.answer == NO_MATCH_ANSWER
    assert result.source is None
    assert llm.prompts == []


def test_answer_has_no_chunk_when_nothing_found():
    """Given an empty collection, the answer has no chunk.

    Given a collection with no chunks, when the agent answers, then the
    answer carries no chunk text.
    """
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = empty_agent(embeddings, llm).answer("algo")

    assert result.chunk is None


def test_construction_is_a_singleton():
    """Given a built agent, a second construction returns the same instance.

    The Naive agent is a singleton so the LLM and the retriever are built
    once per process: further constructions must return the first instance.
    """
    first = make_agent(FakeEmbeddings(), FakeLLM())

    second = empty_agent(FakeEmbeddings(), FakeLLM())

    assert first is second
