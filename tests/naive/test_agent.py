"""Tests of the Naive agent against an in-memory Qdrant collection."""

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from src.agents.factory import build_retriever
from src.agents.naive.agent import NO_MATCH_ANSWER, NaiveAgent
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


def make_agent(embeddings: FakeEmbeddings, llm: FakeLLM) -> NaiveAgent:
    """Agent over a collection holding one stored chunk."""
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, embeddings)
    chunk = Article.from_post(ARTICLE_POST, category="Noticias").chunks()[0]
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
    question, then it embeds the question, stuffs the chunk text and its
    publication date into the LLM prompt, and returns the LLM's answer
    together with the chunk's citation (title, category, published and url).
    """
    chunk = Article.from_post(ARTICLE_POST, category="Noticias").chunks()[0]
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = make_agent(embeddings, llm).answer("¿Es cierto?")

    assert result.answer == "Es falso."
    assert len(result.matches) == 1
    assert result.matches[0].source.title == chunk.title
    assert result.matches[0].source.category == chunk.category
    assert result.matches[0].source.published == chunk.published.isoformat()
    assert result.matches[0].source.url == chunk.url
    # The retriever runs once inside the chain: the question is embedded once.
    assert embeddings.questions == ["¿Es cierto?"]
    prompt = llm.prompts[0]
    assert chunk.text in prompt
    assert chunk.published.isoformat() in prompt
    assert "fecha de publicación" in prompt
    assert "¿Es cierto?" in prompt
    assert "español" in prompt


def test_answer_includes_the_retrieved_chunk():
    """Given one stored chunk, the answer carries the chunk text.

    Given a collection holding one chunk, when the agent answers a
    question, then the first match carries the exact text of the chunk
    it was grounded on.
    """
    chunk = Article.from_post(ARTICLE_POST, category="Noticias").chunks()[0]
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = make_agent(embeddings, llm).answer("¿Es cierto?")

    assert result.matches[0].chunk == chunk.text


def test_no_match_when_collection_is_empty():
    """Given an empty collection, the agent says it found nothing.

    Given a collection with no chunks, when the agent answers, then it
    returns the "no match" message with no matches and does not call
    the LLM.
    """
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = empty_agent(embeddings, llm).answer("algo")

    assert result.answer == NO_MATCH_ANSWER
    assert result.matches == []
    assert llm.prompts == []


def test_answer_has_no_matches_when_nothing_found():
    """Given an empty collection, the answer has no matches.

    Given a collection with no chunks, when the agent answers, then the
    answer carries no matches at all.
    """
    embeddings, llm = FakeEmbeddings(), FakeLLM()

    result = empty_agent(embeddings, llm).answer("algo")

    assert result.matches == []
