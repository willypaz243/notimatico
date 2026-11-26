"""Tests of the /ask endpoint against a lightweight Naive agent."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from src.agents.factory import build_retriever
from src.agents.naive.agent import NaiveAgent
from src.api.app import create_app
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


class FakeLLM:
    """Returns a fixed answer without calling a server."""

    def __call__(self, prompt: Any) -> AIMessage:
        return AIMessage(content="Es falso segun la fuente.")


@pytest.fixture(autouse=True)
def reset_agent():
    """Drop the shared agent so each test builds its own."""
    NaiveAgent.reset()
    yield
    NaiveAgent.reset()


def make_agent() -> NaiveAgent:
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, FakeEmbeddings())
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    chunk_store.store([chunk])
    return NaiveAgent(build_retriever(chunk_store.vector_store), RunnableLambda(FakeLLM()))


def empty_agent() -> NaiveAgent:
    client = QdrantClient(":memory:")
    store = ChunkStore(client, FakeEmbeddings()).vector_store
    return NaiveAgent(build_retriever(store), RunnableLambda(FakeLLM()))


def test_ask_returns_answer_with_source():
    """Given a question, the /ask endpoint answers with its source.

    Given the Naive endpoint, when I POST a question, then it returns
    the generated answer together with the source citation (title,
    verdict, published and url).
    """
    make_agent()
    client = TestClient(create_app())

    response = client.post("/ask", json={"question": "¿Es cierto?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Es falso segun la fuente."
    assert data["source"] == {
        "title": "Titulo de prueba",
        "verdict": "Falso",
        "published": "2026-11-18",
        "url": ARTICLE_URL,
    }


def test_ask_returns_null_source_when_nothing_found():
    """Given no relevant chunk, /ask answers without a source.

    Given a question with no match, when I POST it, then the endpoint
    returns the "no match" answer and a null source.
    """
    empty_agent()
    client = TestClient(create_app())

    response = client.post("/ask", json={"question": "algo"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] is None
    assert "No encontré" in data["answer"]


def test_ask_returns_chunk_with_source():
    """Given a matching question, /ask returns the chunk text.

    Given the Naive endpoint, when I POST a question that matches a stored
    chunk, then the response includes the exact chunk text alongside the
    answer and the source.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    make_agent()
    client = TestClient(create_app())

    response = client.post("/ask", json={"question": "¿Es cierto?"})

    assert response.status_code == 200
    data = response.json()
    assert data["chunk"] == chunk.text


def test_ask_returns_null_chunk_when_nothing_found():
    """Given no relevant chunk, /ask returns a null chunk.

    Given a question with no match, when I POST it, then the response
    includes a null chunk.
    """
    empty_agent()
    client = TestClient(create_app())

    response = client.post("/ask", json={"question": "algo"})

    assert response.status_code == 200
    data = response.json()
    assert data["chunk"] is None


def test_serves_demo_page():
    """Given the root route, it serves the demo page."""
    make_agent()
    client = TestClient(create_app())

    response = client.get("/")

    assert response.status_code == 200
    assert "Preguntar" in response.text


def test_health_reports_ok():
    """Given the health route, it reports the service is up."""
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
