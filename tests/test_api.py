"""Tests of the /ask endpoint against a lightweight Naive agent."""

from typing import Any

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from src.agents.advanced.agent import AdvancedAgent
from src.agents.agentic.agent import AgenticAgent
from src.agents.factory import build_advanced_retriever, build_agentic_graph, build_retriever
from src.agents.naive.agent import NaiveAgent
from src.api.app import create_app, get_advanced_agent, get_agentic_agent, get_naive_agent
from src.db.article import Verification
from src.db.store import ChunkStore
from tests.advanced.test_advanced_retriever import FirstNCompressor, TokenOverlapSparse
from tests.advanced.test_agent import RetrieverThatFindsNothing
from tests.agentic.test_agentic_agent import ScriptedChatModel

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


def unused_advanced_agent() -> AdvancedAgent:
    """Advanced agent that finds nothing, for tests that never call it."""
    return AdvancedAgent(RetrieverThatFindsNothing(), RunnableLambda(FakeLLM()))


def make_client(
    agent: NaiveAgent,
    advanced_agent: AdvancedAgent | None = None,
    agentic_agent: AgenticAgent | None = None,
) -> TestClient:
    """App client wired to the given agents through the dependency overrides."""
    app = create_app()
    app.dependency_overrides[get_naive_agent] = lambda: agent
    app.dependency_overrides[get_advanced_agent] = lambda: advanced_agent or unused_advanced_agent()
    app.dependency_overrides[get_agentic_agent] = lambda: agentic_agent or unused_agentic_agent()
    return TestClient(app)


def make_agentic_agent() -> AgenticAgent:
    """Agentic agent over one stored chunk, scripted decide-search loop."""
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, FakeEmbeddings(), TokenOverlapSparse())
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    chunk_store.store([chunk])
    graph = build_agentic_graph(
        chunk_store.vector_store.as_retriever(search_kwargs={"k": 5}),
        ScriptedChatModel(
            responses=[
                "Action: buscar cierto",
                "Action: suficiente",
                "Es falso segun la fuente.",
                "Confianza: alta",
            ]
        ),
        max_searches=3,
    )
    return AgenticAgent(graph)


def unused_agentic_agent() -> AgenticAgent:
    """Agentic agent that answers at once, for tests that never call it."""
    graph = build_agentic_graph(
        RetrieverThatFindsNothing(),
        ScriptedChatModel(responses=["Action: responder", "Respuesta directa."]),
        max_searches=3,
    )
    return AgenticAgent(graph)


def make_advanced_agent() -> AdvancedAgent:
    """Advanced agent over a hybrid collection holding one stored chunk."""
    client = QdrantClient(":memory:")
    chunk_store = ChunkStore(client, FakeEmbeddings(), TokenOverlapSparse())
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    chunk_store.store([chunk])
    hybrid = build_advanced_retriever(
        chunk_store.vector_store,
        FirstNCompressor(top_n=5),
        FakeListChatModel(responses=[""]),
    )
    return AdvancedAgent(hybrid, RunnableLambda(FakeLLM()))


def test_ask_advanced_mode_answers_with_matches():
    """Given a question in advanced mode, /ask answers with reranked matches.

    Given the endpoint and an advanced agent over one stored chunk, when I
    POST the question with mode "advanced", then it returns the generated
    answer with the chunk as a match carrying its citation, same response
    contract as naive.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    client = make_client(make_agent(), make_advanced_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?", "mode": "advanced"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Es falso segun la fuente."
    assert data["mode"] == "advanced"
    assert data["confidence"] is None
    assert data["matches"][0]["chunk"] == chunk.text
    assert data["matches"][0]["source"] == {
        "title": "Titulo de prueba",
        "verdict": "Falso",
        "published": "2026-11-18",
        "url": ARTICLE_URL,
    }


def test_ask_agentic_mode_answers_with_matches():
    """Given a question in agentic mode, /ask answers with accumulated matches.

    Given the endpoint and an agentic agent whose scripted loop searches
    once over one stored chunk, when I POST the question with mode
    "agentic", then it returns the generated answer with the chunk as a
    match carrying its citation, same response contract as the others.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    client = make_client(make_agent(), agentic_agent=make_agentic_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?", "mode": "agentic"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Es falso segun la fuente."
    assert data["mode"] == "agentic"
    assert data["confidence"] == "alta"
    assert data["matches"][0]["chunk"] == chunk.text
    assert data["matches"][0]["source"] == {
        "title": "Titulo de prueba",
        "verdict": "Falso",
        "published": "2026-11-18",
        "url": ARTICLE_URL,
    }


def test_ask_without_mode_is_rejected():
    """Given a body without mode, /ask rejects the request.

    Given the endpoint requires the mode explicitly, when I POST a
    question with no mode field, then the response is a 422 validation
    error naming the missing field.
    """
    client = make_client(make_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?"})

    assert response.status_code == 422
    assert any(error["loc"] == ["body", "mode"] for error in response.json()["detail"])


def test_ask_invalid_mode_is_rejected():
    """Given a body with an unknown mode, /ask rejects the request.

    Given the endpoint accepts only naive and advanced, when I POST a
    question with mode "magic", then the response is a 422 validation
    error naming the mode field.
    """
    client = make_client(make_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?", "mode": "magic"})

    assert response.status_code == 422
    assert any(error["loc"] == ["body", "mode"] for error in response.json()["detail"])


def test_ask_naive_mode_answers_with_matches():
    """Given a question in naive mode, /ask answers with its matches.

    Given the Naive endpoint, when I POST a question with mode "naive",
    then it returns the generated answer together with the matches
    ordered by relevance, the first one citing the source (title,
    verdict, published and url).
    """
    client = make_client(make_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?", "mode": "naive"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Es falso segun la fuente."
    assert data["mode"] == "naive"
    assert data["confidence"] is None
    assert data["matches"][0]["source"] == {
        "title": "Titulo de prueba",
        "verdict": "Falso",
        "published": "2026-11-18",
        "url": ARTICLE_URL,
    }


def test_ask_reports_no_match_answer_when_nothing_found():
    """Given no relevant chunk, /ask answers with no matches.

    Given a question with no match, when I POST it, then the endpoint
    returns the "no match" answer and an empty match list.
    """
    client = make_client(empty_agent())

    response = client.post("/ask", json={"question": "algo", "mode": "naive"})

    assert response.status_code == 200
    data = response.json()
    assert data["matches"] == []
    assert "No encontré" in data["answer"]


def test_ask_returns_chunk_with_source():
    """Given a matching question, /ask returns the chunk text.

    Given the Naive endpoint, when I POST a question that matches a stored
    chunk, then the first match carries the exact chunk text alongside the
    answer.
    """
    chunk = Verification.from_html(ARTICLE_HTML, ARTICLE_URL).chunks()[0]
    client = make_client(make_agent())

    response = client.post("/ask", json={"question": "¿Es cierto?", "mode": "naive"})

    assert response.status_code == 200
    data = response.json()
    assert data["matches"][0]["chunk"] == chunk.text


def test_serves_demo_page():
    """Given the root route, it serves the demo page."""
    client = make_client(make_agent())

    response = client.get("/")

    assert response.status_code == 200
    assert "Preguntar" in response.text


def test_health_reports_ok():
    """Given the health route, it reports the service is up."""
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
