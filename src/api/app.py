"""FastAPI app exposing the Naive agent endpoint and the demo page."""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel

from src.agents.advanced.agent import AdvancedAgent
from src.agents.agentic.agent import AgenticAgent
from src.agents.factory import (
    build_advanced_retriever,
    build_advanced_retriever_factory,
    build_agentic_graph,
    build_hybrid_vector_store,
    build_llm,
    build_rerank_compressor,
    build_retriever,
    build_vector_store,
)
from src.agents.naive.agent import NaiveAgent
from src.agents.shared import Source
from src.config import get_settings

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    """Body of the /ask endpoint: the question and the explicit retrieval mode."""

    question: str
    mode: Literal["naive", "advanced", "agentic"]


class MatchResponse(BaseModel):
    """One retrieved chunk with its citation, in the /ask response."""

    source: Source
    chunk: str


class AskResponse(BaseModel):
    """Response of the /ask endpoint, echoing the mode that answered."""

    answer: str
    mode: Literal["naive", "advanced", "agentic"]
    matches: list[MatchResponse]
    confidence: str | None = None


class HealthResponse(BaseModel):
    """Response of the /health endpoint."""

    status: str


@lru_cache
def get_vector_store() -> QdrantVectorStore:
    """FastAPI dependency: the vector store, built once per process.

    Cached with ``lru_cache`` because loading the embedder model is heavy.

    Returns:
        The vector store of the configured collection.
    """
    return build_vector_store()


@lru_cache
def get_retriever(
    store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> BaseRetriever:
    """FastAPI dependency: the top-k retriever over the vector store.

    Cached with ``lru_cache`` so the settings are read once, not per request.

    Args:
        store: Vector store injected by FastAPI.

    Returns:
        The top-k retriever over the store.
    """
    return build_retriever(store)


@lru_cache
def get_llm() -> ChatOpenAI:
    """FastAPI dependency: the chat model, built once per process.

    Returns:
        The configured chat model.
    """
    return build_llm()


def get_naive_agent(
    retriever: Annotated[BaseRetriever, Depends(get_retriever)],
    llm: Annotated[ChatOpenAI, Depends(get_llm)],
) -> NaiveAgent:
    """FastAPI dependency: the Naive agent, assembled by the dependency system.

    Tests replace it through ``app.dependency_overrides[get_naive_agent]``.

    Args:
        retriever: Top-k retriever injected by FastAPI.
        llm: Chat model injected by FastAPI.

    Returns:
        The Naive agent composing them.
    """
    return NaiveAgent(retriever, llm)


@lru_cache
def get_hybrid_vector_store() -> QdrantVectorStore:
    """FastAPI dependency: the store Advanced mode searches (dense + sparse fused).

    The collection points carry both vector representations (the scraper
    writes them), so Qdrant fuses both searches per query with reciprocal
    rank fusion; Naive mode keeps using the dense-only store.

    Returns:
        The hybrid vector store of the configured collection.
    """
    return build_hybrid_vector_store()


@lru_cache
def get_rerank_compressor() -> CrossEncoderReranker:
    """FastAPI dependency: the cross-encoder reranking compressor from the factory.

    Returns:
        The configured reranking compressor.
    """
    return build_rerank_compressor()


def get_advanced_agent(
    store: Annotated[QdrantVectorStore, Depends(get_hybrid_vector_store)],
    compressor: Annotated[CrossEncoderReranker, Depends(get_rerank_compressor)],
    llm: Annotated[ChatOpenAI, Depends(get_llm)],
) -> AdvancedAgent:
    """FastAPI dependency: the Advanced agent, assembled by the dependency system.

    Sub-queries are written by the same chat model that answers; hybrid
    fusion (dense + sparse, reciprocal rank) runs inside Qdrant per query;
    rerank (Compression) lives on top of the sub-query union; tests
    replace it through ``app.dependency_overrides[get_advanced_agent]``.

    Args:
        store: Hybrid vector store injected by FastAPI.
        compressor: Reranking compressor injected by FastAPI.
        llm: Chat model injected by FastAPI.

    Returns:
        The Advanced agent over the assembled pipeline.
    """
    hybrid = build_advanced_retriever(
        store,
        compressor,
        llm,
        candidates=get_settings().agent.candidates,
    )
    return AdvancedAgent(hybrid, llm)


def get_agentic_agent(
    store: Annotated[QdrantVectorStore, Depends(get_hybrid_vector_store)],
    compressor: Annotated[CrossEncoderReranker, Depends(get_rerank_compressor)],
    llm: Annotated[ChatOpenAI, Depends(get_llm)],
) -> AgenticAgent:
    """FastAPI dependency: the Agentic agent, assembled by the dependency system.

    The LangGraph loop decides, searches (the Advanced pipeline is its
    tool, assembled here with the same hybrid store and reranker) and
    iterates up to ``agent.max_searches``; tests replace it through
    ``app.dependency_overrides[get_agentic_agent]``.

    Args:
        store: Hybrid vector store injected by FastAPI.
        compressor: Reranking compressor injected by FastAPI.
        llm: Chat model injected by FastAPI.

    Returns:
        The Agentic agent over the assembled graph.
    """
    tool_factory = build_advanced_retriever_factory(
        store,
        compressor,
        llm,
        candidates=get_settings().agent.candidates,
    )
    graph = build_agentic_graph(tool_factory, llm, max_searches=get_settings().agent.max_searches)
    return AgenticAgent(graph)


NaiveAgentDep = Annotated[NaiveAgent, Depends(get_naive_agent)]
AdvancedAgentDep = Annotated[AdvancedAgent, Depends(get_advanced_agent)]
AgenticAgentDep = Annotated[AgenticAgent, Depends(get_agentic_agent)]


def create_app() -> FastAPI:
    """Build the FastAPI app.

    Returns:
        The configured FastAPI application.
    """
    app = FastAPI()

    @app.post("/ask", response_model=AskResponse)
    def ask(
        request: AskRequest,
        naive_agent: NaiveAgentDep,
        advanced_agent: AdvancedAgentDep,
        agentic_agent: AgenticAgentDep,
    ) -> AskResponse:
        """Answer with the agent selected by the request's mode."""
        agents = {"naive": naive_agent, "advanced": advanced_agent, "agentic": agentic_agent}
        agent = agents[request.mode]
        result = agent.answer(request.question)
        matches = [MatchResponse(source=m.source, chunk=m.chunk) for m in result.matches]
        return AskResponse(
            answer=result.answer,
            mode=request.mode,
            matches=matches,
            confidence=result.confidence,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report the app is alive."""
        return HealthResponse(status="ok")

    @app.get("/")
    def index() -> FileResponse:
        """Serve the demo page."""
        return FileResponse(STATIC_DIR / "index.html")

    return app


def main() -> None:
    """Entry point: serve the demo API, on port 8000 by default."""
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run(create_app(), host="127.0.0.1", port=port)
