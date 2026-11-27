"""FastAPI app exposing the Naive agent endpoint and the demo page."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel

from src.agents.advanced.agent import AdvancedAgent
from src.agents.agentic.agent import AgenticAgent
from src.agents.factory import (
    build_advanced_retriever,
    build_agentic_graph,
    build_hybrid_vector_store,
    build_llm,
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
    """
    return build_vector_store()


@lru_cache
def get_retriever(
    store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> BaseRetriever:
    """FastAPI dependency: the top-k retriever over the vector store.

    Cached with ``lru_cache`` so the settings are read once, not per request.
    """
    return build_retriever(store)


@lru_cache
def get_llm() -> ChatOpenAI:
    """FastAPI dependency: the chat model, built once per process."""
    return build_llm()


def get_naive_agent(
    retriever: Annotated[BaseRetriever, Depends(get_retriever)],
    llm: Annotated[ChatOpenAI, Depends(get_llm)],
) -> NaiveAgent:
    """FastAPI dependency: the Naive agent, assembled by the dependency system.

    Tests replace it through ``app.dependency_overrides[get_naive_agent]``.
    """
    return NaiveAgent(retriever, llm)


@lru_cache
def get_hybrid_vector_store() -> QdrantVectorStore:
    """FastAPI dependency: the store Advanced mode searches (dense + sparse fused).

    The collection points carry both vector representations (the scraper
    writes them), so Qdrant fuses both searches per query with reciprocal
    rank fusion; Naive mode keeps using the dense-only store.
    """
    return build_hybrid_vector_store()


@lru_cache
def get_rerank_compressor() -> CrossEncoderReranker:
    """FastAPI dependency: the cross-encoder reranking compressor.

    The HuggingFaceCrossEncoder wrapper loads the model with the CPU device
    on first use, keeping it from contending with the LLM server for GPU
    memory.
    """
    agent = get_settings().agent
    return CrossEncoderReranker(
        model=HuggingFaceCrossEncoder(
            model_name=agent.rerank_model,
            model_kwargs={"device": "cpu"},
        ),
        top_n=agent.top_k,
    )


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
    """
    tool = build_advanced_retriever(
        store,
        compressor,
        llm,
        candidates=get_settings().agent.candidates,
    )
    graph = build_agentic_graph(tool, llm, max_searches=get_settings().agent.max_searches)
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
        return HealthResponse(status="ok")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
