"""FastAPI app exposing the Naive agent endpoint and the demo page."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel

from src.agents.factory import build_llm, build_retriever, build_vector_store
from src.agents.naive.agent import NaiveAgent
from src.agents.shared import Source

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    """Body of the /ask endpoint: the natural-language question."""

    question: str


class MatchResponse(BaseModel):
    """One retrieved chunk with its citation, in the /ask response."""

    source: Source
    chunk: str


class AskResponse(BaseModel):
    """Response of the /ask endpoint."""

    answer: str
    matches: list[MatchResponse]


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


NaiveAgentDep = Annotated[NaiveAgent, Depends(get_naive_agent)]


def create_app() -> FastAPI:
    """Build the FastAPI app.

    Returns:
        The configured FastAPI application.
    """
    app = FastAPI()

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest, rag_agent: NaiveAgentDep) -> AskResponse:
        result = rag_agent.answer(request.question)
        matches = [MatchResponse(source=m.source, chunk=m.chunk) for m in result.matches]
        return AskResponse(answer=result.answer, matches=matches)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
