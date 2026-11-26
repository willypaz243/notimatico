"""FastAPI app exposing the Naive agent endpoint and the demo page."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.agents.factory import build_llm, build_retriever, build_vector_store
from src.agents.naive.agent import NaiveAgent
from src.agents.shared import Source

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    """Body of the /ask endpoint: the natural-language question."""

    question: str


class AskResponse(BaseModel):
    """Response of the /ask endpoint."""

    answer: str
    source: Source | None
    chunk: str | None = None


class HealthResponse(BaseModel):
    """Response of the /health endpoint."""

    status: str


def get_naive_agent() -> NaiveAgent:
    """FastAPI dependency: the shared Naive agent, built on first request."""
    agent = NaiveAgent.shared()
    if agent is not None:
        return agent
    return NaiveAgent(build_retriever(build_vector_store()), build_llm())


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
        return AskResponse(answer=result.answer, source=result.source, chunk=result.chunk)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
