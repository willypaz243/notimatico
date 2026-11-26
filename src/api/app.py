"""FastAPI app exposing the Naive agent endpoint and the demo page."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient

from src.agents.naive.agent import NaiveAgent, Source
from src.db.store import COLLECTION, EMBEDDING_MODEL

STATIC_DIR = Path(__file__).parent / "static"
QDRANT_URL = "http://localhost:6333"
EMBEDDER_DEVICE = "cpu"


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
    client = QdrantClient(QDRANT_URL)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDER_DEVICE},
    )
    vectorstore = QdrantVectorStore(client, COLLECTION, embedding=embeddings)
    return NaiveAgent(vectorstore)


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
