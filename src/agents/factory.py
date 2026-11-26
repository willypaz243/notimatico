"""Instantiation of the components agents share: LLM, retriever and vector store."""

from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import get_settings


def build_embeddings() -> Embeddings:
    """Create the configured embedder.

    The CPU device keeps the embedder from contending with the LLM server
    for GPU memory.
    """
    qdrant = get_settings().qdrant
    return HuggingFaceEmbeddings(
        model_name=qdrant.embedding_model,
        model_kwargs={"device": qdrant.embedding_device},
    )


def build_llm() -> ChatOpenAI:
    """Create the chat model configured for answer generation."""
    llm = get_settings().llm
    return ChatOpenAI(
        model=llm.model,
        base_url=llm.base_url,
        api_key=llm.api_key.get_secret_value(),
        temperature=0,
    )


def build_retriever(store: QdrantVectorStore) -> BaseRetriever:
    """Create the top-k retriever over a verification vector store."""
    return store.as_retriever(search_kwargs={"k": get_settings().agent.top_k})


def build_vector_store() -> QdrantVectorStore:
    """Create the vector store for the configured Qdrant collection."""
    qdrant = get_settings().qdrant
    return QdrantVectorStore(
        QdrantClient(qdrant.url),
        qdrant.collection,
        embedding=build_embeddings(),
    )
