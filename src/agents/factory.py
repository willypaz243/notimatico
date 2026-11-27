"""Instantiation of the components agents share: LLM, retriever and vector store."""

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings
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


def build_sparse_embeddings() -> SparseEmbeddings:
    """Create the BM25-style sparse embedder Qdrant stores alongside the dense one.

    ``Qdrant/bm25`` lowercases and folds accents when hashing tokens, so
    ``economia`` matches ``economía``; it applies no Spanish stemming.
    """
    return FastEmbedSparse(model_name=get_settings().qdrant.sparse_model)


def build_vector_store() -> QdrantVectorStore:
    """Create the vector store for the configured Qdrant collection."""
    qdrant = get_settings().qdrant
    return QdrantVectorStore(
        QdrantClient(qdrant.url),
        qdrant.collection,
        embedding=build_embeddings(),
    )


def build_hybrid_vector_store() -> QdrantVectorStore:
    """Create the store whose searches fuse dense and sparse vectors in Qdrant.

    Points must carry both representations (``ChunkStore`` with the sparse
    embedder writes them); Qdrant fuses the two lists per query with
    reciprocal rank fusion, in a single request.
    """
    qdrant = get_settings().qdrant
    return QdrantVectorStore(
        QdrantClient(qdrant.url),
        qdrant.collection,
        embedding=build_embeddings(),
        retrieval_mode=RetrievalMode.HYBRID,
        sparse_embedding=build_sparse_embeddings(),
    )


def build_advanced_retriever(
    store: QdrantVectorStore,
    compressor: BaseDocumentCompressor,
    candidates: int = 20,
) -> BaseRetriever:
    """Assemble the Advanced mode retrieval pipeline as one LangChain retriever.

    Each query runs inside Qdrant as a hybrid search (dense + IDF-modified
    sparse, fused by reciprocal rank) taking ``candidates`` points; the
    compressor reranks those candidates down to its ``top_n``.
    """
    hybrid_retriever = store.as_retriever(search_kwargs={"k": candidates})
    return ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=hybrid_retriever
    )
