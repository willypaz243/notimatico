"""Instantiation of the components agents share: LLM, retriever and vector store."""

import pickle
from pathlib import Path

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.agents.advanced.lexical import FindsNothingRetriever, tokenize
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


def build_advanced_retriever(
    store: QdrantVectorStore,
    lexical_retriever: BaseRetriever,
    compressor: BaseDocumentCompressor,
    candidates: int = 20,
) -> BaseRetriever:
    """Assemble the Advanced mode retrieval pipeline as one LangChain retriever.

    Each query goes to the vector side (top ``candidates``) and the lexical
    side; ``EnsembleRetriever`` fuses both lists by weighted reciprocal rank
    (chunks hit by both sides collapse by content and rise), and the
    compressor reranks the fused candidates down to its ``top_n``.
    """
    vector_retriever = store.as_retriever(search_kwargs={"k": candidates})
    fused = EnsembleRetriever(
        retrievers=[vector_retriever, lexical_retriever],
        weights=[0.5, 0.5],
    )
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=fused)


def build_lexical_index(
    store: QdrantVectorStore,
    k: int,
    cache_path: Path | None = None,
) -> BaseRetriever:
    """Read every stored chunk from the collection and index it with BM25.

    Qdrant is the single source of truth: the lexical side sees exactly the
    chunks the vector side searches. Documents carry their Qdrant point id
    because BM25Retriever routes its scores through ``Document.id``: with
    the default ``None`` ids, every hit would collapse onto one document.

    With a ``cache_path``, the built retriever is pickled there and reloaded
    while the collection keeps the same point count; a different count means
    the corpus changed and the index is rebuilt from the collection.
    """
    point_count = store.client.count(store.collection_name).count
    if cache_path is not None and cache_path.exists():
        cached = pickle.loads(cache_path.read_bytes())
        if cached["point_count"] == point_count:
            retriever = cached["retriever"]
            retriever.k = k
            return retriever

    documents: list[Document] = []
    offset = None
    while True:
        points, offset = store.client.scroll(
            store.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
        )
        documents.extend(document_for(point) for point in points)
        if offset is None:
            break
    if not documents:
        return FindsNothingRetriever()
    retriever = BM25Retriever.from_documents(documents, k=k, preprocess_func=tokenize)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(pickle.dumps({"point_count": point_count, "retriever": retriever}))
    return retriever


def document_for(point) -> Document:
    """Rebuild a stored point's payload into a LangChain document.

    QdrantVectorStore writes payloads as ``{page_content, metadata: {...}}``;
    the internal ``_`` keys are not part of the citation.
    """
    payload = point.payload or {}
    page_content = payload.get("page_content", "")
    metadata = {
        key: value for key, value in payload.get("metadata", {}).items() if not key.startswith("_")
    }
    return Document(id=str(point.id), page_content=page_content, metadata=metadata)
