"""Storage of verification chunks in Qdrant."""

import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.config import QdrantConfig, get_settings
from src.db.article import Chunk


def build_embeddings(qdrant: QdrantConfig) -> HuggingFaceEmbeddings:
    """Create the configured embedder.

    The CPU device keeps the embedder from contending with the LLM server
    for GPU memory.
    """
    return HuggingFaceEmbeddings(
        model_name=qdrant.embedding_model,
        model_kwargs={"device": qdrant.embedding_device},
    )


class ChunkStore:
    """Stores verification chunks in a Qdrant collection.

    Attributes:
        client: Qdrant client that holds the collection.
        vector_store: Vector store used to embed and upsert the chunks.
    """

    def __init__(self, client: QdrantClient, embeddings: Embeddings | None = None):
        self.client = client
        self._settings = get_settings()
        self._ensure_collection()
        self.vector_store = QdrantVectorStore(
            client,
            self._settings.qdrant.collection,
            embedding=embeddings or self._default_embeddings(),
        )

    def store(self, chunks: list[Chunk]) -> int:
        """Embed and upsert the chunks, replacing any previous points of the same article.

        Args:
            chunks: Chunks to store.

        Returns:
            The number of points written.
        """
        self.vector_store.add_documents(self._documents_for(chunks), ids=self._ids_for(chunks))
        return len(chunks)

    def count(self) -> int:
        """Return the number of stored points.

        Returns:
            The total number of points in the collection.
        """
        return self.client.count(self._settings.qdrant.collection).count

    def _default_embeddings(self) -> Embeddings:
        return build_embeddings(self._settings.qdrant)

    def _ensure_collection(self) -> None:
        """Create the collection when it does not exist yet."""
        qdrant = self._settings.qdrant
        if self.client.collection_exists(qdrant.collection):
            return
        self.client.create_collection(
            qdrant.collection,
            vectors_config=VectorParams(size=qdrant.vector_size, distance=Distance.COSINE),
        )

    @staticmethod
    def _documents_for(chunks: list[Chunk]) -> list[Document]:
        """Build the LangChain documents for the chunks.

        The layout matches what QdrantVectorStore reads back: the text under
        ``page_content`` and the citation fields nested under ``metadata``.
        """
        return [
            Document(
                page_content=chunk.text,
                metadata={
                    "title": chunk.title,
                    "verdict": chunk.verdict,
                    "published": chunk.published.isoformat(),
                    "url": chunk.url,
                },
            )
            for chunk in chunks
        ]

    @staticmethod
    def _ids_for(chunks: list[Chunk]) -> list[str]:
        """Deterministic ids: re-storing the same article replaces its points."""
        return [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}#{index}"))
            for index, chunk in enumerate(chunks)
        ]
