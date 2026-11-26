"""Storage of verification chunks in Qdrant."""

import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.config import Settings, get_settings
from src.db.article import Chunk


class ChunkStore:
    """Stores verification chunks in a Qdrant collection.

    The client and the embedder are injected, built by the entry points.

    Attributes:
        client: Qdrant client that holds the collection.
        settings: Configuration naming the collection and its vectors.
        vector_store: Vector store used to embed and upsert the chunks.
    """

    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        settings: Settings | None = None,
    ):
        self.client = client
        self.settings = settings or get_settings()
        self.ensure_collection()
        self.vector_store = QdrantVectorStore(
            client,
            self.settings.qdrant.collection,
            embedding=embeddings,
        )

    def store(self, chunks: list[Chunk]) -> int:
        """Embed and upsert the chunks, replacing any previous points of the same article.

        Args:
            chunks: Chunks to store.

        Returns:
            The number of points written.
        """

        def to_doc(chunk: Chunk):
            return Document(
                page_content=chunk.text,
                metadata={
                    "title": chunk.title,
                    "verdict": chunk.verdict,
                    "published": chunk.published.isoformat(),
                    "url": chunk.url,
                },
            )

        documents = [to_doc(chunk) for chunk in chunks]
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}#{index}")) for index, chunk in enumerate(chunks)]
        self.vector_store.add_documents(documents, ids=ids)
        return len(chunks)

    def count(self) -> int:
        """Return the number of stored points.

        Returns:
            The total number of points in the collection.
        """
        return self.client.count(self.settings.qdrant.collection).count

    def ensure_collection(self) -> None:
        """Create the collection when it does not exist yet."""
        qdrant = self.settings.qdrant
        if self.client.collection_exists(qdrant.collection):
            return
        self.client.create_collection(
            qdrant.collection,
            vectors_config=VectorParams(size=qdrant.vector_size, distance=Distance.COSINE),
        )

    def ids_for(self, chunks: list[Chunk]) -> list[str]:
        """Deterministic ids: re-storing the same article replaces its points."""
        return [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}#{index}")) for index, chunk in enumerate(chunks)]
