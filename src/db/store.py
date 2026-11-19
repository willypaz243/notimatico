"""Storage of verification chunks in Qdrant."""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.db.article import Chunk

COLLECTION = "verifications"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_SIZE = 384


class ChunkStore:
    """Stores verification chunks in a Qdrant collection.

    Attributes:
        client: Qdrant client that holds the collection.
        embedder: Local model used to embed chunk texts.
    """

    def __init__(self, client: QdrantClient):
        self.client = client
        self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    def store(self, chunks: list[Chunk]) -> int:
        """Embed and upsert the chunks, replacing any previous points of the same article.

        Args:
            chunks: Chunks to store.

        Returns:
            The number of points written.
        """
        self.ensure_collection()
        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        points = [
            self.point_for(chunk, index, vectors[index]) for index, chunk in enumerate(chunks)
        ]
        self.client.upsert(COLLECTION, points=points, wait=True)
        return len(points)

    def count(self) -> int:
        """Return the number of stored points.

        Returns:
            The total number of points in the collection.
        """
        return self.client.count(COLLECTION).count

    def ensure_collection(self) -> None:
        """Create the collection when it does not exist yet."""
        if self.client.collection_exists(COLLECTION):
            return
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    @staticmethod
    def point_for(chunk: Chunk, index: int, vector: list[float]) -> PointStruct:
        """Build the Qdrant point for a chunk, with a deterministic id.

        Args:
            chunk: Chunk whose text and metadata fill the point.
            index: Position of the chunk within its article.
            vector: Embedding of the chunk's text.

        Returns:
            The point ready to be upserted.
        """
        # Deterministic id: re-storing the same article replaces its points.
        point_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}#{index}")
        return PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "text": chunk.text,
                "title": chunk.title,
                "verdict": chunk.verdict,
                "published": chunk.published.isoformat(),
                "url": chunk.url,
            },
        )
