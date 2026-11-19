import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.db.article import Chunk

COLLECTION = "verifications"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_SIZE = 384


class ChunkStore:
    def __init__(self, client: QdrantClient):
        self.client = client
        self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    def store(self, chunks: list[Chunk]) -> int:
        self.ensure_collection()
        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        points = [
            self.point_for(chunk, index, vectors[index]) for index, chunk in enumerate(chunks)
        ]
        self.client.upsert(COLLECTION, points=points, wait=True)
        return len(points)

    def count(self) -> int:
        return self.client.count(COLLECTION).count

    def ensure_collection(self) -> None:
        if self.client.collection_exists(COLLECTION):
            return
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    @staticmethod
    def point_for(chunk: Chunk, index: int, vector: list[float]) -> PointStruct:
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
