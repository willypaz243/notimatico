"""Storage of verification chunks in Qdrant."""

import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.db.article import Chunk

COLLECTION = "verifications"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_SIZE = 384


class ChunkStore:
    """Stores verification chunks in a Qdrant collection.

    Attributes:
        client: Qdrant client that holds the collection.
        vector_store: Vector store used to embed and upsert the chunks.
    """

    def __init__(self, client: QdrantClient, embeddings: Embeddings | None = None):
        self.client = client
        self._ensure_collection()
        self.vector_store = QdrantVectorStore(
            client, COLLECTION, embedding=embeddings or self._default_embeddings()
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
        return self.client.count(COLLECTION).count

    @staticmethod
    def _default_embeddings() -> Embeddings:
        # CPU so the embedder does not contend with the LLM server for GPU memory.
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})

    def _ensure_collection(self) -> None:
        """Create the collection when it does not exist yet."""
        if self.client.collection_exists(COLLECTION):
            return
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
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
