"""Storage of verification chunks in Qdrant."""

import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Modifier, SparseVectorParams, VectorParams

from src.config import Settings, get_settings
from src.db.article import Chunk


class ChunkStore:
    """Stores verification chunks in a Qdrant collection.

    The client and the embedders are injected, built by the entry points.
    With a sparse embedder the collection gains a BM25-style sparse vector
    (IDF-modified) and every stored point carries both representations,
    so Qdrant itself can run hybrid searches over the same points.

    Attributes:
        client: Qdrant client that holds the collection.
        settings: Configuration naming the collection and its vectors.
        vector_store: Vector store used to embed and upsert the chunks.
    """

    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        sparse_embeddings: SparseEmbeddings | None = None,
        settings: Settings | None = None,
    ):
        """Open the collection (creating it when absent) ready to store chunks.

        Args:
            client: Qdrant client that holds the collection.
            embeddings: Dense embedder writing the dense vectors.
            sparse_embeddings: BM25-style embedder enabling hybrid search;
                the collection stays dense-only when omitted.
            settings: Configuration naming the collection; loaded from the
                environment when omitted.
        """
        self.client = client
        self.embeddings = embeddings
        self.sparse_embeddings = sparse_embeddings
        self.settings = settings or get_settings()
        self.ensure_collection()
        self.vector_store = self._make_vector_store()

    def _make_vector_store(self) -> QdrantVectorStore:
        """The store matching the embedders: hybrid when a sparse one is set."""
        if self.sparse_embeddings is None:
            return QdrantVectorStore(
                self.client, self.settings.qdrant.collection, embedding=self.embeddings
            )
        return QdrantVectorStore(
            self.client,
            self.settings.qdrant.collection,
            embedding=self.embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_embedding=self.sparse_embeddings,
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
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}#{index}"))
            for index, chunk in enumerate(chunks)
        ]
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
        if self.sparse_embeddings is None:
            self.client.create_collection(
                qdrant.collection,
                vectors_config=VectorParams(size=qdrant.vector_size, distance=Distance.COSINE),
            )
            return
        self.client.create_collection(
            qdrant.collection,
            vectors_config={
                QdrantVectorStore.VECTOR_NAME: VectorParams(
                    size=qdrant.vector_size, distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                QdrantVectorStore.SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
            },
        )
