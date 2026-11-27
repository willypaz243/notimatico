"""Command-line tool that copies a dense-only collection into a hybrid one.

The dense vectors are reused as-is (no re-embedding); only the sparse BM25
vectors are computed, so migrating a stored corpus costs the sparse
embedding pass, not the dense one.
"""

import sys

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.agents.factory import build_sparse_embeddings
from src.config import get_settings

BATCH = 256


def dense_vector_of(point) -> list[float]:
    """Unpack a scrolled point's dense vector (bare list for an unnamed one).

    Args:
        point: Point returned by a Qdrant scroll.

    Returns:
        The point's dense vector values.
    """
    return point.vector[""] if isinstance(point.vector, dict) else point.vector


def migrate(client: QdrantClient, source: str, target: str) -> int:
    """Rebuild ``source`` points inside ``target`` with dense + sparse vectors.

    Args:
        client: Qdrant client holding both collections.
        source: Existing collection with the dense vectors and payloads.
        target: Hybrid collection to create (replaced when it exists).

    Returns:
        The number of points written to the target collection.

    The sparse vectors come from FastEmbedSparse in langchain-qdrant's own
    ``SparseVector`` model; ``PointStruct`` needs qdrant_client's native one.
    """
    sparse_embeddings = build_sparse_embeddings()
    size = get_settings().qdrant.vector_size

    if client.collection_exists(target):
        client.delete_collection(target)
    client.create_collection(
        target,
        vectors_config={"": VectorParams(size=size, distance=Distance.COSINE)},
        sparse_vectors_config={"langchain-sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )

    stored = 0
    offset = None
    while True:
        points, offset = client.scroll(
            source,
            limit=BATCH,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        texts = [str((point.payload or {}).get("page_content", "")) for point in points]
        sparse_vectors = sparse_embeddings.embed_documents(texts)
        client.upsert(
            target,
            points=[
                PointStruct(
                    id=point.id,
                    payload=point.payload,
                    vector={
                        "": dense_vector_of(point),
                        "langchain-sparse": SparseVector(
                            indices=sparse.indices, values=sparse.values
                        ),
                    },
                )
                for point, sparse in zip(points, sparse_vectors, strict=True)
            ],
        )
        stored += len(points)
        if offset is None:
            return stored


def main() -> None:
    """Entry point: migrate the configured collection to ``<collection>_hybrid``."""
    qdrant = get_settings().qdrant
    source = qdrant.collection
    target = sys.argv[1] if len(sys.argv) > 1 else f"{source}_hybrid"
    client = QdrantClient(qdrant.url)
    stored = migrate(client, source, target)
    print(f"Migrados: {stored} puntos de '{source}' a '{target}' (denso + sparse IDF)")


if __name__ == "__main__":
    main()
