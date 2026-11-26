"""Cross-encoder reranking: score each (query, chunk) pair and order candidates."""

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Reranker that scores candidate chunks with a local cross-encoder.

    The model loads on first use (once per process, on CPU so it does not
    contend with the LLM server for GPU memory), keeping assembly cheap.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: CrossEncoder | None = None

    def __call__(self, query: str, documents: list[Document]) -> list[Document]:
        """Return the documents ordered by relevance to the query, best first."""
        if self._model is None:
            self._model = CrossEncoder(self._model_name, device="cpu")
        pairs = [(query, document.page_content) for document in documents]
        scores = self._model.predict(pairs)
        scored = sorted(zip(documents, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [document for document, _ in scored]
