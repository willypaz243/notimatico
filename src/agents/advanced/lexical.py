"""Lexical (BM25) search over stored verification chunks."""

import unicodedata

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Lowercase words without accents, the tokens BM25 compares on."""
    folded = unicodedata.normalize("NFD", text.lower())
    plain = "".join(c for c in folded if unicodedata.category(c) != "Mn")
    return [word for word in plain.split() if word]


class LexicalIndex:
    """BM25 ranking over a fixed set of documents, built once per process.

    An empty corpus is valid: BM25 has no statistics on empty document
    lists, so an empty index simply returns no results.
    """

    def __init__(self, documents: list[Document]) -> None:
        self._documents = list(documents)
        self._bm25 = (
            BM25Okapi([tokenize(doc.page_content) for doc in self._documents])
            if self._documents
            else None
        )

    def search(self, query: str, k: int) -> list[Document]:
        """Return the k best documents for the query, best lexical match first."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        best = sorted(range(len(self._documents)), key=lambda i: scores[i], reverse=True)
        return [self._documents[i] for i in best[:k]]
