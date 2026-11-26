"""Lexical (BM25) search building blocks for the Advanced agent."""

import unicodedata

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


def tokenize(text: str) -> list[str]:
    """Lowercase words without accents, the tokens BM25 compares on."""
    folded = unicodedata.normalize("NFD", text.lower())
    plain = "".join(c for c in folded if unicodedata.category(c) != "Mn")
    return [word for word in plain.split() if word]


class FindsNothingRetriever(BaseRetriever):
    """Retriever with no documents: the guard for an empty corpus.

    BM25 has no statistics over an empty corpus, so the factory hands
    this retriever back when the collection holds no chunks.
    """

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return []
