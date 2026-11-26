"""Vocabulary shared by the agents: citation, answer and context formatting."""

from dataclasses import dataclass

from langchain_core.documents import Document
from pydantic import BaseModel


class Source(BaseModel):
    """Citation of the verification a chunk (and its answer) comes from.

    Attributes:
        title: Title of the source article.
        verdict: Verdict assigned to the article (e.g. "Falso").
        published: Publication date of the article (ISO string).
        url: Canonical URL of the source article.
    """

    title: str
    verdict: str
    published: str
    url: str

    @classmethod
    def from_metadata(cls, metadata: dict) -> "Source":
        """Build the citation from a retrieved chunk's metadata."""
        return cls(
            title=metadata["title"],
            verdict=metadata["verdict"],
            published=metadata["published"],
            url=metadata["url"],
        )


@dataclass
class Answer:
    """An answer with the source it was grounded on.

    Attributes:
        answer: The generated answer text.
        source: The citation of the source, or None when nothing was found.
        chunk: The text of the chunk the answer was grounded on, or None
            when nothing was found.
    """

    answer: str
    source: Source | None
    chunk: str | None = None


def format_docs(docs: list[Document]) -> str:
    """Join the retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)
