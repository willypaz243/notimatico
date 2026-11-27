"""Vocabulary shared by the agents: citation, answer and context formatting."""

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel

NO_MATCH_ANSWER = "No encontré ninguna noticia relevante para tu pregunta."

PROMPT = PromptTemplate.from_template(
    """Responde en español usando solo la información del contexto.
Si no hay fragmentos relevantes, di "No tengo información sobre eso".
Si hay fragmentos relevantes, responde con lo que dicen aunque sea parcial.
Cuando la pregunta hable de fechas, novedades o actualidad, usa la fecha
de publicación de cada fragmento y no presentes noticias antiguas como recientes.

context: {context}

question: {query}

answer: """
)


class Source(BaseModel):
    """Citation of the news article a chunk (and its answer) comes from.

    Attributes:
        title: Title of the source article.
        category: WordPress category of the article (e.g. "Noticias").
        published: Publication date of the article (ISO string).
        url: Canonical URL of the source article.
    """

    title: str
    category: str
    published: str
    url: str

    @classmethod
    def from_metadata(cls, metadata: dict) -> "Source":
        """Build the citation from a retrieved chunk's metadata.

        Args:
            metadata: The metadata of a stored chunk.

        Returns:
            The citation of the article the chunk comes from.
        """
        return cls(
            title=metadata["title"],
            category=metadata["category"],
            published=metadata["published"],
            url=metadata["url"],
        )


@dataclass
class Match:
    """One retrieved chunk with its citation.

    Attributes:
        source: The citation of the article the chunk comes from.
        chunk: The text of the retrieved chunk.
    """

    source: Source
    chunk: str


@dataclass
class Answer:
    """An answer with every retrieved chunk and its citation.

    Attributes:
        answer: The generated answer text.
        matches: The retrieved chunks with their citations, ordered by
            relevance (best match first); empty when nothing was found.
        confidence: The agent's self-grade ("alta", "media", "baja") when
            the mode grades itself; None for the modes that don't.
    """

    answer: str
    matches: list[Match] = field(default_factory=list)
    confidence: str | None = None


def format_docs(docs: list[Document]) -> str:
    """Join the retrieved chunks into a context with their citations.

    The publication date goes into the context so the model can answer
    questions about recency instead of treating every chunk as current.

    Args:
        docs: The retrieved chunks.

    Returns:
        One labeled block per chunk, separated by blank lines.
    """
    blocks = []
    for doc in docs:
        title = doc.metadata["title"]
        published = doc.metadata["published"]
        category = doc.metadata["category"]
        blocks.append(
            f"noticia: {title}\nfecha de publicación: {published}\ncategoría: {category}\n"
            f"texto: {doc.page_content}"
        )
    return "\n\n".join(blocks)
