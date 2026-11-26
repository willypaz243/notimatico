"""Naive agent: retrieve the top-k chunks, then generate an answer with its source."""

import os
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel

# Spanish message shown when there is no chunk to ground the answer on.
NO_MATCH_ANSWER = "No encontré ninguna verificación relevante para tu pregunta."
DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = "swift-1.5-iq3_xxs"
TOP_K = 1

# RAG prompt: the LLM must answer only from the retrieved context.
PROMPT = PromptTemplate.from_template(
    """Responde en español usando solo la información del contexto.
Si el contexto no contiene la respuesta, di "No tengo información sobre eso".

context: {context}

question: {query}

answer: """
)


def format_docs(docs: list[Document]) -> str:
    """Join the retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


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


class NaiveAgent:
    """Answers a question from the most relevant chunks (retrieve → generate).

    The class behaves as a singleton: the first construction defines the
    agent that later constructions return, so the LLM and the retriever
    are built once per process.

    Attributes:
        store: Vector store holding the verification chunks.
        llm: Chat model used to generate the answer.
    """

    _instance: "NaiveAgent | None" = None
    _is_ready = False

    def __new__(cls, store: QdrantVectorStore, llm: Runnable | None = None) -> "NaiveAgent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, store: QdrantVectorStore, llm: Runnable | None = None) -> None:
        if self._is_ready:
            return
        self._retriever = store.as_retriever(search_kwargs={"k": TOP_K})
        self._llm: Runnable = llm if llm is not None else self._default_llm()
        self._answer_chain = (
            {"context": self._retriever | format_docs, "query": RunnablePassthrough()}
            | PROMPT
            | self._llm
            | StrOutputParser()
        )
        self._is_ready = True

    @classmethod
    def shared(cls) -> "NaiveAgent | None":
        """The shared instance, when one has been built."""
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the shared instance (used by tests to isolate runs)."""
        cls._instance = None

    @staticmethod
    def _default_llm() -> ChatOpenAI:
        return ChatOpenAI(
            model=DEFAULT_MODEL,
            base_url=DEFAULT_BASE_URL,
            api_key=os.environ.get("LLAMACPP_API_KEY", ""),
            temperature=0,
        )

    def answer(self, question: str) -> Answer:
        """Return the answer to the question with its source.

        The top-k chunks are retrieved from the vector store and stuffed
        into the prompt as context; the LLM is instructed to say it has no
        information when the context does not answer the question. No
        source is shown when the collection has no chunks at all.

        Args:
            question: The natural-language question.
        """
        docs = self._retriever.invoke(question)
        if not docs:
            return Answer(answer=NO_MATCH_ANSWER, source=None)
        text = self._answer_chain.invoke(question)
        return Answer(
            answer=text,
            source=Source.from_metadata(docs[0].metadata),
            chunk=docs[0].page_content,
        )
