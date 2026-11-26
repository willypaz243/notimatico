"""Naive agent: retrieve the top-k chunks, then generate an answer with its source."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore

from src.agents.shared import Answer, Source, format_docs
from src.config import get_settings

# Spanish message shown when there is no chunk to ground the answer on.
NO_MATCH_ANSWER = "No encontré ninguna verificación relevante para tu pregunta."

# RAG prompt: the LLM must answer only from the retrieved context.
PROMPT = PromptTemplate.from_template(
    """Responde en español usando solo la información del contexto.
Si el contexto no contiene la respuesta, di "No tengo información sobre eso".

context: {context}

question: {query}

answer: """
)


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
        self._retriever = store.as_retriever(
            search_kwargs={"k": get_settings().agent.top_k},
        )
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
        llm = get_settings().llm
        return ChatOpenAI(
            model=llm.model,
            base_url=llm.base_url,
            api_key=llm.api_key.get_secret_value(),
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
