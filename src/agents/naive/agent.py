"""Naive agent: retrieve the top-k chunks, then generate an answer with its source."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

from src.agents.shared import Answer, Source, format_docs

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

    The retriever and the LLM are injected, already built.

    Attributes:
        retriever: Retriever over the verification chunks.
        llm: Chat model used to generate the answer.
    """

    def __init__(self, retriever: BaseRetriever, llm: Runnable) -> None:
        self._retriever = retriever
        self._llm = llm
        self._answer_chain = (
            {"context": self._retriever | format_docs, "query": RunnablePassthrough()}
            | PROMPT
            | self._llm
            | StrOutputParser()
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
