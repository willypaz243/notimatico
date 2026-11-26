"""Naive agent: retrieve the top-k chunks, then generate an answer with its source."""

from collections.abc import Sequence

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

from src.agents.shared import Answer, Match, Source, format_docs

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


class RetrievedDocuments(BaseCallbackHandler):
    """Captures the documents a retriever run returns, so they are read once."""

    def __init__(self) -> None:
        self.documents: list[Document] = []

    def on_retriever_end(self, documents: Sequence[Document], **kwargs) -> None:
        self.documents = list(documents)


class NaiveAgent:
    """Answers a question from the most relevant chunks (retrieve → generate).

    The retriever and the LLM are injected, already built.

    Attributes:
        retriever: Retriever over the verification chunks.
        llm: Chat model used to generate the answer.
    """

    def __init__(self, retriever: BaseRetriever, llm: Runnable) -> None:

        self.__context_chain = {
            "context": retriever | format_docs,
            "query": RunnablePassthrough(),
        } | PROMPT
        self.__response_chain = llm | StrOutputParser()

    @property
    def context_chain(self):
        return self.__context_chain

    @property
    def response_chain(self):
        return self.__response_chain

    def answer(self, question: str) -> Answer:
        """Return the answer to the question with its source.

        The context chain retrieves the top-k chunks and formats the
        prompt; a callback captures the retrieved documents, so the
        retriever runs exactly once per question. The LLM only runs when
        there are chunks to ground on.

        Args:
            question: The natural-language question.
        """
        captured = RetrievedDocuments()
        prompt = self.context_chain.invoke(question, config={"callbacks": [captured]})
        if not captured.documents:
            return Answer(answer=NO_MATCH_ANSWER)
        text = self.response_chain.invoke(prompt)
        matches = [
            Match(source=Source.from_metadata(doc.metadata), chunk=doc.page_content)
            for doc in captured.documents
        ]
        return Answer(answer=text, matches=matches)
