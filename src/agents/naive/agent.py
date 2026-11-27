"""Naive agent: retrieve the top-k chunks, then generate an answer with its source."""

from collections.abc import Sequence

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

from src.agents.shared import NO_MATCH_ANSWER, PROMPT, Answer, Match, Source, format_docs


class RetrievedDocuments(BaseCallbackHandler):
    """Captures the documents a retriever run returns, so they are read once."""

    def __init__(self) -> None:
        self.documents: list[Document] = []

    def on_retriever_end(self, documents: Sequence[Document], **kwargs) -> None:
        """Remember the documents the retriever just returned."""
        self.documents = list(documents)


class NaiveAgent:
    """Answers a question from the most relevant chunks (retrieve → generate).

    The retriever and the LLM are injected, already built, and composed
    into a context chain (retrieval + prompt) and a response chain (LLM).
    """

    def __init__(self, retriever: BaseRetriever, llm: Runnable) -> None:
        """Compose the retrieve-and-prompt chain and the generation chain.

        Args:
            retriever: Retriever finding the most relevant chunks.
            llm: Chat model generating the answer.
        """
        self.__context_chain = {
            "context": retriever | format_docs,
            "query": RunnablePassthrough(),
        } | PROMPT
        self.__response_chain = llm | StrOutputParser()

    @property
    def context_chain(self):
        """Chain that retrieves the chunks and formats the answer prompt."""
        return self.__context_chain

    @property
    def response_chain(self):
        """Chain that generates the answer text from the prompt."""
        return self.__response_chain

    def answer(self, question: str) -> Answer:
        """Return the answer to the question with every retrieved chunk.

        The context chain retrieves the top-k chunks and formats the
        prompt; a callback captures the retrieved documents, so the
        retriever runs exactly once per question. The LLM only runs when
        there are chunks to ground on.

        Args:
            question: The natural-language question.

        Returns:
            The generated answer with every retrieved chunk and its
            citation, or the no-match message when nothing was found.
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
