"""Advanced agent: answer from one hybrid retrieval pipeline, reranked inside."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from src.agents.shared import NO_MATCH_ANSWER, PROMPT, Answer, Match, Source, format_docs


class AdvancedAgent:
    """Answers from the documents one hybrid retriever returns, best first.

    Fusion and reranking live inside the injected LangChain retriever
    (ensemble + compression composition); the prompt and answer shape are
    shared with the Naive agent.
    """

    def __init__(self, retriever: BaseRetriever, llm: Runnable) -> None:
        self._retriever = retriever
        self._answer_chain = llm | StrOutputParser()

    def answer(self, question: str) -> Answer:
        """Return the answer with the reranked matches, best first."""
        documents = self._retriever.invoke(question)
        if not documents:
            return Answer(answer=NO_MATCH_ANSWER)
        prompt = PROMPT.format(context=format_docs(documents), query=question)
        text = self._answer_chain.invoke(prompt)
        matches = [
            Match(source=Source.from_metadata(document.metadata), chunk=document.page_content)
            for document in documents
        ]
        return Answer(answer=text, matches=matches)
