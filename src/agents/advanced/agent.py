"""Advanced agent: hybrid retrieval (vector + lexical) ordered by a reranker."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from src.agents.advanced.lexical import LexicalIndex
from src.agents.shared import NO_MATCH_ANSWER, PROMPT, Answer, Match, Source, format_docs

Reranker = Callable[[str, list[Document]], list[Document]]


def fuse(vector_documents: list[Document], lexical_documents: list[Document]) -> list[Document]:
    """Join both candidate lists keeping one copy of each chunk."""
    seen: set[tuple[str, str]] = set()
    fused: list[Document] = []
    for document in [*vector_documents, *lexical_documents]:
        key = (document.metadata["url"], document.page_content)
        if key in seen:
            continue
        seen.add(key)
        fused.append(document)
    return fused


class AdvancedAgent:
    """Answers from candidates gathered by vector and lexical search, reranked.

    The vector side, the lexical index, the reranker and the LLM are injected,
    already built; the prompt and answer shape are shared with the Naive agent.
    """

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        lexical_index: LexicalIndex,
        reranker: Reranker,
        llm: Runnable,
        top_k: int = 5,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._lexical_index = lexical_index
        self._reranker = reranker
        self._answer_chain = llm | StrOutputParser()
        self._top_k = top_k

    def answer(self, question: str) -> Answer:
        """Return the answer with the reranked matches, best first.

        Both searches propose candidates, the fusion drops duplicated chunks
        and the reranker orders them; only the top-k reach the prompt.
        """
        candidates = fuse(
            self._vector_retriever.invoke(question),
            self._lexical_index.search(question, self._top_k),
        )
        if not candidates:
            return Answer(answer=NO_MATCH_ANSWER)
        ranked = self._reranker(question, candidates)[: self._top_k]
        prompt = PROMPT.format(context=format_docs(ranked), query=question)
        text = self._answer_chain.invoke(prompt)
        matches = [
            Match(source=Source.from_metadata(document.metadata), chunk=document.page_content)
            for document in ranked
        ]
        return Answer(answer=text, matches=matches)
