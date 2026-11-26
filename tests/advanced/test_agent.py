"""Tests of the Advanced agent: one hybrid retriever, one LLM, citations."""

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from src.agents.advanced.agent import AdvancedAgent
from src.agents.shared import NO_MATCH_ANSWER

LEXICAL_CHUNK = Document(
    page_content="Los maestros protestaron durante el gobierno de Evo Morales.",
    metadata={
        "title": "Es falso que los maestros no protestaron",
        "verdict": "Falso",
        "published": "2026-11-18",
        "url": "https://boliviaverifica.bo/maestros/",
    },
)
OTHER_CHUNK = Document(
    page_content="Una verificación sobre la economía nacional.",
    metadata={
        "title": "Economía",
        "verdict": "Verdadero",
        "published": "2026-11-17",
        "url": "https://boliviaverifica.bo/economia/",
    },
)


class FakeRetriever(BaseRetriever):
    """LangChain retriever returning fixed documents, recording every query."""

    documents: list[Document] = []
    queries: list[str] = []

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.queries.append(query)
        return list(self.documents)


class RetrieverThatFindsNothing(BaseRetriever):
    """Retriever with no candidates, to exercise the no-match answer."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return []


class FakeLLM:
    """Records the prompts and returns a fixed answer without calling a server."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: Any) -> AIMessage:
        self.prompts.append(str(prompt))
        return AIMessage(content="Es falso.")


def test_advanced_agent_answers_from_a_single_retriever():
    """Given one hybrid retriever, the agent invokes it and cites its documents.

    Given a retriever holding the Evo Morales chunk and the economy chunk,
    when the agent answers "Evo Morales protestaron", then the retriever was
    invoked exactly once with the question, both chunks reach the prompt, and
    the matches carry them in retriever order with their citation metadata.
    """
    retriever = FakeRetriever(documents=[LEXICAL_CHUNK, OTHER_CHUNK])
    llm = FakeLLM()
    agent = AdvancedAgent(retriever, RunnableLambda(llm))

    result = agent.answer("Evo Morales protestaron")

    assert retriever.queries == ["Evo Morales protestaron"]
    assert LEXICAL_CHUNK.page_content in llm.prompts[0]
    assert result.answer == "Es falso."
    assert [m.chunk for m in result.matches] == [
        LEXICAL_CHUNK.page_content,
        OTHER_CHUNK.page_content,
    ]
    assert result.matches[0].source.url == LEXICAL_CHUNK.metadata["url"]


def test_advanced_agent_without_matches_does_not_call_the_llm():
    """Given a retriever finding nothing, the agent answers without the LLM.

    Given an empty retriever, when the agent answers any question, then the
    answer is the no-match sentence, there are no matches, and the LLM was
    never called.
    """
    llm = FakeLLM()
    agent = AdvancedAgent(RetrieverThatFindsNothing(), RunnableLambda(llm))

    result = agent.answer("una pregunta cualquiera")

    assert result.answer == NO_MATCH_ANSWER
    assert result.matches == []
    assert llm.prompts == []
