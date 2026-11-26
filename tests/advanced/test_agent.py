"""Tests of the Advanced agent: hybrid candidates ordered by a reranker."""

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.agents.advanced.agent import AdvancedAgent, fuse
from src.agents.advanced.lexical import LexicalIndex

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


class VectorSearchThatFindsNothing:
    """Vector side that returns no candidates, so only lexical can feed the agent."""

    def __call__(self, query: str) -> list[Document]:
        return []


class RecordingReranker:
    """Reranker that records what it received and keeps the given order."""

    def __init__(self) -> None:
        self.seen: list[list[Document]] = []

    def __call__(self, query: str, documents: list[Document]) -> list[Document]:
        self.seen.append(list(documents))
        return list(documents)


class FakeLLM:
    """Records the prompts and returns a fixed answer without calling a server."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: Any) -> AIMessage:
        self.prompts.append(str(prompt))
        return AIMessage(content="Es falso.")


def test_fusion_has_no_duplicates():
    """Given both searches find the same chunk, fusion keeps a single copy.

    Given a vector list with the Evo Morales chunk and a lexical list with
    a separate copy of that chunk plus another one, fusion returns two
    documents: the chunk once (vector side first) and the lexical-only one,
    with no duplicated chunk.
    """
    copy_of_lexical_chunk = Document(
        page_content=LEXICAL_CHUNK.page_content,
        metadata=dict(LEXICAL_CHUNK.metadata),
    )

    fused = fuse([LEXICAL_CHUNK], [copy_of_lexical_chunk, OTHER_CHUNK])

    same_chunk = [d for d in fused if d.page_content == LEXICAL_CHUNK.page_content]
    assert len(same_chunk) == 1
    assert len(fused) == 2
    assert fused[0] is LEXICAL_CHUNK
    assert fused[1] is OTHER_CHUNK


THIRD_CHUNK = Document(
    page_content="Sobre el precio del pan en los mercados.",
    metadata={
        "title": "Pan",
        "verdict": "Verdadero",
        "published": "2026-11-16",
        "url": "https://boliviaverifica.bo/pan/",
    },
)


class VectorThatFinds:
    """Vector side returning fixed documents."""

    def __init__(self, documents: list[Document]) -> None:
        self._documents = documents

    def __call__(self, query: str) -> list[Document]:
        return list(self._documents)


class FixedOrderReranker:
    """Reranker returning a fixed order and recording the candidates received."""

    def __init__(self, order: list[Document]) -> None:
        self._order = order
        self.received: list[Document] = []

    def __call__(self, query: str, documents: list[Document]) -> list[Document]:
        self.received = list(documents)
        return list(self._order)


def test_matches_follow_reranker_order_and_top_k():
    """Given three candidates, the matches follow the reranker order cut at top_k.

    Given candidates from both searches, when the reranker orders them
    [pan, maestros, economia] and top_k is 2, then the matches carry the pan
    chunk first and the maestros chunk second, the reranker saw the three
    candidates and nothing else reaches the prompt.
    """
    reranker = FixedOrderReranker([THIRD_CHUNK, LEXICAL_CHUNK, OTHER_CHUNK])
    llm = FakeLLM()
    agent = AdvancedAgent(
        VectorThatFinds([LEXICAL_CHUNK, THIRD_CHUNK]),
        LexicalIndex([THIRD_CHUNK, OTHER_CHUNK]),
        reranker,
        RunnableLambda(llm),
        top_k=2,
    )

    result = agent.answer("pan economia maestros")

    assert len(reranker.received) == 3
    assert [m.chunk for m in result.matches] == [
        THIRD_CHUNK.page_content,
        LEXICAL_CHUNK.page_content,
    ]
    assert OTHER_CHUNK.page_content not in llm.prompts[0]


def test_lexical_only_candidate_reaches_the_answer():
    """Given vector search missing the chunk, the lexical candidate reaches the answer.

    Given a vector side that finds nothing and a lexical index holding the
    chunk about Evo Morales, when the agent answers "Evo Morales protestaron",
    then the chunk is offered to the reranker, the prompt is stuffed with its
    text, and the answer carries it as the first match.
    """
    reranker = RecordingReranker()
    llm = FakeLLM()
    agent = AdvancedAgent(
        VectorSearchThatFindsNothing(),
        LexicalIndex([LEXICAL_CHUNK, OTHER_CHUNK]),
        reranker,
        RunnableLambda(llm),
        top_k=2,
    )

    result = agent.answer("Evo Morales protestaron")

    assert LEXICAL_CHUNK in reranker.seen[0]
    assert LEXICAL_CHUNK.page_content in llm.prompts[0]
    assert result.answer == "Es falso."
    assert result.matches[0].chunk == LEXICAL_CHUNK.page_content
    assert result.matches[0].source.url == LEXICAL_CHUNK.metadata["url"]
