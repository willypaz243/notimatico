"""Graph nodes of the agentic agent: two decisions, search, answer, grade."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from src.agents.agentic.prompts import DIRECT_PROMPT, GRADE_PROMPT, ROUTE_PROMPT, SUFFICIENCY_PROMPT
from src.agents.agentic.state import AgentState
from src.agents.shared import NO_MATCH_ANSWER, PROMPT, format_docs

ACTION_PREFIX = "action:"
SEARCH_COMMAND = "buscar"
REFORMULATE_COMMAND = "reformular"


class _CommandParser:
    """Shared line scanner for the ``Action:`` protocol of the deciders.

    Reasoning preamble before the line is tolerated; without a usable
    line the command words after the prefix are simply empty, which the
    callers read as "no search" / "the context is enough".
    """

    def __init__(self, command: str) -> None:
        self._command = command

    def argument(self, text: str) -> str:
        """The words after the command on the first Action line, if any."""
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.lower().startswith(ACTION_PREFIX):
                continue
            words = stripped[len(ACTION_PREFIX) :].strip()
            if words.lower().startswith(self._command):
                return words[len(self._command) :].strip()
            return ""
        return ""


class Decision:
    """The entry router's move parsed from the model's output."""

    def __init__(self, query: str) -> None:
        self.query = query  # empty means "answer directly"

    @classmethod
    def from_text(cls, text: str) -> "Decision":
        return cls(_CommandParser(SEARCH_COMMAND).argument(text))


class Sufficiency:
    """The context grader's reformulation, empty when the chunks suffice."""

    def __init__(self, query: str) -> None:
        self.query = query  # empty means "enough context"

    @classmethod
    def from_text(cls, text: str) -> "Sufficiency":
        return cls(_CommandParser(REFORMULATE_COMMAND).argument(text))


class RouteNode:
    """First decision: search the verifications or answer directly."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        prompt = ROUTE_PROMPT.format(question=state["question"])
        return {"action": Decision.from_text(self._chain.invoke(prompt)).query}


class DirectAnswerNode:
    """Generic answer for off-topic questions, with no chunks to cite."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        return {"answer": self._chain.invoke(DIRECT_PROMPT.format(question=state["question"]))}


class SearchNode:
    """Run the chosen query through the injected retriever tool."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self._retriever = retriever

    def __call__(self, state: AgentState) -> dict:
        query = state["action"] or state["question"]
        return {"queries": [query], "observations": self._retriever.invoke(query)}


class ContextDecisionNode:
    """Second decision: the chunks support an answer, or reformulate."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        prompt = SUFFICIENCY_PROMPT.format(
            question=state["question"],
            queries=", ".join(state.get("queries", [])) or "ninguna",
            observations=format_docs(list(state.get("observations", []))) or "ninguno",
        )
        return {"action": Sufficiency.from_text(self._chain.invoke(prompt)).query}


class AnswerNode:
    """Generate the final answer from every chunk the searches accumulated."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        documents = list(state.get("observations", []))
        if not documents:
            return {"answer": NO_MATCH_ANSWER}
        prompt = PROMPT.format(context=format_docs(documents), query=state["question"])
        return {"answer": self._chain.invoke(prompt)}


GRADE_LEVELS = ("alta", "media", "baja")
# A classifier that names no level shows caution, never an invented "alta".
DEFAULT_LEVEL = "media"


class Confidence:
    """The self-grade word the classifier output contains, if any."""

    def __init__(self, level: str) -> None:
        self.level = level

    @classmethod
    def from_text(cls, text: str) -> "Confidence":
        """Take the level word appearing earliest in the output."""
        lowered = text.lower()
        found = [(lowered.find(level), level) for level in GRADE_LEVELS if level in lowered]
        if not found:
            return cls(DEFAULT_LEVEL)
        return cls(min(found)[1])


class GradeNode:
    """Ask the model to grade the generated answer against the context."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        documents = list(state.get("observations", []))
        if not documents:
            return {"confidence": ""}
        prompt = GRADE_PROMPT.format(context=format_docs(documents), answer=state.get("answer", ""))
        return {"confidence": Confidence.from_text(self._chain.invoke(prompt)).level}
