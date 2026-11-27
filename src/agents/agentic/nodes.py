"""Graph nodes of the agentic agent: two decisions, search, answer, grade."""

import re
from collections.abc import Callable
from datetime import date

from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from src.agents.agentic.date_range import DateRange
from src.agents.agentic.prompts import DIRECT_PROMPT, GRADE_PROMPT, ROUTE_PROMPT, SUFFICIENCY_PROMPT
from src.agents.agentic.state import AgentState
from src.agents.shared import NO_MATCH_ANSWER, PROMPT, format_docs

ACTION_PREFIX = "action:"
SEARCH_COMMAND = "buscar"
REFORMULATE_COMMAND = "reformular"
WINDOW_SUFFIX = re.compile(r"\[([^\]]+)\]\s*$")

RetrieverFactory = Callable[[DateRange | None], BaseRetriever]


def _split_window(argument: str) -> tuple[str, str]:
    """Separate the search query from a trailing ``[range]`` annotation.

    Args:
        argument: Raw words following an Action command.

    Returns:
        The query without the annotation and the range text (empty if
        the model wrote none).
    """
    match = WINDOW_SUFFIX.search(argument)
    if match is None:
        return argument.strip(), ""
    return argument[: match.start()].strip(), match[1].strip()


class _CommandParser:
    """Line scanner of the ``Action:`` protocol shared by the two deciders.

    A reasoning preamble before the Action line is tolerated; a missing
    Action line yields an empty argument, which the callers read as
    "answer directly" / "the context is enough".
    """

    def __init__(self, command: str) -> None:
        self._command = command

    def argument(self, text: str) -> str:
        """Read the words following the command on the first Action line.

        Args:
            text: Raw model output, preamble included.

        Returns:
            The command argument, empty when the line is missing, is a
            different command, or carries no words.
        """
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
    """The entry router's move parsed from the model's output.

    Attributes:
        query: The search query the router wrote, empty to answer directly.
        window: The publication-date range written in brackets, if any.
    """

    def __init__(self, query: str, window: DateRange | None = None) -> None:
        self.query = query
        self.window = window

    @classmethod
    def from_text(cls, text: str) -> "Decision":
        """Parse the router's ``Action: buscar`` protocol.

        Args:
            text: Raw model output, preamble included.

        Returns:
            A decision whose query is the written search and whose window
            is the bracketed range, empty when it wants to answer directly.
        """
        query, window = _split_window(_CommandParser(SEARCH_COMMAND).argument(text))
        return cls(query, DateRange.from_text(window))


class Sufficiency:
    """The context grader's reformulation parsed from its output.

    Attributes:
        query: The reformulated search to run, empty when the chunks suffice.
        window: The publication-date range written in brackets, if any.
    """

    def __init__(self, query: str, window: DateRange | None = None) -> None:
        self.query = query
        self.window = window

    @classmethod
    def from_text(cls, text: str) -> "Sufficiency":
        """Parse the grader's ``Action: reformular`` protocol.

        Args:
            text: Raw model output, preamble included.

        Returns:
            A sufficiency with the reformulated query and its optional
            window, empty when the context is enough.
        """
        query, window = _split_window(_CommandParser(REFORMULATE_COMMAND).argument(text))
        return cls(query, DateRange.from_text(window))


class RouteNode:
    """First decision: search the news or answer directly."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        """Choose the query to search for the question.

        Args:
            state: Graph state holding the question.

        Returns:
            A partial state whose ``action`` is the query to search and
            ``windows`` its chosen date range, empty to answer directly.
        """
        today = date.today()
        decision = Decision.from_text(
            self._chain.invoke(
                ROUTE_PROMPT.format(
                    question=state["question"], today=today.isoformat(), year=today.year
                )
            )
        )
        if not decision.query:
            return {"action": ""}
        window = decision.window or DateRange.recent(today)
        return {"action": decision.query, "windows": [window.label]}


class DirectAnswerNode:
    """Generic answer for off-topic questions, with no chunks to cite."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        """Answer the question with general knowledge.

        Args:
            state: Graph state holding the question.

        Returns:
            A partial state whose ``answer`` is the generic reply.
        """
        return {"answer": self._chain.invoke(DIRECT_PROMPT.format(question=state["question"]))}


class SearchNode:
    """Run the chosen query through a retriever built for its date window."""

    def __init__(self, factory: RetrieverFactory) -> None:
        self._factory = factory

    def __call__(self, state: AgentState) -> dict:
        """Search the pending action, falling back to the question.

        Args:
            state: Graph state holding the pending ``action`` query and
                the date window chosen for it.

        Returns:
            A partial state appending the query to ``queries`` and its
            found chunks to ``observations``.
        """
        query = state["action"] or state["question"]
        labels = state.get("windows", [])
        window = DateRange.from_text(labels[-1]) if labels else None
        return {"queries": [query], "observations": self._factory(window).invoke(query)}


class ContextDecisionNode:
    """Second decision: the chunks support an answer, or reformulate."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        """Judge whether the accumulated chunks back an answer.

        Args:
            state: Graph state holding the question, the queries used and
                the chunks found so far.

        Returns:
            A partial state whose ``action`` is the reformulation to
            search next and ``windows`` its date range, empty when the
            context suffices. An explicitly written range is honored only
            when it truly widens the previous one.
        """
        today = date.today()
        labels = state.get("windows", [])
        previous = DateRange.from_text(labels[-1]) if labels else None
        prompt = SUFFICIENCY_PROMPT.format(
            question=state["question"],
            queries=", ".join(state.get("queries", [])) or "ninguna",
            windows=", ".join(labels) or "ninguno",
            observations=format_docs(list(state.get("observations", []))) or "ninguno",
            today=today.isoformat(),
            year=today.year,
        )
        decision = Sufficiency.from_text(self._chain.invoke(prompt))
        if not state.get("observations") and not decision.query:
            decision = Sufficiency(state["question"])
        if not decision.query:
            return {"action": ""}
        window = decision.window or (previous.widened() if previous else DateRange.recent(today))
        if previous is not None and not window.widens(previous):
            window = previous.widened()
        return {"action": decision.query, "windows": [window.label]}


class AnswerNode:
    """Generate the final answer from every chunk the searches accumulated."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        """Ground the answer in the accumulated chunks.

        Args:
            state: Graph state holding the question and the chunks found.

        Returns:
            A partial state whose ``answer`` is generated from the
            chunks, or the no-match message when there are none.
        """
        documents = list(state.get("observations", []))
        if not documents:
            return {"answer": NO_MATCH_ANSWER}
        prompt = PROMPT.format(context=format_docs(documents), query=state["question"])
        return {"answer": self._chain.invoke(prompt)}


GRADE_LEVELS = ("alta", "media", "baja")
DEFAULT_LEVEL = "media"


class Confidence:
    """The self-grade word the classifier output contains, if any.

    A classifier that names no level gets the caution default, never an
    invented "alta".

    Attributes:
        level: One of ``GRADE_LEVELS``.
    """

    def __init__(self, level: str) -> None:
        self.level = level

    @classmethod
    def from_text(cls, text: str) -> "Confidence":
        """Pick the level word appearing earliest in the output.

        Args:
            text: Raw classifier output, explanation included.

        Returns:
            A confidence with the earliest level word, or the caution
            default when the output names none.
        """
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
        """Grade how well the context grounds the generated answer.

        Args:
            state: Graph state holding the answer and its chunks.

        Returns:
            A partial state whose ``confidence`` is the grade word,
            empty when no chunk grounds the answer.
        """
        documents = list(state.get("observations", []))
        if not documents:
            return {"confidence": ""}
        prompt = GRADE_PROMPT.format(context=format_docs(documents), answer=state.get("answer", ""))
        return {"confidence": Confidence.from_text(self._chain.invoke(prompt)).level}
