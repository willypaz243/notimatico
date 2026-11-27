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
    """

    def __init__(self, query: str) -> None:
        self.query = query

    @classmethod
    def from_text(cls, text: str) -> "Decision":
        """Parse the router's ``Action: buscar`` protocol.

        Args:
            text: Raw model output, preamble included.

        Returns:
            A decision whose query is the written search, empty to answer
            directly.
        """
        return cls(_CommandParser(SEARCH_COMMAND).argument(text))


class Sufficiency:
    """The context grader's reformulation parsed from its output.

    Attributes:
        query: The reformulated search to run, empty when the chunks suffice.
    """

    def __init__(self, query: str) -> None:
        self.query = query

    @classmethod
    def from_text(cls, text: str) -> "Sufficiency":
        """Parse the grader's ``Action: reformular`` protocol.

        Args:
            text: Raw model output, preamble included.

        Returns:
            A sufficiency whose query is the reformulation to search
            next, empty when the context is enough.
        """
        return cls(_CommandParser(REFORMULATE_COMMAND).argument(text))


class RouteNode:
    """First decision: search the verifications or answer directly."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        """Choose the query to search for the question.

        Args:
            state: Graph state holding the question.

        Returns:
            A partial state whose ``action`` is the query to search,
            empty to answer directly.
        """
        prompt = ROUTE_PROMPT.format(question=state["question"])
        return {"action": Decision.from_text(self._chain.invoke(prompt)).query}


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
    """Run the chosen query through the injected retriever tool."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self._retriever = retriever

    def __call__(self, state: AgentState) -> dict:
        """Search the pending action, falling back to the question.

        Args:
            state: Graph state holding the pending ``action`` query.

        Returns:
            A partial state appending the query to ``queries`` and its
            found chunks to ``observations``.
        """
        query = state["action"] or state["question"]
        return {"queries": [query], "observations": self._retriever.invoke(query)}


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
            search next, empty when the context suffices.
        """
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
