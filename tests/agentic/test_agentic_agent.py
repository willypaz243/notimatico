"""Tests of the agentic agent: double decision loop over the Advanced retriever."""

from datetime import date
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from src.agents.agentic.agent import AgenticAgent
from src.agents.agentic.date_range import DateRange
from src.agents.agentic.nodes import Confidence, Decision, RouteNode, Sufficiency
from src.agents.agentic.state import AgentState
from src.agents.factory import build_agentic_graph
from src.agents.shared import NO_MATCH_ANSWER
from tests.advanced.test_advanced_retriever import ECONOMIA, FUTBOL, PAN, make_store

WINDOW_2026 = DateRange(date(2026, 1, 1), date(2026, 12, 31))


class ScriptedChatModel(BaseChatModel):
    """Model answering from a fixed script, recording every prompt it saw."""

    responses: list[str]
    prompts: list[str] = []

    def _generate(
        self,
        messages: list,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.prompts.append(messages[0].text)
        answer = self.responses[len(self.prompts) - 1]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


class CountingRetriever(BaseRetriever):
    """Retriever delegating to an inner one, remembering every query."""

    inner: BaseRetriever
    queries: list[str] = []

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list:
        self.queries.append(query)
        return self.inner.invoke(query)


class EmptyRetriever(BaseRetriever):
    """Retriever that never finds a document."""

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list:
        return []


class RecordingFactory:
    """Builds one retriever per search, remembering the chosen date windows."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self.retriever = retriever
        self.windows: list[DateRange | None] = []

    def __call__(self, window: DateRange | None) -> BaseRetriever:
        self.windows.append(window)
        return self.retriever


def factory_for(retriever: BaseRetriever) -> RecordingFactory:
    """Factory that ignores the window, for tests focused on other behavior."""
    return RecordingFactory(retriever)


def make_agent(responses: list[str], max_searches: int = 3):
    """The agentic agent over the four-chunk toy store, scripted decisions."""
    model = ScriptedChatModel(responses=responses)
    graph = build_agentic_graph(
        factory_for(make_store().as_retriever(search_kwargs={"k": 1})),
        model,
        max_searches=max_searches,
    )
    return AgenticAgent(graph), model


def make_counting_agent(responses: list[str], max_searches: int = 3):
    """The same agent over a retriever that records every query it receives."""
    model = ScriptedChatModel(responses=responses)
    counting = CountingRetriever(inner=make_store().as_retriever(search_kwargs={"k": 1}))
    graph = build_agentic_graph(factory_for(counting), model, max_searches=max_searches)
    return AgenticAgent(graph), model, counting


def make_recording_agent(responses: list[str], max_searches: int = 3):
    """Agent whose search tool records the window chosen for every search."""
    model = ScriptedChatModel(responses=responses)
    factory = RecordingFactory(make_store().as_retriever(search_kwargs={"k": 1}))
    graph = build_agentic_graph(factory, model, max_searches=max_searches)
    return AgenticAgent(graph), model, factory


def test_decision_and_sufficiency_read_the_window():
    """The Action protocol carries both the query and the chosen date window."""
    decision = Decision.from_text("Action: buscar novedades [2026]")
    reformulation = Sufficiency.from_text("Action: reformular noticias [2024:2026]")

    assert decision.query == "novedades"
    assert decision.window == DateRange.from_text("2026")
    assert reformulation.query == "noticias"
    assert reformulation.window == DateRange.from_text("2024:2026")


def test_route_defaults_to_a_recent_window():
    """Without an explicit range, the first search favors the last year."""
    node = RouteNode(RunnableLambda(lambda _: "Action: buscar novedades"))
    state: AgentState = {
        "question": "¿Cuáles son las últimas novedades?",
        "queries": [],
        "windows": [],
        "observations": [],
        "action": "",
        "answer": "",
        "confidence": "",
    }

    action = node(state)

    assert action == {"action": "novedades", "windows": [DateRange.recent(date.today()).label]}


def test_search_uses_the_window_written_by_the_decider():
    """The retriever factory receives the window the router chose."""
    agent, _, factory = make_recording_agent(
        [
            "Action: buscar novedades [2026]",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    agent.answer("últimas novedades")

    assert factory.windows == [WINDOW_2026]


def test_reformulation_widens_the_window_when_the_model_omits_it():
    """A search that needs another query automatically reaches further back."""
    agent, _, factory = make_recording_agent(
        [
            "Action: buscar noticias [2026]",
            "Action: reformular noticias antiguas",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    agent.answer("noticias")

    assert factory.windows == [WINDOW_2026, WINDOW_2026.widened()]


def test_reformulation_can_choose_an_arbitrary_window():
    """The model may override the automatic widening with its own interval."""
    agent, _, factory = make_recording_agent(
        [
            "Action: buscar noticias [2026]",
            "Action: reformular noticias [2020:2026]",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    agent.answer("noticias")

    assert factory.windows[1] == DateRange.from_text("2020:2026")


def test_reformulation_cannot_repeat_the_previous_window():
    """A model writing the same range again falls back to automatic widening."""
    agent, _, factory = make_recording_agent(
        [
            "Action: buscar noticias [2026]",
            "Action: reformular noticias [2026-01-01:2026-12-31]",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    agent.answer("noticias")

    assert factory.windows == [WINDOW_2026, WINDOW_2026.widened()]


def test_reformulation_cannot_drop_the_newest_dates():
    """A range ending before the previous one would exclude known news."""
    agent, _, factory = make_recording_agent(
        [
            "Action: buscar noticias [2026]",
            "Action: reformular noticias [2020:2025]",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    agent.answer("noticias")

    assert factory.windows == [WINDOW_2026, WINDOW_2026.widened()]


def test_offtopic_question_gets_a_direct_answer_without_searching():
    """Given the entry decider calls the question off-topic, nothing is searched.

    Given a scripted entry decider answering "Action: responder" and a
    scripted generic answer, when the agent answers "hola", then the
    retriever was never invoked, the answer is the generic text, there
    are no matches and no confidence, and exactly 2 model calls ran
    (decide + direct answer; no search, no grading).
    """
    agent, model, counting = make_counting_agent(
        ["Action: responder", "Hola! Respondo sobre noticias de la UMSS."]
    )

    result = agent.answer("hola")

    assert counting.queries == []
    assert result.answer == "Hola! Respondo sobre noticias de la UMSS."
    assert result.matches == []
    assert result.confidence is None
    assert len(model.prompts) == 2


def test_agent_answers_accumulating_the_chunks_of_its_searches():
    """Given the context decider reformulates once, the answer uses both chunks.

    Given the entry decider searches the question, the context decider
    finds it insufficient and reformulates to a sub-query finding the
    football chunk, then finds the context sufficient, when the agent
    answers "economia nacional", then the matches hold the economy chunk
    and the football chunk (the searches accumulate), the final text is
    the scripted answer and the grade is "alta".
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: reformular seleccion futbol quito",
            "Action: suficiente",
            "La seleccion gano el partido.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    contents = [match.chunk for match in result.matches]
    assert contents == [ECONOMIA, FUTBOL]
    assert result.answer == "La seleccion gano el partido."
    assert result.confidence == "alta"


def test_agent_stops_reformulating_after_the_search_budget():
    """Given the context never suffices, the loop cuts at max_searches.

    Given the context decider reformulating on every search, when the
    agent answers with max_searches=3, then exactly three searches ran,
    the answer node generated from the accumulated chunks (its prompt
    holds economy and football), and the model ran the budgeted
    1 entry + 3 context + 1 answer + 1 grade = 6 calls.
    """
    agent, model, counting = make_counting_agent(
        [
            "Action: buscar economia nacional",
            "Action: reformular seleccion futbol quito",
            "Action: reformular pan",
            "Respuesta final.",
            "Confianza: media",
        ]
    )

    result = agent.answer("economia nacional")

    assert counting.queries == ["economia nacional", "seleccion futbol quito", "pan"]
    assert result.answer == "Respuesta final."
    assert len(model.prompts) == 5
    assert ECONOMIA in model.prompts[-2]
    assert FUTBOL in model.prompts[-2]


def test_agent_reports_a_chunk_found_by_two_searches_only_once():
    """Given both searches find the economy chunk, the match list keeps one.

    Given the entry decider searches the question and the context
    decider reformulates to the same query, when the agent answers, then
    exactly one match carries the economy chunk: the loop accumulates
    observations and the agent deduplicates by chunk.
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: reformular economia nacional",
            "Action: suficiente",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    assert [match.chunk for match in result.matches] == [ECONOMIA]


def test_parser_follows_the_action_line_among_preamble_text():
    """The parsers obey the Action line wherever it appears in the output.

    Given model outputs with a reasoning preamble, an empty search
    command, plain responder/sufficient decisions, and no Action line at
    all, then the parsed queries are "pan", "" (the search node falls
    back to the question), "" and "" (answer with what we have), and the
    sufficiency reformulations are "pan" and "" (enough).
    """
    assert Decision.from_text("Pienso un poco.\nAction: buscar pan\nbasura").query == "pan"
    assert Decision.from_text("Action: buscar").query == ""
    assert Decision.from_text("Pienso.\nAction: responder").query == ""
    assert Decision.from_text("sin instruccion").query == ""
    assert Sufficiency.from_text("Falta el precio.\nAction: reformular pan").query == "pan"
    assert Sufficiency.from_text("Action: suficiente").query == ""
    assert Sufficiency.from_text("sin instruccion").query == ""


def test_agent_searches_the_query_written_after_a_reasoning_preamble():
    """Given the Action line follows thinking text, the agent searches it.

    Given a scripted entry decider whose answer embeds "Action: buscar
    pan" after reasoning text and a context decider that finds the
    result sufficient, when the agent answers, then the pan chunk is
    retrieved (the preamble did not derail the parser) and the final
    text is the scripted answer.
    """
    agent, _ = make_agent(
        [
            "Pienso que falta el precio del pan.\nAction: buscar pan\nfin.",
            "Action: suficiente",
            "El pan subio.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    assert [match.chunk for match in result.matches] == [PAN]
    assert result.answer == "El pan subio."


def test_agent_reports_the_grade_given_by_the_classifier():
    """Given the loop ends with a graded answer, the Answer carries the grade.

    Given a scripted loop that searches, finds the context sufficient,
    answers, and the classifier replying "Confianza: alta", when the
    agent answers, then the result reports confidence "alta" next to the
    answer and its matches.
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: suficiente",
            "La economia va bien.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    assert result.confidence == "alta"
    assert [match.chunk for match in result.matches] == [ECONOMIA]


def test_confidence_parser_takes_the_earliest_level_word():
    """The parser reads the grade from the classifier's own sentences.

    Given outputs with explanation around the word, several words in one
    line, and no level word at all, then the parsed levels are "media"
    (its word), "alta" (the earliest one), and "media" (the caution
    default that never invents "alta").
    """
    assert Confidence.from_text("La respuesta es MEDIA porque cubre todo.").level == "media"
    assert (
        Confidence.from_text("Confianza: alta, aunque el contexto menciona una nota baja.").level
        == "alta"
    )
    assert Confidence.from_text("el contexto cubre la respuesta").level == "media"


def test_nothing_found_after_the_budget_answers_the_no_match_message():
    """Given every search finds nothing, the answer is the no-match message.

    Given an empty retriever, the entry decider searching, the context
    decider reformulating once, when the agent answers, then the answer
    is the "no encontré" message, with no matches and no confidence
    (the grade is skipped when nothing grounds the answer).
    """
    model = ScriptedChatModel(
        responses=[
            "Action: buscar economia nacional",
            "Action: reformular pan",
        ]
    )
    graph = build_agentic_graph(lambda _: EmptyRetriever(), model, max_searches=2)

    result = AgenticAgent(graph).answer("economia nacional")

    assert result.answer == NO_MATCH_ANSWER
    assert result.matches == []
    assert result.confidence is None
