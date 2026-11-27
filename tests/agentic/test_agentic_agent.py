"""Tests of the agentic agent: decide-search loop over the Advanced retriever."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever

from src.agents.agentic.agent import AgenticAgent
from src.agents.agentic.nodes import Confidence, Decision
from src.agents.factory import build_agentic_graph
from src.agents.shared import NO_MATCH_ANSWER
from tests.advanced.test_advanced_retriever import ECONOMIA, FUTBOL, PAN, make_store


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


def make_agent(responses: list[str]):
    """The agentic agent over the four-chunk toy store, scripted decisions."""
    model = ScriptedChatModel(responses=responses)
    graph = build_agentic_graph(
        make_store().as_retriever(search_kwargs={"k": 1}), model, max_searches=2
    )
    return AgenticAgent(graph), model


def test_agent_answers_accumulating_the_chunks_of_its_searches():
    """Given the decider asks for two searches, the answer uses both chunks.

    Given a scripted decider that searches the question, then a sub-query
    finding the football chunk, then decides to answer, when the agent
    answers "economia nacional", then the matches hold the economy chunk
    and the football chunk (the searches accumulate), and the final text
    is the scripted answer.
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: buscar seleccion futbol quito",
            "Action: responder",
            "La seleccion gano el partido.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    contents = [match.chunk for match in result.matches]
    assert contents == [ECONOMIA, FUTBOL]
    assert result.answer == "La seleccion gano el partido."


def test_agent_answers_without_searching_when_the_decider_says_responder():
    """Given the decider answers at once, no search and no generation run.

    Given a scripted decider answering "Action: responder" over a
    retriever that counts invocations, when the agent answers, then the
    retriever was never invoked, the answer is the no-information message
    and the model was asked exactly once (the wasted generation is the
    budget the demo cannot spend).
    """
    counting_retriever = CountingRetriever(inner=make_store().as_retriever(search_kwargs={"k": 1}))
    model = ScriptedChatModel(responses=["Action: responder"])
    graph = build_agentic_graph(counting_retriever, model, max_searches=2)

    result = AgenticAgent(graph).answer("hola")

    assert counting_retriever.queries == []
    assert result.answer == NO_MATCH_ANSWER
    assert result.matches == []
    assert len(model.prompts) == 1


def test_agent_stops_searching_after_the_search_budget():
    """Given a decider that never stops, the loop cuts at max_searches.

    Given a scripted decider asking for a third search after two, when
    the agent answers, then exactly two searches ran, the answer node
    generated from both accumulated chunks (its prompt holds both), and
    the model ran the budgeted 3 decisions + 1 generation + 1 grade = 5
    calls.
    """
    inner = make_store().as_retriever(search_kwargs={"k": 1})
    counting_retriever = CountingRetriever(inner=inner)
    model = ScriptedChatModel(
        responses=[
            "Action: buscar economia nacional",
            "Action: buscar seleccion futbol quito",
            "Action: buscar pan",
            "Respuesta final.",
            "Confianza: media",
        ]
    )
    graph = build_agentic_graph(counting_retriever, model, max_searches=2)

    result = AgenticAgent(graph).answer("economia nacional")

    assert counting_retriever.queries == ["economia nacional", "seleccion futbol quito"]
    assert result.answer == "Respuesta final."
    assert len(model.prompts) == 5
    assert ECONOMIA in model.prompts[-1]
    assert FUTBOL in model.prompts[-1]


def test_agent_reports_a_chunk_found_by_two_searches_only_once():
    """Given both searches find the economy chunk, the match list keeps one.

    Given a scripted decider that searches the same query twice, when the
    agent answers, then exactly one match carries the economy chunk: the
    loop accumulates observations and the agent deduplicates by chunk.
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: buscar economia nacional",
            "Action: responder",
            "Respuesta.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    assert [match.chunk for match in result.matches] == [ECONOMIA]


def test_parser_follows_the_action_line_among_preamble_text():
    """The parser obeys the Action line wherever it appears in the output.

    Given model outputs with a reasoning preamble, an empty search
    command, a plain responder, and no Action line at all, then the
    parsed queries are "pan", "" (the search node falls back to the
    question), "" and "" (answer with what we have).
    """
    assert Decision.from_text("Pienso un poco.\nAction: buscar pan\nbasura").query == "pan"
    assert Decision.from_text("Action: buscar").query == ""
    assert Decision.from_text("Pienso.\nAction: responder").query == ""
    assert Decision.from_text("sin instruccion").query == ""


def test_agent_searches_the_query_written_after_a_reasoning_preamble():
    """Given the Action line follows thinking text, the agent searches it.

    Given a scripted decider whose first answer embeds "Action: buscar
    pan" after reasoning text, when the agent answers, then the pan
    chunk is retrieved (the preamble did not derail the parser) and the
    final text is the scripted answer.
    """
    agent, _ = make_agent(
        [
            "Pienso que falta el precio del pan.\nAction: buscar pan\nfin.",
            "Action: responder",
            "El pan subio.",
            "Confianza: alta",
        ]
    )

    result = agent.answer("economia nacional")

    assert [match.chunk for match in result.matches] == [PAN]
    assert result.answer == "El pan subio."


def test_agent_reports_the_grade_given_by_the_classifier():
    """Given the loop ends with a graded answer, the Answer carries the grade.

    Given a scripted loop that searches, answers, and the classifier
    replying "Confianza: alta", when the agent answers, then the result
    reports confidence "alta" next to the answer and its matches.
    """
    agent, _ = make_agent(
        [
            "Action: buscar economia nacional",
            "Action: responder",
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
