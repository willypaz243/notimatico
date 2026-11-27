"""Agentic agent: the LangGraph decide-search-answer workflow as one agent."""

from langgraph.graph.state import CompiledStateGraph

from src.agents.shared import Answer, Match, Source


class AgenticAgent:
    """Answers through the injected compiled graph, best-search chunks first.

    The decide-search loop lives inside the graph (nodes in
    ``src.agents.agentic.nodes``); this class runs one question through it
    and reports every distinct chunk the searches accumulated.
    """

    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    def answer(self, question: str) -> Answer:
        """Return the final answer with the accumulated chunks, once each."""
        state = self._graph.invoke(
            {
                "question": question,
                "queries": [],
                "observations": [],
                "action": "",
                "answer": "",
                "confidence": "",
            }
        )
        return Answer(
            answer=state["answer"],
            matches=self._distinct_matches(state["observations"]),
            confidence=state["confidence"] or None,
        )

    @staticmethod
    def _distinct_matches(documents: list) -> list[Match]:
        """Keep one match per chunk text, in first-found order."""
        matches: list[Match] = []
        seen: set[str] = set()
        for document in documents:
            if document.page_content not in seen:
                seen.add(document.page_content)
                matches.append(
                    Match(
                        source=Source.from_metadata(document.metadata), chunk=document.page_content
                    )
                )
        return matches
