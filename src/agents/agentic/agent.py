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
        """Bind the agent to a compiled agentic graph.

        Args:
            graph: Compiled graph from ``build_agentic_graph``.
        """
        self._graph = graph

    def answer(self, question: str) -> Answer:
        """Run one question through the graph and report its result.

        Args:
            question: The natural-language question.

        Returns:
            The final answer with every distinct chunk its searches
            accumulated and the grade word, if the loop graded it.
        """
        state = self._graph.invoke(
            {
                "question": question,
                "queries": [],
                "windows": [],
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
