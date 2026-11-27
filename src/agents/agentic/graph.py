"""Entry point for ``langgraph dev``: the agentic graph over the real components.

LangGraph dev/Studio imports the ``graph`` symbol at startup, so the whole
agent (hybrid store, sub-queries, reranker, LLM) is assembled right here,
by the same factory the API's dependency chain uses.
"""

from src.agents.factory import (
    build_advanced_retriever_factory,
    build_agentic_graph,
    build_hybrid_vector_store,
    build_llm,
    build_rerank_compressor,
)
from src.config import get_settings

_settings = get_settings()

graph = build_agentic_graph(
    build_advanced_retriever_factory(
        build_hybrid_vector_store(),
        build_rerank_compressor(),
        build_llm(),
        candidates=_settings.agent.candidates,
    ),
    build_llm(),
    max_searches=_settings.agent.max_searches,
)
