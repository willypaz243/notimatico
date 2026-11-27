"""Instantiation of the components agents share: LLM, retriever and vector store."""

from collections.abc import Callable

from langchain_classic.retrievers import ContextualCompressionRetriever, MultiQueryRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts.prompt import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from qdrant_client import QdrantClient
from qdrant_client.models import DatetimeRange, FieldCondition, Filter

from src.agents.agentic.date_range import DateRange
from src.agents.agentic.nodes import (
    AnswerNode,
    ContextDecisionNode,
    DirectAnswerNode,
    GradeNode,
    RouteNode,
    SearchNode,
)
from src.agents.agentic.state import AgentState
from src.config import get_settings


def build_embeddings() -> Embeddings:
    """Create the configured embedder.

    The CPU device keeps the embedder from contending with the LLM server
    for GPU memory.

    Returns:
        The configured dense embedder.
    """
    qdrant = get_settings().qdrant
    return HuggingFaceEmbeddings(
        model_name=qdrant.embedding_model,
        model_kwargs={"device": qdrant.embedding_device},
    )


def build_llm() -> ChatOpenAI:
    """Create the chat model configured for answer generation.

    top_k, min_p and the repetition penalty are llama.cpp extras: they
    travel through ``extra_body`` (the strict OpenAI SDK signature
    rejects them as top-level parameters); ``seed`` is a first-class
    ChatOpenAI parameter. The fixed seed keeps the demo reproducible
    while temperature stays above zero. ``reasoning_effort`` budgets the
    local reasoning model: without it the generation is spent mostly on
    thinking, sometimes answering with empty content.

    Returns:
        The chat model configured for the demo.
    """
    llm = get_settings().llm
    return ChatOpenAI(
        model=llm.model,
        base_url=llm.base_url,
        api_key=llm.api_key.get_secret_value(),
        temperature=llm.temperature,
        top_p=llm.top_p,
        max_tokens=llm.max_tokens,
        seed=llm.seed,
        reasoning_effort=llm.reasoning_effort,
        extra_body={
            "top_k": llm.top_k,
            "min_p": llm.min_p,
            "repetition_penalty": llm.repetition_penalty,
        },
    )


def _date_filter(window: DateRange) -> Filter:
    """Qdrant condition restricting a search to the window's publication dates."""
    return Filter(
        must=[
            FieldCondition(
                key="metadata.published",
                range=DatetimeRange(gte=window.start.isoformat(), lte=window.end.isoformat()),
            )
        ]
    )


def build_retriever(store: QdrantVectorStore, window: DateRange | None = None) -> BaseRetriever:
    """Create the top-k retriever over a news vector store.

    Args:
        store: Vector store of news chunks.
        window: Optional publication-date interval to restrict the search.

    Returns:
        A retriever returning the configured ``agent.top_k`` chunks, only
        from the window when one is given.
    """
    search_kwargs: dict[str, object] = {"k": get_settings().agent.top_k}
    if window is not None:
        search_kwargs["filter"] = _date_filter(window)
    return store.as_retriever(search_kwargs=search_kwargs)


def build_rerank_compressor() -> CrossEncoderReranker:
    """Create the cross-encoder reranking compressor for the Advanced pipeline.

    The HuggingFaceCrossEncoder wrapper loads the model with the CPU device
    on first use, keeping it from contending with the LLM server for GPU
    memory.

    Returns:
        The configured cross-encoder reranker.
    """
    agent = get_settings().agent
    return CrossEncoderReranker(
        model=HuggingFaceCrossEncoder(
            model_name=agent.rerank_model,
            model_kwargs={"device": "cpu"},
        ),
        top_n=agent.top_k,
    )


def build_sparse_embeddings() -> SparseEmbeddings:
    """Create the BM25-style sparse embedder Qdrant stores alongside the dense one.

    ``Qdrant/bm25`` lowercases and folds accents when hashing tokens, so
    ``economia`` matches ``economía``; it applies no Spanish stemming.

    Returns:
        The configured sparse embedder.
    """
    return FastEmbedSparse(model_name=get_settings().qdrant.sparse_model)


def build_vector_store() -> QdrantVectorStore:
    """Create the vector store for the configured Qdrant collection.

    Returns:
        The dense-only vector store.
    """
    qdrant = get_settings().qdrant
    return QdrantVectorStore(
        QdrantClient(qdrant.url),
        qdrant.collection,
        embedding=build_embeddings(),
    )


def build_hybrid_vector_store() -> QdrantVectorStore:
    """Create the store whose searches fuse dense and sparse vectors in Qdrant.

    Points must carry both representations (``ChunkStore`` with the sparse
    embedder writes them); Qdrant fuses the two lists per query with
    reciprocal rank fusion, in a single request.

    Returns:
        The hybrid vector store for the configured collection.
    """
    qdrant = get_settings().qdrant
    return QdrantVectorStore(
        QdrantClient(qdrant.url),
        qdrant.collection,
        embedding=build_embeddings(),
        retrieval_mode=RetrievalMode.HYBRID,
        sparse_embedding=build_sparse_embeddings(),
    )


SUBQUERIES_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=(
        "Eres un asistente que reformula preguntas para buscar noticias de la "
        "UMSS en una base de datos. Escribe exactamente 2 versiones distintas de la "
        "pregunta, cada una desde un angulo diferente (sinonimos, la entidad "
        "central), que recuperen los mismos documentos. Responde solo las 2 "
        "versiones, una por linea, sin numeros ni explicaciones. "
        "Pregunta original: {question}"
    ),
)


def build_advanced_retriever(
    store: QdrantVectorStore,
    compressor: BaseDocumentCompressor,
    llm: BaseLanguageModel,
    candidates: int = 20,
    window: DateRange | None = None,
) -> BaseRetriever:
    """Assemble the Advanced mode retrieval pipeline as one LangChain retriever.

    The LLM rewrites the question into sub-queries (plus the original one);
    each is fused inside Qdrant (dense + IDF-modified sparse, reciprocal
    rank) taking ``candidates`` points, and the union of all searches is
    reranked once by the compressor down to its ``top_n``.

    Args:
        store: Hybrid vector store of news chunks.
        compressor: Reranker ordering the candidates by relevance.
        llm: Chat model writing the sub-queries.
        candidates: Points fetched from Qdrant per sub-query.
        window: Optional publication-date interval for the whole pipeline.

    Returns:
        One retriever running sub-queries, hybrid fusion and rerank.
    """
    search_kwargs: dict[str, object] = {"k": candidates}
    if window is not None:
        search_kwargs["filter"] = _date_filter(window)
    hybrid_retriever = store.as_retriever(search_kwargs=search_kwargs)
    subqueries = MultiQueryRetriever.from_llm(
        retriever=hybrid_retriever,
        llm=llm,
        prompt=SUBQUERIES_PROMPT,
        include_original=True,
    )
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=subqueries)


def build_advanced_retriever_factory(
    store: QdrantVectorStore,
    compressor: BaseDocumentCompressor,
    llm: BaseLanguageModel,
    candidates: int = 20,
) -> Callable[[DateRange | None], BaseRetriever]:
    """Create the agentic search tool, rebuilt per search with its date window.

    Args:
        store: Hybrid vector store of news chunks.
        compressor: Reranker ordering the candidates by relevance.
        llm: Chat model writing the sub-queries.
        candidates: Points fetched from Qdrant per sub-query.

    Returns:
        A factory mapping an optional date window to a full Advanced retriever.
    """

    def build(window: DateRange | None) -> BaseRetriever:
        return build_advanced_retriever(store, compressor, llm, candidates, window)

    return build


def build_agentic_graph(
    retriever_factory: Callable[[DateRange | None], BaseRetriever],
    llm: BaseLanguageModel,
    max_searches: int = 3,
) -> CompiledStateGraph:
    """Assemble the double-decision agentic loop as a compiled ``StateGraph``.

    ``decide_buscar`` routes: off-topic questions go to a generic
    ``responder_directo``; search questions go through ``buscar`` (the
    injected Advanced pipeline as the tool) into ``decide_contexto``,
    which reformulates the query while the chunks are insufficient, up
    to ``max_searches`` searches; ``responder`` generates from every
    accumulated chunk and ``confianza`` grades the result. Node names
    are Spanish because Studio shows them live during the talk.

    Args:
        retriever_factory: Builds the search tool for each chosen date window.
        llm: Chat model driving the decisions, the answer and the grade.
        max_searches: Search budget of the reformulation loop.

    Returns:
        The compiled graph, invokable with an ``AgentState`` input.
    """

    def route_entry(state: AgentState) -> str:
        return "buscar" if state.get("action") else "responder_directo"

    def route_after_search(state: AgentState) -> str:
        if len(state.get("queries", [])) < max_searches:
            return "decide_contexto"
        return "responder"

    def route_after_context(state: AgentState) -> str:
        if state.get("action"):
            return "buscar"
        return "responder"

    graph = StateGraph(AgentState)  # ty: ignore[invalid-argument-type]
    graph.add_node("decide_buscar", RouteNode(llm))
    graph.add_node("responder_directo", DirectAnswerNode(llm))
    graph.add_node("buscar", SearchNode(retriever_factory))
    graph.add_node("decide_contexto", ContextDecisionNode(llm))
    graph.add_node("responder", AnswerNode(llm))
    graph.add_node("confianza", GradeNode(llm))
    graph.add_edge(START, "decide_buscar")
    graph.add_conditional_edges(
        "decide_buscar",
        route_entry,
        {"buscar": "buscar", "responder_directo": "responder_directo"},
    )
    graph.add_edge("responder_directo", END)
    graph.add_conditional_edges(
        "buscar",
        route_after_search,
        {"decide_contexto": "decide_contexto", "responder": "responder"},
    )
    graph.add_conditional_edges(
        "decide_contexto", route_after_context, {"buscar": "buscar", "responder": "responder"}
    )
    graph.add_edge("responder", "confianza")
    graph.add_edge("confianza", END)
    return graph.compile()
