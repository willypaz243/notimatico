"""Instantiation of the components agents share: LLM, retriever and vector store."""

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

from src.agents.agentic.nodes import AnswerNode, DecideNode, GradeNode, SearchNode
from src.agents.agentic.state import AgentState
from src.config import get_settings


def build_embeddings() -> Embeddings:
    """Create the configured embedder.

    The CPU device keeps the embedder from contending with the LLM server
    for GPU memory.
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
    while temperature stays above zero.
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
        # The local model is a reasoning model: without a budget it spends
        # most of the generation on thinking (and sometimes answers with
        # empty content). "low" keeps the demo fast.
        reasoning_effort=llm.reasoning_effort,
        extra_body={
            "top_k": llm.top_k,
            "min_p": llm.min_p,
            "repetition_penalty": llm.repetition_penalty,
        },
    )


def build_retriever(store: QdrantVectorStore) -> BaseRetriever:
    """Create the top-k retriever over a verification vector store."""
    return store.as_retriever(search_kwargs={"k": get_settings().agent.top_k})


def build_rerank_compressor() -> CrossEncoderReranker:
    """Create the cross-encoder reranking compressor for the Advanced pipeline.

    The HuggingFaceCrossEncoder wrapper loads the model with the CPU device
    on first use, keeping it from contending with the LLM server for GPU
    memory.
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
    """
    return FastEmbedSparse(model_name=get_settings().qdrant.sparse_model)


def build_vector_store() -> QdrantVectorStore:
    """Create the vector store for the configured Qdrant collection."""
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
        "Eres un asistente que reformula preguntas para buscar verificaciones "
        "en una base de datos. Escribe exactamente 2 versiones distintas de la "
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
) -> BaseRetriever:
    """Assemble the Advanced mode retrieval pipeline as one LangChain retriever.

    The LLM rewrites the question into sub-queries (plus the original one);
    each is fused inside Qdrant (dense + IDF-modified sparse, reciprocal
    rank) taking ``candidates`` points, and the union of all searches is
    reranked once by the compressor down to its ``top_n``.
    """
    hybrid_retriever = store.as_retriever(search_kwargs={"k": candidates})
    subqueries = MultiQueryRetriever.from_llm(
        retriever=hybrid_retriever,
        llm=llm,
        prompt=SUBQUERIES_PROMPT,
        include_original=True,
    )
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=subqueries)


def build_agentic_graph(
    retriever: BaseRetriever,
    llm: BaseLanguageModel,
    max_searches: int = 2,
) -> CompiledStateGraph:
    """Assemble the agentic loop as a compiled LangGraph ``StateGraph``.

    ``decide`` asks the model for one ``Action:`` line; while it asks to
    search, ``buscar`` runs the injected retriever (the Advanced pipeline
    serves as the tool) and the loop repeats up to ``max_searches``
    searches; ``answer`` generates from every accumulated chunk.
    """

    def route_after_decision(state: AgentState) -> str:
        if state.get("action") and len(state.get("queries", [])) < max_searches:
            return "buscar"
        return "answer"

    # ty cannot match langgraph's StateLike bound for a reducer-Annotated
    # TypedDict; the runtime contract is langgraph's documented schema.
    graph = StateGraph(AgentState)  # ty: ignore[invalid-argument-type]
    graph.add_node("decide", DecideNode(llm))
    graph.add_node("buscar", SearchNode(retriever))
    graph.add_node("answer", AnswerNode(llm))
    graph.add_node("grade", GradeNode(llm))
    graph.add_edge(START, "decide")
    graph.add_conditional_edges(
        "decide", route_after_decision, {"buscar": "buscar", "answer": "answer"}
    )
    graph.add_edge("buscar", "decide")
    graph.add_edge("answer", "grade")
    graph.add_edge("grade", END)
    return graph.compile()
