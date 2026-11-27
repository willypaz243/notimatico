"""Graph nodes of the agentic agent: decide, search, answer."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from src.agents.agentic.state import AgentState
from src.agents.shared import NO_MATCH_ANSWER, PROMPT, format_docs

# The decision is one line the parser obeys; the local 3B model follows a
# literal two-option format better than a free-form instruction.
DECISION_PROMPT = PromptTemplate.from_template(
    """Eres un agente que responde usando verificaciones de hechos.

Pregunta: {question}
Consultas ya buscadas: {queries}
Fragmentos encontrados hasta ahora:
{observations}

Si los fragmentos alcanzan para responder, decide responder.
Si falta informacion, escribe una consulta nueva para buscar.
Responde exactamente una linea, una de estas dos opciones:
Action: buscar <consulta>
Action: responder"""
)

ACTION_PREFIX = "action:"
SEARCH_COMMAND = "buscar"


class Decision:
    """The agent's next move, parsed line by line from the model's output.

    Reasoning preamble before the ``Action:`` line is tolerated; without a
    usable line the agent answers with what it already has.
    """

    def __init__(self, query: str) -> None:
        self.query = query  # empty means "answer now"

    @classmethod
    def from_text(cls, text: str) -> "Decision":
        """Take the command from the first ``Action:`` line found."""
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.lower().startswith(ACTION_PREFIX):
                continue
            command = stripped[len(ACTION_PREFIX) :].strip()
            if command.lower().startswith(SEARCH_COMMAND):
                return cls(command[len(SEARCH_COMMAND) :].strip())
            return cls("")
        return cls("")


class DecideNode:
    """Ask the model for the next move and store its query in the state."""

    def __init__(self, llm: Runnable) -> None:
        self._chain = llm | StrOutputParser()

    def __call__(self, state: AgentState) -> dict:
        prompt = DECISION_PROMPT.format(
            question=state["question"],
            queries=", ".join(state.get("queries", [])) or "ninguna",
            observations=format_docs(list(state.get("observations", []))) or "ninguno",
        )
        return {"action": Decision.from_text(self._chain.invoke(prompt)).query}


class SearchNode:
    """Run the chosen query through the injected retriever tool."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self._retriever = retriever

    def __call__(self, state: AgentState) -> dict:
        query = state["action"] or state["question"]
        return {"queries": [query], "observations": self._retriever.invoke(query)}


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


# The grade judges only the answer's grounding in the context, so the
# classifier sees both and picks one of three Spanish words.
GRADE_PROMPT = PromptTemplate.from_template(
    """Clasifica la confianza de la respuesta usando solo el contexto.
La confianza es alta si cada afirmacion de la respuesta aparece en el contexto,
media si la respuesta solo se apoya en parte del contexto,
y baja si el contexto no respalda la respuesta.
Responde solo una palabra: alta, media o baja.

contexto: {context}

respuesta: {answer}"""
)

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
