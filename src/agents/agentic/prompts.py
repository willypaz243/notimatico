"""Spanish prompts of the agentic graph: routing, sufficiency, answer, grade.

The prompt bodies are user-facing Spanish sentences the model reads as
one flowing block, so they are exempt from the line-length rule.
"""

# ruff: noqa: E501

from langchain_core.prompts import PromptTemplate

# The entry router decides between searching the verifications and a
# direct generic answer (greetings, off-topic, general knowledge).
ROUTE_PROMPT = PromptTemplate.from_template(
    """Eres el coordinador de un agente que responde sobre verificaciones de hechos de Bolivia Verifica.

Pregunta: {question}

Si necesitas evidencias de verificaciones para responder con fuentes, decide buscar y formula la mejor consulta de busqueda (usa las palabras y la entidad central de la pregunta).
Si la pregunta es un saludo, conversacion o conocimiento general que no requiere verificaciones, decide responder directamente.
Responde exactamente una linea, una de estas dos opciones:
Action: buscar <consulta>
Action: responder"""
)

# The direct answer shows what the agent can do without inventing facts.
DIRECT_PROMPT = PromptTemplate.from_template(
    """Responde en espanol, breve y amable, a la pregunta del usuario con tu conocimiento general.
Eres un asistente de verificaciones de hechos de Bolivia Verifica: si la pregunta esta fuera de las verificaciones, respondes igual y mencionas que tambien puedes responder sobre verificaciones con fuentes.
No inventes verificaciones, datos ni citas.

pregunta: {question}"""
)

# The context grader reformulates the search when the chunks do not
# support an answer; it never sees the answer, only question and chunks.
SUFFICIENCY_PROMPT = PromptTemplate.from_template(
    """El agente busco verificaciones para responder la pregunta.

Pregunta: {question}
Consultas usadas: {queries}
Fragmentos encontrados hasta ahora:
{observations}

Si los fragmentos respaldan una respuesta suficiente para la pregunta, decide que el contexto es suficiente.
Si no, escribe una consulta nueva que pueda encontrar lo que falta: otras palabras, sinonimos o la entidad central.
Responde exactamente una linea, una de estas dos opciones:
Action: suficiente
Action: reformular <consulta>"""
)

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
