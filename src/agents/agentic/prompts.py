"""Spanish prompts of the agentic graph: routing, sufficiency, answer, grade.

The prompt bodies are user-facing Spanish sentences the model reads as
one flowing block, so they are exempt from the line-length rule.
"""

# ruff: noqa: E501

from langchain_core.prompts import PromptTemplate

ROUTE_PROMPT = PromptTemplate.from_template(
    """Eres el coordinador de un agente que responde sobre noticias institucionales de la Universidad Mayor de San Simon (UMSS).
Hoy es {today}.

Pregunta: {question}

Si necesitas evidencias de noticias de la UMSS para responder con fuentes, decide buscar y formula la mejor consulta de busqueda (usa las palabras y la entidad central de la pregunta).
La consulta debe llevar solo palabras, sin comillas; por ejemplo: beca google. No anadas el nombre completo de la universidad si la pregunta no lo menciona.
Agrega al final de la consulta un rango de publicacion entre corchetes: [AAAA] para un anno, [AAAA:AAAA] para varios, o [AAAA-MM-DD:AAAA-MM-DD] para fechas exactas. Para preguntas sobre ultimas novedades usa [{year}].
Si la pregunta es un saludo, conversacion o conocimiento general que no requiere noticias de la UMSS, decide responder directamente.
Responde exactamente una linea, una de estas dos opciones:
Action: buscar <consulta> [rango]
Action: responder"""
)

DIRECT_PROMPT = PromptTemplate.from_template(
    """Responde en espanol, breve y amable, a la pregunta del usuario con tu conocimiento general.
Eres un asistente sobre noticias institucionales de la Universidad Mayor de San Simon (UMSS): si la pregunta esta fuera de las noticias de la UMSS, respondes igual y mencionas que tambien puedes responder sobre noticias de la UMSS con fuentes.
No inventes noticias, datos ni citas.

pregunta: {question}"""
)

SUFFICIENCY_PROMPT = PromptTemplate.from_template(
    """El agente busco noticias de la UMSS para responder la pregunta.
Hoy es {today}. Rangos ya usados: {windows}.

Pregunta: {question}
Consultas usadas: {queries}
Fragmentos encontrados hasta ahora:
{observations}

Si los fragmentos respaldan una respuesta suficiente para la pregunta, decide que el contexto es suficiente.
Si no, escribe una consulta nueva que pueda encontrar lo que falta: otras palabras, sinonimos o la entidad central. No repitas la consulta anterior.
Agrega al final un rango de publicacion entre corchetes. El rango debe empezar antes que el anterior y no terminar antes; si no, se ampliara automaticamente. Si falta informacion o los fragmentos son antiguos para una pregunta sobre novedades, amplia el rango anterior hacia atras (por ejemplo [2026] -> [2025:2026]).
Responde exactamente una linea, una de estas dos opciones:
Action: suficiente
Action: reformular <consulta> [rango]"""
)

GRADE_PROMPT = PromptTemplate.from_template(
    """Clasifica la confianza de la respuesta usando solo el contexto.
La confianza es alta si cada afirmacion de la respuesta aparece en el contexto,
media si la respuesta solo se apoya en parte del contexto,
y baja si el contexto no respalda la respuesta.
Responde solo una palabra: alta, media o baja.

contexto: {context}

respuesta: {answer}"""
)
