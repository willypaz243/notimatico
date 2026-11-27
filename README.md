# Notimático

**Sistema RAG de demostración sobre las noticias institucionales de la UMSS**,
diseñado para comparar en vivo los tres niveles de madurez de un sistema de
recuperación aumentada por generación (RAG): **naive**, **avanzado** y
**agentic**. Todo se ejecuta en local: modelo de lenguaje propio vía Ollama,
embeddings y re-ranking con modelos abiertos, y base vectorial Qdrant en
Docker. No se envía nada a servicios comerciales.

La pregunta central que responde la demo: *¿qué gana cada nivel de RAG y
cuándo conviene cada uno?*

## Qué hace

- **Recolecta** las noticias públicas de [umss.edu.bo](https://www.umss.edu.bo)
  desde su API REST de WordPress (solo la categoría *Noticias*).
- **Indexa** cada artículo troceado en fragmentos (`chunks`) con dos
  representaciones en la misma colección de Qdrant: vectores densos
  multilingües y vectores dispersos BM25 (búsqueda híbrida).
- **Responde** preguntas en español citando las noticias de donde salió cada
  fragmento, con su título, categoría y fecha de publicación.

## Los tres modos

| Modo | Recuperación | Decisión | Qué demuestra |
| --- | --- | --- | --- |
| `naive` | Búsqueda vectorial densa, top-k | Ninguna | La base de todo RAG: funciona, sin más |
| `advanced` | Búsqueda híbrida (densa + BM25), consulta multi-variante y re-ranking con cross-encoder | Ninguna | Mejora la precisión sin agregar agentes |
| `agentic` | La del modo avanzado, usada como herramienta por un agente LangGraph | Doble decisión del modelo: buscar o no, y el contexto alcanza o hay que reformular | Razonamiento iterativo con presupuesto de búsquedas |

El modo agentic es el más completo: un grafo de LangGraph decide si conviene
buscar, elige **la ventana temporal de publicación** (por ejemplo `[2026]` o
`[2025:2026]`), ejecuta la búsqueda y, si el contexto es insuficiente,
reformula la consulta **ampliando la ventana hacia atrás** sin excluir fechas
ya buscadas. Cierra el bucle generando la respuesta y auto-calificando la
confianza (`alta` / `media` / `baja`).

## Arquitectura

```mermaid
flowchart TD
    W[WordPress UMSS<br/>API REST] -->|Scraper| A[Article / Chunks]
    A -->|embeddings densos + BM25| Q[(Qdrant<br/>umss_noticias)]
    Q --> N[Naive]
    Q --> V[Advanced<br/>híbrido + rerank]
    V --> G[Agentic<br/>LangGraph decide-busca-responde]
    O[(Ollama<br/>lfm3 local)] -.-> N & V & G
    N & V & G --> API[FastAPI /ask]
```

## Inicio rápido

Requisitos: **Python ≥ 3.13**, [uv](https://docs.astral.sh/uv/), **Docker** y
[Ollama](https://ollama.com).

```bash
git clone https://github.com/willypaz243/notimatico.git
cd notimatico
cp .env.example .env
uv sync                            # instala también los comandos notimatico-*

docker compose up -d qdrant        # base vectorial en localhost:6333
ollama pull lfm3                   # modelo para responder (100% local)

uv run notimatico-index 15         # recolectar e indexar: ~150 noticias / ~2900 chunks
uv run notimatico-api              # demo en http://127.0.0.1:8000
```

Los comandos leen la configuración de `.env` automáticamente (no hace falta
exportarla en la shell). `notimatico-index <páginas>` es idempotente: lo repetís y
hace *upsert* por URL y fragmento, sin duplicar. `notimatico-api [puerto]` usa el
8000 por defecto.

## API

| Endpoint | Método | Descripción |
| --- | --- | --- |
| `/` | GET | Página de demo para comparar los tres modos en el navegador |
| `/ask` | POST | Pregunta en uno de los modos `naive`, `advanced`, `agentic` |
| `/health` | GET | Estado del servicio |

```bash
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"háblame sobre la beca de google","mode":"agentic"}'
```

La respuesta incluye la cita de cada fragmento usado
(`título · categoría · fecha de publicación`) y, en modo agentic, la
confianza asignada. Las consultas recomendadas para la presentación y sus
resultados observados están en [`demo-queries.md`](demo-queries.md).

Para inspeccionar el grafo agentic nodo a nodo en LangGraph Studio:

```bash
uv run langgraph dev
```

## Configuración

Toda la configuración vive en `.env` con el prefijo `NOTIMATICO_SECCION__CAMPO`
(ver `.env.example`):

| Variable | Valor por defecto | Descripción |
| --- | --- | --- |
| `NOTIMATICO_LLM__BASE_URL` | `http://localhost:11434/v1` | Servidor compatible con OpenAI (Ollama) |
| `NOTIMATICO_LLM__MODEL` | `lfm3:cpu` | Modelo de chat local |
| `NOTIMATICO_LLM__REASONING_EFFORT` | `low` | Presupuesta el razonamiento del modelo |
| `NOTIMATICO_QDRANT__URL` | `http://localhost:6333` | Servidor Qdrant |
| `NOTIMATICO_QDRANT__COLLECTION` | `umss_noticias` | Colección densa + BM25 |
| `NOTIMATICO_SCRAPER__BASE_URL` | `https://www.umss.edu.bo` | Sitio de origen |
| `NOTIMATICO_AGENT__TOP_K` | `5` | Fragmentos devueltos al modelo |
| `NOTIMATICO_AGENT__CANDIDATES` | `20` | Candidatos antes del re-ranking |
| `NOTIMATICO_AGENT__MAX_SEARCHES` | `3` | Presupuesto del bucle agentic |

## Estructura

```
src/
  agents/
    naive/        recuperación vectorial simple
    advanced/     híbrida + multi-query + re-ranking
    agentic/      grafo LangGraph: rutas, ventanas de fechas, confianza
    factory.py    ensamblado de dependencias (LLM, stores, retrievers)
    shared.py     prompt de respuesta y formato de citas compartidos
  api/            FastAPI: /ask, /health y página de demo
  db/             Article, Chunk y su almacenamiento en Qdrant
  scripts/        scraper de noticias y carga del corpus
  config.py       configuración central desde variables de entorno
tests/            55 tests: agentes, grafo, ventanas, scraper, API
compose.yaml      servicio Qdrant
demo-queries.md   consultas de la presentación y resultados observados
```

El dominio está modelado en objetos (`Article`, `Chunk`, `DateRange`,
`Scraper`, nodos del grafo) con inyección de dependencias desde la fábrica;
los nombres de los nodos del grafo están en español porque se muestran en
vivo durante la charla.

## Pruebas

```bash
uv run pytest -q          # 55 tests
uv run ruff check src tests
uv run ty check
```

## Licencia

[GPL-3.0-only](LICENSE) — Copyright © 2026 Willy Samuel Paz Colque.

Software libre: podés usar, estudiar, modificar y redistribuir este proyecto,
bajo las mismas condiciones de la licencia. Las noticias que alimenta la demo
pertenecen a la UMSS y se obtienen de su sitio público; la licencia GPL cubre
el código de este repositorio, no el contenido del sitio de origen.
