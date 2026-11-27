# Consultas de prueba — demo UMSS

Corpus: colección `umss_noticias` (150 noticias / 2864 chunks, extraídas el 27/11/2026).
Modos disponibles en `POST /ask`: `naive`, `advanced`, `agentic`.
Modelo actual: `lfm3:cpu` (1.7B) servido por Ollama en `http://localhost:11434/v1`,
con `reasoning_effort=low` (sin ese razonamiento responde "No tengo información" aunque
el contexto sí contenga la respuesta).

## Cómo reproducir

```bash
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"¿Qué servicios ofrece el CIAP de la UMSS?","mode":"advanced"}'
```

En el modo `agentic` el grafo escribe el rango de fechas en la acción:
`Action: buscar … [2026]`, `[2024:2026]` o `[2026-01-01:2026-09-30]`.
Si la reformulación no escribe rango, el grafo lo ensancha automáticamente.

## Consultas recomendadas para la charla

| # | Objetivo | Modo | Consulta | Resultado observado |
|---|---|---|---|---|
| 1 | Naive lucido | `naive` | `¿Qué es la Incubadora de Empresas de Base Tecnológica EMBATE de la UMSS?` | Responde qué es y qué hace, con citas de EMBATE. |
| 2 | Naive sufre, Advanced brilla | `naive` / `advanced` | `¿Qué servicios ofrece el CIAP de la UMSS?` | Naive solo menciona "Servicios del CIAP" sin detallarlos. Advanced lista entrenamiento de berracos, extracción/procesamiento, conservación de dosis y formación de estudiantes. |
| 3 | Los 3 modos + multi-intención | `naive`, `advanced`, `agentic` | `Resume en tres puntos qué hace el CIAP, qué es Sansibot y cuántas carreras acreditadas tiene la UMSS.` | Naive: "No tengo información sobre eso". Advanced: cubre solo parte (varía entre ejecuciones). Agentic: cubre los tres puntos, `confidence: media`. |
| 4 | Fechas / actualidad | `naive`, `advanced`, `agentic` | `¿Cuáles son las últimas novedades de la UMSS?` | Naive y Advanced recuperaban fechas de 2022–2024. Tras el filtro temporal, Agentic responde con noticias de **2026**, `confidence: alta`. |
| 5 | Ensanchamiento del rango | `agentic` | `¿Qué servicios ofrece el CIAP de la UMSS?` | Empieza en `[2026]`, no encuentra el artículo y ensancha hasta 2023; responde con la noticia del 22/09/2023, `confidence: media`. |

## Otras consultas probadas al ajustar los modos

### Naive

- `¿Qué becas de Google Career Launchpad están abiertas en 2026 y qué requisitos piden?` → "No tengo información sobre eso"; recuperaba el artículo correcto pero no respondía.
- `¿Qué áreas de certificación técnica incluye el programa de becas Google Career Launchpad?` → respuesta parcial, con algo de inventario curricular no presente en el texto.
- `¿Qué recomendaciones da la guía práctica de la UMSS para llegar a Cochabamba?` → fallo; mezclaba varias noticias.
- `¿Qué carrera de Humanidades fue acreditada y con qué puntaje ante el SNEA?` → daba el puntaje 87,23 pero no el nombre de la carrera.
- `¿Con qué puntaje fue acreditada la carrera de Ciencias de la Educación de la UMSS?` → fallo.
- `¿Cómo postular a las becas Google Career Launchpad?` → fallo.
- `¿De qué trata el programa de becas Google Career Launchpad?` → respuesta aceptable sobre certificaciones técnicas.
- `¿Cuántos años de servicio al servicio de la población cumple el Hospital Clínico Veterinario de la UMSS?` → fallo, aunque recuperaba el artículo correcto.
- `¿Qué es Sansibot y qué hace?` → fallo; solo veía el nombre.
- `¿Qué aplicación de la UMSS da beneficios a los estudiantes?` → fallo.
- `¿Qué es el INIAM de la UMSS?` → fallo.
- `¿Qué proyectos de la UMSS empoderan a mujeres recolectoras y en qué años se anunciaron?` → fallo; veía una noticia pero no los años.
- `¿Qué es Sansibot y cuántas carreras acreditadas tiene la UMSS desde 2019?` → parcial: acierta las siete carreras, no define Sansibot.

### Advanced

- `¿Qué carreras están acreditadas ante la CEUB?` → acierto: Ciencias de la Educación, 87,23.
- `¿Qué proyectos de la UMSS empoderan a mujeres recolectoras y en qué años se anunciaron?` → mejor que naive: encontró las dos noticias de 2023 y el origen FONABOSQUE/ESFOR desde 2019.
- `¿Qué beca de Google anunció la UMSS en 2026 y qué carrera fue acreditada ante la CEUB en 2024?` → parcial: acierta la acreditación, no la beca.
- `¿Qué dice la UMSS sobre la quinua tropical y es un cereal?` → acierto.
- `¿Cuántas carreras tiene acreditadas la UMSS desde 2019 y cuál fue la primera de Humanidades en acreditarse?` → acierto.
- `¿Qué servicios ofrece el CIAP y desde cuándo funciona el Hospital Clínico Veterinario de la UMSS?` → acierto.
- `¿Qué es Sansibot y qué beneficios ofrece SANSI APP a los estudiantes?` → débil en Sansibot.
- `¿Qué hace el Centro de Medicina Nuclear y qué servicios tiene el Hospital Clínico Veterinario?` → acierto.
- `¿Qué laboratorio tiene la ESFOR-UMSS y qué hace EMBATE?` → parcial.
- `¿Qué es Sansibot y cuántas carreras acreditadas tiene la UMSS desde 2019?` → acierto.
- `¿Cuáles son las últimas novedades de la UMSS?` → insuficiente: fechas 2023–2024 aunque existieran noticias de 2026.

### Agentic

- `hola` → respuesta directa, 0 búsquedas, `confidence: null`.
- `¿Cómo llegar al campus de la UMSS en Cochabamba?` → respondió desde conocimiento general, 0 citas (no grounded).
- `¿Qué carrera fue acreditada ante la CEUB y con qué puntaje?` → 5 fragmentos, `confidence: alta`, respuesta 87,23.
- `¿Qué becas para estudiantes anunció la UMSS en 2026 y qué beca de alimentación convocó en 2022, y para quiénes son?` → encontró la beca Google, no la de alimentación; 9 fragmentos, `confidence: alta`.
- `¿Qué beca de Google anunció la UMSS en 2026 y qué carrera fue acreditada ante la CEUB en 2024?` → no resolvió; 8 fragmentos, `confidence: alta`.
- `¿En qué consisten las becas Google Career Launchpad 2026 y la beca de alimentación para postulantes de la UMSS?` → parcial; 10 fragmentos, `confidence: alta`.
- `¿Qué es Sansibot y cuántas carreras acreditadas tiene la UMSS desde 2019?` → acierto, 8 fragmentos, `confidence: alta`.

## Lecciones observadas

- `confidence: alta` no garantiza acierto: el clasificador solo compara respuesta y contexto.
- Las preguntas compuestas con dos entidades lejanas son donde más se nota la diferencia entre modos.
- Los acrónimos (`CIAP`, `EMBATE`) favorecen al modo `advanced` por BM25.
- Para preguntas temporales, el modo `agentic` es el único que decide un rango y lo amplía.
