# Arquitectura de Orbi

## Objetivo

Agente local diseñado para **Ubuntu con 8 GB de RAM**, sin API de pago y con acceso mínimo al sistema de archivos. El motor LangGraph es independiente de las tres interfaces.

```mermaid
flowchart TD
    U[Usuario] --> I{Interfaz}
    I --> CLI[CLI]
    I --> DESK[PySide6 aplicación]
    I --> BUB[Burbuja opcional X11]
    CLI --> R[LangGraph: route]
    DESK --> R
    BUB --> R
    R -->|search / qa| N[Buscar nombres y metadatos]
    R -->|search / qa| S[Buscar fragmentos y vectores]
    N --> M[Unir resultados: RRF]
    S --> M
    M --> A[Responder / RAG con citas]
    R -->|list / open / move / help| T[Herramientas seguras]
    T --> P{¿Modificar archivo?}
    P -->|sí| APP[Aprobación con token y caducidad]
    P -->|no| FIN[Respuesta]
    APP --> FIN
    A --> FIN
    FIN --> DB[(SQLite: historial y auditoría)]
    S --> DB
```

## Flujo de datos

1. `OrbiService.ask(text, session_id)` recupera historial de SQLite y ejecuta `graph.invoke`.
2. `route` usa reglas deterministas para instrucciones claramente identificables. Solo intenta clasificación Qwen mediante `ChatOllama.with_structured_output` en mensajes ambiguos y si el modelo está disponible.
3. El grafo selecciona **dos ramas en paralelo**: `name_search` (sistema de archivos) y `semantic_search` (índice vectorial SQLite o búsqueda léxica). Cada rama escribe su propio campo del estado TypedDict.
4. `add_edge(["name_search", "semantic_search"], "merge")` establece una barrera; `merge` combina ambas listas con **Reciprocal Rank Fusion**.
5. Si la consulta es documental, `respond` utiliza textos fragmentados como contexto de un prompt que exige abstenerse cuando la evidencia es insuficiente. El sistema añade las rutas reales al final de la respuesta.
6. La memoria conversacional SQLite incorpora las últimas intervenciones y permite referencias a resultados previos («abre el segundo», «¿qué dice el primero?»).
7. Las herramientas y permisos se validan en Python, **nunca delegan autorización al LLM**.

## Componentes

- `config.py`: parámetros, política de no autorizar carpetas por defecto.
- `security.py`: resolución de rutas, política de extensiones, defensa ante symlinks y `..`.
- `files.py`: exploración, búsqueda de nombres, lectura, apertura, propuesta y aprobación de movimientos.
- `parsers.py`: PDF (pypdf), Jupyter (`.ipynb` como JSON), CSV y texto/código.
- `storage.py`: SQLite (mensajes, documentos, vectores, resultados, auditoría, tokens).
- `retrieval.py`: indexador incremental, vectores float32 en BLOB y similitud coseno con numpy.
- `models.py`: selección Qwen3 4B / Qwen3 1.7B, contexto limitado y EmbeddingGemma 2.
- `router.py`: clasificación robusta de intenciones y validaciones.
- `graph.py`: grafo principal y sus nodos.
- `app.py`: fachada de uso en consola y ventana.
- `cli.py`: interfaz de comandos.
- `gui.py`: PySide6 con trabajadores QThread y burbuja X11.
- `evaluation.py`: evaluación reproducible y pruebas de seguridad independientes.

## Decisiones de ingeniería para 8 GB de RAM

- Contexto LLM de 2048 tokens y máximo 384 tokens de respuesta.
- `reasoning=False` para evitar prolongar la generación con Qwen3 cuando Ollama respete ese parámetro.
- Modelo de embeddings con `keep_alive=0`, liberando recursos tras cada operación (más lento pero más seguro para memoria).
- Indexación manual e incremental; no escanea toda la unidad automáticamente.
- Textos fragmentados de hasta 1100 caracteres, 24 fragmentos como máximo por archivo.
- SQLite + numpy en vez de un servidor vectorial de alto consumo.
- Fallback léxico para operar sin modelos disponibles.

## Limitaciones deliberadas

- No shell libre, no borrado, no reemplazo de archivos y no ejecución de código proporcionado por los documentos.
- Acceso a archivos solo dentro de las carpetas autorizadas.
- En Wayland se ofrece ventana independiente; no se garantiza burbuja siempre visible.
- No es una arquitectura multiusuario, ni un sistema de seguridad resistente a adversarios locales con acceso concurrente al sistema de archivos.
- El proyecto Plan B de inventarios está descrito en la propuesta académica, pero separado de esta aplicación.
