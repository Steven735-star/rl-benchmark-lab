# 🪐 ORBI — Asistente inteligente local para Ubuntu

**Kevin Erazo · Steven Rodríguez**  
**Proyecto final — Agentes Inteligentes (LangChain + LangGraph + Ollama)**

Orbi busca archivos por nombre **y por contenido**, responde preguntas sobre documentos, recuerda referencias entre mensajes y puede abrir o proponer mover archivos con autorización. Funciona localmente: no requiere cuentas ni API de pago. Ofrece tres interfaces: **consola**, **aplicación PySide6** y **burbuja opcional en X11**.

> **Estado de entrega:** prototipo funcional con código, pruebas y conjunto de evaluación. El ZIP no incluye pesos de modelos ni entornos virtuales. Las pruebas automatizadas de las funciones independientes de Ollama se han ejecutado; la integración con LangGraph, Ollama y la interfaz PySide6 debe probarse en el Ubuntu del usuario, donde están disponibles esas dependencias y el entorno gráfico.

## 1. Requisitos

- Ubuntu 22.04/24.04 u otra distribución Linux equivalente, Python **3.10+**.
- **8 GB de RAM física**: los modelos más grandes pueden quedarse sin memoria. Orbi está configurado con contexto de 2048 tokens y modelos moderados.
- Ollama instalado y arrancado (`systemctl status ollama`).
- Internet **solo para instalar dependencias y descargar los modelos**. Las consultas y documentos permanecen locales.

| Función | Modelo Ollama | Tamaño en disco orientativo |
|---|---|---:|
| Motor principal | `qwen3:4b` | ~2.5 GB |
| Alternativa de menor consumo | `qwen3:1.7b` | ~1.4 GB |
| Embeddings | `embeddinggemma-2:latest` | ~1.3 GB |

> **Nota:** no es necesario descargar ambos modelos conversacionales. Si solo instalas `qwen3:1.7b`, Orbi lo selecciona como alternativa automáticamente. El programa también puede buscar nombres y contenido por coincidencia léxica sin Ollama.

## 2. Instalación desde el ZIP (VS Code + terminal Ubuntu)

```bash
unzip Orbi.zip
cd Orbi
bash scripts/install_ubuntu.sh
source .venv/bin/activate
```

El script crea `.venv` e instala el paquete con las dependencias de interfaz. Si ya trabajas con tu entorno Conda `(vision)`, puedes utilizarlo en lugar de `.venv`:

```bash
conda activate vision
pip install -e '.[desktop]'
```

En **otra terminal** o con Ollama activo:

```bash
ollama pull qwen3:4b
ollama pull embeddinggemma-2:latest
# Si tu equipo se queda sin RAM o va demasiado lento:
# ollama pull qwen3:1.7b
```

Comprueba la instalación:

```bash
orbi doctor
```

Orbi **no autoriza ninguna carpeta por defecto**. Para una demo sin tocar tus documentos personales:

```bash
orbi config add-root "$PWD/examples/demo_files"
orbi index               # búsqueda semántica; puede tardar en CPU
orbi ask "Busca el documento donde se explica Poisson"
orbi ask "¿Qué dice el material de Poisson?"
orbi ask "abre el primero"
```

Para probar sin cargar modelos (más rápido, con búsqueda léxica):

```bash
orbi index --offline
orbi ask --offline "Busca el notebook de aprendizaje federado"
```

Para autorizar una carpeta real tuya:

```bash
orbi config add-root "$HOME/Documents/SEMESTRE 8"
# Usa la ruta REAL existente; si no existe, el comando no la autoriza.
orbi index
```

## 3. Tres interfaces

**Consola interactiva:**

```bash
orbi chat
```

**Aplicación de escritorio:**

```bash
orbi gui
```

**Burbuja flotante en X11:**

```bash
orbi gui --bubble
```

- En X11 la burbuja se puede mover arrastrándola y abrir la ventana haciendo clic.
- En Wayland, por restricciones del compositor, Orbi utiliza una **ventana tradicional** y desactiva la burbuja (sin afectar al motor ni a las herramientas).
- Desde la ventana gráfica: **+ Carpeta** permite autorizar rutas; **Indexar** crea el índice; **Autorizar movimiento** solicita el código generado por la vista previa.
- La GUI ejecuta las consultas e indexaciones en hilos de trabajo para no bloquear la ventana; el modelo puede seguir tardando en CPU.

## 4. ¿Qué le puedes pedir?

```bash
orbi ask "Encuentra el notebook donde hicimos FedAvg"
orbi ask "Busca las notas sobre el teorema de Bayes"
orbi ask "¿Qué contiene el archivo de procesamiento de Fourier?"
orbi ask "Abre el segundo"
orbi list
orbi history
```

**Movimiento protegido de archivos:**

```bash
orbi propose-move "/ruta/autorizada/origen.pdf" "/ruta/autorizada/destino.pdf"
# NO hay cambios todavía. Revisa las dos rutas indicadas.
orbi approve CODIGO_DE_12_CARACTERES
```

También puedes escribir `Mueve /ruta/autorizada/origen.pdf -> /ruta/autorizada/destino.pdf` en el chat. Orbi crea una **propuesta** y exige una aprobación explícita de un solo uso con caducidad de 10 minutos. No sobrescribe archivos, no borra, no ejecuta scripts ni comandos arbitrarios, y no permite movimientos fuera de las carpetas autorizadas. Los traslados se limitan por seguridad a archivos de la misma partición.

## 5. Evaluación reproducible (30 consultas)

```bash
orbi evaluate
```

Por defecto, la evaluación es **offline** y utiliza los 18 archivos sintéticos de `examples/demo_files` con 30 consultas etiquetadas en `examples/eval_cases.json`. Mide:

- Recuperación **top-3** del buscador combinado (nombre + contenido).
- Recuperación top-3 de una búsqueda de **solo nombres** (línea base).
- Exactitud del **enrutamiento**.
- Mediana de tiempo por consulta.
- Cinco verificaciones independientes de autorización y seguridad en una carpeta temporal.

Genera un informe JSON dentro de `~/.local/share/orbi/`. Para medir tu configuración real (requiere los modelos descargados):

```bash
orbi evaluate --live
```

> Los resultados del benchmark sintético no representan una garantía de rendimiento en documentos reales. En especial, `--live` en CPU puede tener tiempos de respuesta considerablemente mayores que el modo offline. No deben presentarse como mediciones reales sobre tu computador sin ejecutarlo allí.

## 6. Configuración

```bash
orbi config show
orbi config add-root "/home/paul/Documents/SEMESTRE 8"
orbi config remove-root "/ruta/ya/no/autorizada"
orbi config model qwen3:4b
orbi config fallback qwen3:1.7b
orbi config embedding embeddinggemma-2:latest
orbi doctor
```

**Archivos locales de Orbi:**

- `~/.config/orbi/config.json`: preferencias y carpetas autorizadas.
- `~/.local/share/orbi/orbi.db`: memoria conversacional, índice y auditoría SQLite.
- `~/.local/share/orbi/evaluation_*.json`: resultados de evaluación.

El índice solo procesa archivos de extensiones permitidas (`.pdf`, `.ipynb`, `.md`, `.txt`, `.csv`, `.py`, `.json`, `.tex`, etc.). Los PDFs escaneados requieren OCR, **no incorporado** en esta versión. Los archivos mayores de 2 MB se omiten para limitar la carga. Los embeddings se guardan localmente y se actualizan cuando cambian los archivos.

## 7. Cómo funciona (requisitos del curso)

| Requisito | Implementación |
|---|---|
| Ingeniería de prompts | Instrucciones separadas para clasificación y respuestas con evidencia; documentos como datos no confiables |
| Enrutamiento | Nodo LangGraph `route` → `search`, `qa`, `list`, `open`, `move`, `help`; reglas y salida estructurada con Qwen cuando es necesario |
| Ejecución paralela | `name_search` y `semantic_search` en paralelo; reunión en `merge` antes de responder |
| Memoria | Historial conversacional + resultados referenciados en SQLite, inyectados en el estado LangGraph |
| Uso de herramientas | Lectura real de archivos, búsqueda, listado, apertura y movimiento con autorización |
| Evaluación | 30 consultas, comparación con línea base y verificaciones de seguridad |

**Documentación detallada:** `docs/ARQUITECTURA.md`, `docs/SEGURIDAD.md`, `docs/INSTALACION.md`.

**Propuesta académica original:** `docs/Orbi_Proposal.tex` y `docs/Orbi_Proposal.pdf`.

## 8. Límites conocidos

1. Orbi es un **prototipo académico seguro**, no una copia completa de Codex. **No ejecuta terminal arbitraria ni edita proyectos de programación**.
2. Para buscar el interior de archivos debes indexarlos primero; sin Ollama, el índice léxico sigue disponible.
3. Qwen 3 4B con CPU y 8 GB puede tardar o quedarse sin memoria según la carga del sistema. Prueba `qwen3:1.7b` como alternativa.
4. La burbuja funciona como opción X11 y no está garantizada por GNOME/Wayland.
5. Las acciones de movimiento usan confirmación y validación, pero no constituyen un sistema de aislamiento resistente a usuarios maliciosos con acceso concurrente al mismo directorio. No apuntes Orbi a carpetas del sistema.
6. La memoria es local y persiste entre sesiones. La base SQLite **no está cifrada**; nunca incluyas documentos confidenciales sin autorización.
7. El documento de propuesta contempla **Orbi Inventory** como Plan B; **no forma parte del ejecutable de este ZIP**.

## 9. Pruebas del código

```bash
pip install -e '.[dev]'
pytest -q
```

Las pruebas de LangGraph se ejecutan si `langgraph` está instalado (como ocurre con la instalación normal). Las pruebas en las que se simula la ausencia de Ollama verifican rutas, controles de acceso y búsqueda léxica.

## Referencias técnicas

- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- LangChain + Ollama: https://docs.langchain.com/oss/python/integrations/chat/ollama
- Ollama: https://docs.ollama.com/
- PySide6 / Qt: https://doc.qt.io/qtforpython-6/

---

**Licencia:** MIT (código del proyecto). Los pesos de los modelos se descargan por separado y conservan las licencias establecidas por sus respectivos autores.
