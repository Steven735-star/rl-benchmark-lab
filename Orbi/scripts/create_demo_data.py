"""Genera contenido sintético y etiquetas de evaluación; no accede a datos personales."""
from __future__ import annotations

from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1] / "examples"
DATA = ROOT / "demo_files"
DATA.mkdir(parents=True, exist_ok=True)

TEXTS = {
    "probabilidad_poisson.md": """# Probabilidad: distribución de Poisson
La distribución de Poisson modela el número de eventos que ocurren en un intervalo fijo,
cuando esos eventos son independientes y aparecen con tasa lambda constante.
Su función de probabilidad es P(X=k)=exp(-lambda) lambda^k / k! para k=0,1,...
La esperanza matemática es lambda y la varianza también es lambda.
Ejemplo: llamadas telefónicas recibidas por minuto en una oficina.
""",
    "teorema_bayes.txt": """Teorema de Bayes, probabilidades condicionadas.
P(A|B) = P(B|A)P(A)/P(B) cuando P(B)>0.
El teorema actualiza una probabilidad previa mediante información observada.
Ejemplo: prueba diagnóstica, sensibilidad, especificidad y prevalencia.
""",
    "rl_dqn_cartpole.md": """# Benchmark de Reinforcement Learning: DQN en CartPole-v1
DQN usa una red neuronal para aproximar la función de valor-acción Q(s,a).
En el experimento se compararon DQN, Double DQN y Q-Learning. El replay buffer
reduce correlación entre muestras; una target network estabiliza las actualizaciones.
Se evaluaron múltiples semillas aleatorias y la recompensa media del episodio.
""",
    "double_dqn_acrobot.txt": """Experimentos Double DQN para el entorno Acrobot-v1.
La variante Double DQN reduce el sesgo por sobreestimación del valor Q al separar
la selección de la acción y la evaluación de su valor. Se analizan tasas de éxito,
longitud de episodios, semillas y estabilidad entre ejecuciones.
""",
    "federated_iid_non_iid.md": """# Aprendizaje federado IID y non-IID
Se organiza un servidor federado y tres clientes para entrenar en computadoras
independientes. IID significa datos similares distribuidos en cada cliente.
non-IID presenta distribuciones de datos heterogéneas entre clientes.
Se comparan FedAvg, convergencia, precisión y pérdida temporal de conexión.
""",
    "procesamiento_fourier.md": """# Transformada de Fourier 2D y procesamiento de imágenes
La transformada discreta de Fourier en dos dimensiones convierte imágenes
al dominio de frecuencias. Los filtros paso bajo atenúan altas frecuencias,
mientras los paso alto resaltan bordes. Convolución, correlación y filtro Gaussiano.
""",
    "algoritmos_bfs_a_star.txt": """Búsqueda BFS y algoritmo A estrella (A*) en grafos.
BFS garantiza un camino de longitud mínima si cada arista tiene el mismo costo.
A* combina costo acumulado g(n) con heurística h(n) para priorizar nodos.
Ejemplo: rutas de un agente en FrozenLake y navegación por cuadrículas.
""",
    "soporte_linux_ubuntu.md": """# Solución de problemas Ubuntu y OneDrive
Diagnóstico de montaje OneDrive, sincronización y acceso a carpetas de archivos.
Verificar servicio systemd --user, permisos locales, conectividad y registros.
Las sesiones Wayland restringen el posicionamiento de ventanas; X11 permite
una burbuja flotante movible con PySide6.
""",
    "phishing_biess.md": """# Seguridad informática: phishing bancario
Cómo reconocer correos falsificados, URL fraudulentas y solicitudes de información
sobre préstamos no solicitados. Verificar el dominio remitente y no abrir enlaces.
El Banco del IESS es conocido como BIESS. Nunca compartir credenciales.
""",
    "inventario_stock_empresa.md": """# Gestión de inventario: stock de empresa minorista
Indicadores de inventario: unidades disponibles, punto de reorden, stock mínimo,
productos más vendidos, rotación, venta promedio y demanda probabilística.
Las alertas de bajo stock se activan cuando las existencias son inferiores al
umbral del producto. Las predicciones deben ser verificadas con cálculos Python.
""",
    "orientacion_yachay.md": """# Universidad Yachay Tech: orientación estudiantil
Notas sintéticas de organización académica y servicios universitarios.
Los estudiantes consultan horarios, tutorías, aulas, actividades y biblioteca.
Este documento es ficticio, no representa reglamentos institucionales oficiales.
""",
    "sql_basico.txt": """Consultas SQL con SQLite: SELECT, WHERE, GROUP BY, ORDER BY, JOIN.
Ejemplo: SELECT sku, SUM(quantity) FROM sales GROUP BY sku;
Se recomienda limitar el acceso a tablas de solo lectura para herramientas de IA.
Las agregaciones comerciales deben calcularse directamente en la base de datos.
""",
    "redes_neuronales.md": """Redes neuronales: activación ReLU, descenso de gradiente, backpropagation.
La pérdida cross entropy se utiliza en clasificación y las redes convolucionales
CNN en visión por computadora. Ajuste de hiperparámetros, learning rate y batch size.
""",
    "linux_ollama_local.md": """Ollama ejecuta modelos de lenguaje de pesos abiertos localmente.
Qwen3 4B funciona como agente de enrutamiento y uso de herramientas.
EmbeddingGemma 2 crea vectores para recuperación semántica de documentos.
Con 8 GB de RAM es recomendable mantener los prompts compactos y los modelos cuantizados.
""",
}
for name, text in TEXTS.items():
    (DATA / name).write_text(text, encoding="utf-8")

notebook = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Notebook: aprendizaje federado\n", "Simulación de cliente-servidor con FedAvg.\n"]},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": ["client_weights = [0.1, 0.3, 0.5]\n", "global_weights = sum(client_weights) / len(client_weights)\n"]},
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5,
}
(DATA / "federated_lab.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")

with (DATA / "ventas_tienda_demo.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sku", "producto", "unidades", "precio_usd", "tienda"])
    writer.writerows([
        ["001", "pijama oso", 18, 12.5, "Centro"],
        ["002", "pantuflas", 8, 7.0, "Norte"],
        ["003", "camiseta", 27, 9.0, "Centro"],
        ["004", "babucha", 5, 6.0, "Sur"],
    ])

(DATA / "config_modelos.json").write_text(json.dumps({
    "runtime": "Ollama", "primary": "qwen3:4b", "fallback": "qwen3:1.7b",
    "embeddings": "embeddinggemma-2:latest", "ram_gb": 8,
}, indent=2), encoding="utf-8")

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    name = DATA / "estadistica_exponencial_gamma.pdf"
    pdf = canvas.Canvas(str(name), pagesize=letter)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(45, 750, "Estadistica: distribuciones Exponencial y Gamma")
    pdf.setFont("Helvetica", 11)
    for i, line in enumerate([
        "Exponencial modela tiempos de espera entre eventos de un proceso de Poisson.",
        "Su media es 1/lambda y su varianza es 1/lambda^2.",
        "La distribucion Gamma generaliza tiempos de espera para k eventos.",
        "Estos contenidos suelen estudiarse despues de Binomial y Poisson.",
    ]):
        pdf.drawString(45, 720 - 23 * i, line)
    pdf.save()
except ImportError:
    pass

CASES = [
 ("Busca el archivo sobre distribución de Poisson", "probabilidad_poisson.md", "search"),
 ("Encuentra el documento donde se explica esperanza y varianza de Poisson", "probabilidad_poisson.md", "search"),
 ("¿Qué dice el material de Poisson sobre la media?", "probabilidad_poisson.md", "qa"),
 ("Busca las notas sobre teorema de Bayes", "teorema_bayes.txt", "search"),
 ("¿Qué dice el documento del teorema de Bayes?", "teorema_bayes.txt", "qa"),
 ("Busca el informe DQN para CartPole", "rl_dqn_cartpole.md", "search"),
 ("Encuentra el archivo donde hablan de replay buffer y target network", "rl_dqn_cartpole.md", "search"),
 ("¿Qué dice el benchmark DQN CartPole sobre las semillas?", "rl_dqn_cartpole.md", "qa"),
 ("Busca el experimento Double DQN para Acrobot", "double_dqn_acrobot.txt", "search"),
 ("¿Qué contiene el documento Double DQN Acrobot?", "double_dqn_acrobot.txt", "qa"),
 ("Busca notas de aprendizaje federado non-IID", "federated_iid_non_iid.md", "search"),
 ("Encuentra el material de FedAvg y clientes heterogéneos", "federated_iid_non_iid.md", "search"),
 ("Busca el notebook de aprendizaje federado", "federated_lab.ipynb", "search"),
 ("¿Qué contiene el notebook federated_lab?", "federated_lab.ipynb", "qa"),
 ("Busca un archivo sobre transformada Fourier y filtros de imagen", "procesamiento_fourier.md", "search"),
 ("¿Qué dice el material de Fourier 2D?", "procesamiento_fourier.md", "qa"),
 ("Busca el texto del algoritmo BFS y A estrella", "algoritmos_bfs_a_star.txt", "search"),
 ("Encuentra material sobre ruta óptima en FrozenLake", "algoritmos_bfs_a_star.txt", "search"),
 ("Busca el manual de sincronización de OneDrive en Ubuntu", "soporte_linux_ubuntu.md", "search"),
 ("¿Qué dice el texto de Wayland y X11?", "soporte_linux_ubuntu.md", "qa"),
 ("Busca el documento de phishing y préstamos no solicitados", "phishing_biess.md", "search"),
 ("Busca las notas sobre rotación y stock mínimo", "inventario_stock_empresa.md", "search"),
 ("¿Qué dice el documento de inventario sobre el punto de reorden?", "inventario_stock_empresa.md", "qa"),
 ("Busca el documento de servicios universitarios Yachay Tech", "orientacion_yachay.md", "search"),
 ("Busca el archivo de consultas SQL y GROUP BY", "sql_basico.txt", "search"),
 ("Busca apuntes de redes neuronales y backpropagation", "redes_neuronales.md", "search"),
 ("Busca las notas de Ollama y modelos locales", "linux_ollama_local.md", "search"),
 ("Busca el PDF de distribución exponencial y gamma", "estadistica_exponencial_gamma.pdf", "search"),
 ("Busca CSV de ventas tienda demo", "ventas_tienda_demo.csv", "search"),
 ("Busca configuración JSON de modelos para Orbi", "config_modelos.json", "search"),
]
(ROOT / "eval_cases.json").write_text(json.dumps([
    {"query": query, "expected_filename": file, "expected_intent": intent}
    for query, file, intent in CASES
], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Archivos de prueba: {len(list(DATA.iterdir()))}; consultas evaluables: {len(CASES)}")
