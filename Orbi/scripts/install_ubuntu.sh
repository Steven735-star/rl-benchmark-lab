#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v python3 >/dev/null || { echo 'No se encontró python3'; exit 1; }
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[desktop]'
echo
echo 'Instalación de Orbi completada.'
echo 'Activa el entorno: source .venv/bin/activate'
echo 'Comprueba Ollama: ollama list'
echo 'Modelos recomendados: ollama pull qwen3:4b && ollama pull embeddinggemma-2:latest'
echo 'Diagnóstico: orbi doctor'
