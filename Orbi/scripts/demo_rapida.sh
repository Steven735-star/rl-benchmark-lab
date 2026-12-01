#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v orbi >/dev/null; then
  echo 'Activa primero el entorno: source .venv/bin/activate'
  exit 1
fi
orbi config add-root "$PWD/examples/demo_files"
orbi index --offline
orbi ask --offline 'Busca el notebook de aprendizaje federado'
orbi evaluate
