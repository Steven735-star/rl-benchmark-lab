# Guía breve — Ubuntu + VS Code

## 1. Descomprimir y abrir en VS Code

```bash
unzip Orbi.zip
cd Orbi
code .
```

## 2. Elegir entorno

Conda preexistente (ej. `vision`):

```bash
conda activate vision
python --version
pip install -e '.[desktop,dev]'
```

Entorno independiente recomendado para no alterar tus paquetes de clase:

```bash
bash scripts/install_ubuntu.sh
source .venv/bin/activate
```

En VS Code selecciona **Python: Select Interpreter** y busca `.venv/bin/python` dentro de Orbi.

## 3. Modelos Ollama

```bash
systemctl status ollama
ollama pull qwen3:4b
ollama pull embeddinggemma-2:latest
# opcional si 4B no cabe o tarda mucho:
ollama pull qwen3:1.7b
ollama list
orbi doctor
```

Si `ollama list` funciona, no ejecutes `ollama serve` adicional sobre el mismo puerto.

## 4. Primer uso sin arriesgar archivos reales

```bash
orbi config add-root "$PWD/examples/demo_files"
orbi index --offline
orbi ask --offline 'Busca el PDF de Gamma'
orbi evaluate
orbi gui
```

Después, con modelos descargados:

```bash
orbi index
orbi chat
# o
orbi gui --bubble
```

## 5. Solución de problemas

- `orbi: command not found`: activa el entorno `.venv` o Conda y verifica `pip install -e .`.
- `No module named langgraph`: instala dependencias del proyecto en el intérprete que realmente usa VS Code.
- Ollama apagado: `sudo systemctl enable --now ollama` y `orbi doctor`.
- No hay archivos: usa `orbi config add-root RUTA` e indexa. **Por diseño no hay carpetas autorizadas por defecto**.
- PDF escaneado no aparece por contenido: esta versión no tiene OCR.
- Resultado de búsqueda desactualizado: `orbi index` después de modificar los documentos.
- Qwen3 4B muy lento: `ollama pull qwen3:1.7b` y `orbi config model qwen3:1.7b`; limita otras aplicaciones abiertas.
- Wayland: `orbi gui` funciona; la burbuja arrastrable se ofrece solo en X11.
- `Could not load Qt platform plugin xcb`: revisa dependencias del entorno gráfico Qt de tu distribución y la sesión X11; prueba `orbi chat` mientras tanto.
- Si prefieres eliminar un modelo Ollama: `ollama stop NOMBRE` y `ollama rm NOMBRE`; no elimines accidentalmente el modelo de embeddings.
