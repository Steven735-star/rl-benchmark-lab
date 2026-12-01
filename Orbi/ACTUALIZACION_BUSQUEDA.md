# Orbi — Corrección del buscador (v1.1)

La actualización modifica `orbi/files.py` y `orbi/retrieval.py`. No requiere reinstalar
el paquete si se instaló con `python -m pip install -e '.[desktop]'`.

## Errores corregidos

- Se eliminan palabras comunes que provocaban coincidencias accidentales (por ejemplo, «se», «ruta», «material»).
- Se reconocen equivalencias sencillas en español e inglés: *machine learning* / *aprendizaje de máquina*, *federated* / *federado*.
- Los nombres de carpetas tienen más importancia y pueden aparecer como resultados cuando se solicita una ruta.
- Las búsquedas por nombre revisan hasta 20.000 archivos, independientemente del máximo de 500 archivos indexados por contenido.
- El tipo solicitado (notebook `.ipynb`, PDF `.pdf`, JSON `.json`) influye en la clasificación.
- La recuperación de contenido descarta similitudes vectoriales demasiado débiles.
- Al reindexar, se eliminan del índice SQLite las rutas que ya no se encuentren en las carpetas actualmente autorizadas. Los archivos físicos no se alteran.
- Las carpetas encontradas ahora pueden abrirse con la aplicación de archivos del sistema.

## Aplicar sobre la instalación existente

Desde la raíz del proyecto (el directorio que contiene `pyproject.toml`):

```bash
# Opcional: respaldo de ambos módulos
cp orbi/files.py orbi/files.py.bak
cp orbi/retrieval.py orbi/retrieval.py.bak

# Ajusta la ruta del ZIP descargado
unzip -o ~/Downloads/Orbi_parche_busqueda.zip -d .

# Usa tu entorno Conda existente
conda activate vision

# Evita las carpetas generales y los ejemplos sintéticos en las búsquedas reales
orbi config remove-root /home/paul
orbi config remove-root "$PWD/examples/demo_files"
orbi config add-root "$HOME/Documents/SEMESTRE 8"
orbi config show

# Reconstruye el índice léxico de tus carpetas autorizadas y limpia rutas antiguas
orbi index --offline

# Prueba con nombres de carpetas y archivos, sin gastar RAM en Ollama
orbi ask --offline "en qué ruta están los notebooks de machine learning y aprendizaje federado"

# Para activar las búsquedas por embeddings, indexa después con Ollama encendido
# (puede tomar tiempo en CPU):
# orbi index
```

Si tienes abierta la aplicación gráfica, ciérrala y vuelve a abrirla después de cambiar la configuración.

## Pruebas locales

La lógica sin Ollama superó 31 pruebas (`pytest` sobre los módulos de búsqueda, archivos, routing y seguridad). La recuperación sobre 30 consultas sintéticas alcanzó 30/30 en una evaluación directa de la lógica de ranking. No se han probado aquí Ollama ni el motor LangGraph completo porque no están disponibles en este entorno.
