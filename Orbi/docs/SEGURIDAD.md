# Seguridad y privacidad de Orbi

## Qué está permitido

- Listar archivos de carpetas autorizadas explícitamente.
- Leer documentos de tipos permitidos, con límites de tamaño.
- Buscar nombres y contenidos de archivos autorizados.
- Abrir documentos de extensiones admitidas con `xdg-open` cuando hay sesión gráfica.
- Proponer mover/renombrar **archivos regulares** sin modificar el sistema hasta una aprobación explícita.

## Qué NO se permite

- Ejecutar comandos de shell, scripts Python o procesos generados por el LLM.
- Leer archivos fuera de carpetas autorizadas, seguir symlinks para salir de ellas o acceder a carpetas ocultas durante la búsqueda.
- Borrar archivos, sobrescribir destinos existentes o alterar permisos.
- Realizar cambios por una solicitud directa del LLM sin token de autorización.
- Indexar archivos privados de terceros sin permiso.

## Flujo de un movimiento

1. El usuario escribe una petición de movimiento o ejecuta `orbi propose-move ORIGEN DESTINO`.
2. Python valida que ambas rutas queden dentro de las carpetas autorizadas, la extensión y el destino libre.
3. Orbi almacena una propuesta con identificador aleatorio y la firma del archivo (`mtime_ns`, tamaño), pero **no cambia ningún archivo**.
4. El usuario revisa las rutas y aprueba el token (12 caracteres, **10 minutos**, un solo uso).
5. Python valida de nuevo las rutas, el estado del archivo y que el destino no exista. Se crea un enlace duro al destino de forma exclusiva y luego se elimina el origen: esta técnica **no sobrescribe** un archivo creado entre la vista previa y la aprobación, pero requiere la misma partición y no constituye una transacción atómica de movimiento.
6. Queda un registro de la operación en la base SQLite.

## Advertencias

- `xdg-open` invoca la asociación configurada en Ubuntu. Abrir archivos es una interacción con aplicaciones de terceros y no garantiza ausencia de efectos colaterales de esos programas.
- Las rutas se comprueban antes de operar, pero esta herramienta no garantiza protección completa frente a ataques de carrera de procesos hostiles en carpetas compartidas.
- La memoria/índice SQLite se almacena **sin cifrado**. No uses archivos sensibles salvo que controles sus permisos.
- Los fragmentos recuperados se presentan al LLM como **datos no confiables** para mitigar prompt injection. La garantía fuerte es que las herramientas tienen permisos limitados y no hay ejecución arbitraria.
- No descargamos ni enviamos datos fuera de la máquina después de instalar dependencias y pesos de modelos. La conexión por defecto a Ollama queda limitada a `localhost`.
- En modo GUI o CLI, el modelo no recibe acceso directo a un terminal de usuario.
