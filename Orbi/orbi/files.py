"""Herramientas reales y limitadas de búsqueda y manejo de archivos."""
from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
import time
import uuid
import unicodedata

from .config import Settings
from .security import AccessDenied, READABLE_EXTENSIONS, OPENABLE_EXTENSIONS, ensure_allowed, check_regular_file
from .storage import Store
from .parsers import extract_parts


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("_", " ").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


# Palabras que expresan la orden, no el tema que se está buscando.
_SEARCH_STOPWORDS = {
    "el", "la", "los", "las", "que", "dice", "sobre", "material", "del", "en", "por", "para", "de", "un", "una", "se",
    "es", "son", "al", "a", "con", "sin", "mi", "mis", "su", "sus", "y", "o", "me",
    "archivo", "archivos", "busca", "buscar", "encuentra", "encontrar", "encuentro",
    "encuentran", "donde", "cual", "cuales", "ubicacion", "ubicaciones", "localiza",
    "ruta", "rutas", "carpeta", "carpetas", "directorio", "directorios", "estan", "esta",
    "quiero", "necesito", "muestrame", "muestreme", "mostrar", "muestra", "temas", "tema",
    "the", "and", "file", "files", "find", "look", "for", "where", "show", "me",
    "documents", "document", "documento", "documentos", "of", "in", "with", "on",
    "pdf", "pdfs", "json", "notebook", "notebooks", "cuaderno", "cuadernos", "ipynb",
}

# Equivalencias pequeñas y verificables: no se requiere LLM para reconocer idiomas.
_ALIASES = {
    "config": {"config", "configuracion", "configuration"},
    "configuracion": {"config", "configuracion", "configuration"},
    "configuration": {"config", "configuracion", "configuration"},
    "machine": {"machine", "maquina"},
    "maquina": {"machine", "maquina"},
    "learning": {"learning", "aprendizaje"},
    "aprendizaje": {"learning", "aprendizaje"},
    "federado": {"federado", "federada", "federated", "federados"},
    "federada": {"federado", "federada", "federated", "federados"},
    "federados": {"federado", "federada", "federated", "federados"},
    "federated": {"federado", "federada", "federated", "federados"},
    "neuronal": {"neuronal", "neural"},
    "neural": {"neuronal", "neural"},
}


def tokens(text: str) -> list[str]:
    return [word for word in re.findall(r"[\w]+", normalize(text))
            if len(word) >= 2 and word not in _SEARCH_STOPWORDS]


def search_groups(query: str) -> list[set[str]]:
    """Conceptos únicos: 'machine learning' y 'aprendizaje de máquina' se solapan."""
    groups, seen = [], set()
    for word in tokens(query):
        group = frozenset(_ALIASES.get(word, {word}))
        if group not in seen:
            groups.append(set(group))
            seen.add(group)
    return groups


def desired_extension(query: str) -> str | None:
    norm = normalize(query)
    if re.search(r"\b(notebooks?|ipynb|cuadernos? jupyter)\b", norm):
        return ".ipynb"
    if re.search(r"\b(pdfs?|documentos? pdf)\b", norm):
        return ".pdf"
    if re.search(r"\b(json)\b", norm):
        return ".json"
    return None


def group_matches(groups: list[set[str]], text: str) -> int:
    words = set(re.findall(r"[\w]+", normalize(text)))
    return sum(bool(words.intersection(group)) for group in groups)


class FileTools:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store

    def iter_files(self, *, extensions: set[str] | None = None, max_results: int | None = None):
        allowed = extensions or READABLE_EXTENSIONS
        count = 0
        for root in self.settings.roots:
            if not root.is_dir():
                continue
            for base, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and
                                 not (Path(base) / d).is_symlink())
                for name in sorted(files):
                    if name.startswith(".") or Path(name).suffix.lower() not in allowed:
                        continue
                    file = Path(base) / name
                    if file.is_symlink() or not file.is_file():
                        continue
                    try:
                        ensure_allowed(file, self.settings.roots)
                    except AccessDenied:
                        continue
                    yield file
                    count += 1
                    if count >= (max_results or self.settings.max_files):
                        return

    def name_search(self, query: str, limit: int = 8) -> list[dict]:
        """Busca rutas y archivos; prioriza carpetas temáticas y descarta coincidencias débiles."""
        groups = search_groups(query)
        ext = desired_extension(query)
        normalized = normalize(query)
        wants_path = bool(re.search(r"\b(ruta|rutas|carpeta|carpetas|directorio|"
                                    r"directorios|ubicacion|donde|path|folder)\b", normalized))
        hits = []
        # El límite de indexación (500) protege RAM; no debe truncar la búsqueda por nombre.
        for path in self.iter_files(extensions=OPENABLE_EXTENSIONS,
                                    max_results=max(self.settings.max_files, 20000)):
            stem = normalize(path.stem)
            # No puntuar /home/paul completo: solo la parte dentro de la carpeta autorizada.
            root = next((r for r in self.settings.roots if r == path or r in path.parents), None)
            parent = str(path.parent.relative_to(root)) if root else str(path.parent)
            in_name = group_matches(groups, stem)
            in_parent = group_matches(groups, parent)
            matched = len([g for g in groups if group_matches([g], stem) or group_matches([g], parent)])
            if groups and matched == 0:
                continue
            if len(groups) >= 3 and matched < 2:
                continue
            if not groups and not ext:
                continue
            coverage = matched / max(1, len(groups))
            score = 4.0 * in_name + 2.2 * in_parent + 2.0 * coverage
            if ext and path.suffix.lower() == ext:
                score += 1.5
            elif ext:
                score -= 0.7
            if score > 0:
                hits.append({"path": str(path), "score": score, "snippet": "",
                             "location": "nombre", "source": "name"})
        # Si la pregunta se refiere a la ruta, mostrar también la carpeta coincidente.
        if wants_path and groups:
            traversed = 0
            for root in self.settings.roots:
                if not root.is_dir():
                    continue
                for base, dirs, _ in os.walk(root, followlinks=False):
                    dirs[:] = sorted(d for d in dirs if not d.startswith(".") and
                                     not (Path(base) / d).is_symlink())
                    traversed += 1
                    if traversed > 10000:
                        break
                    folder = Path(base)
                    if folder == root:
                        continue
                    in_folder = group_matches(groups, folder.name)
                    matched = group_matches(groups, str(folder.relative_to(root)))
                    if not in_folder or (len(groups) >= 3 and matched < 2):
                        continue
                    score = 5.0 * in_folder + 1.7 * matched + 3.0 * matched / len(groups)
                    hits.append({"path": str(folder), "score": score,
                                 "snippet": "Directorio que coincide con los temas solicitados",
                                 "location": "carpeta", "source": "directory"})
        hits.sort(key=lambda h: (-h["score"], h["path"]))
        return hits[:limit]

    def list_files(self, limit: int = 30) -> str:
        files = list(self.iter_files(extensions=OPENABLE_EXTENSIONS))
        if not files:
            return "No hay archivos en las carpetas autorizadas. Configura una carpeta con 'orbi config add-root RUTA'."
        items = "\n".join(f"{i}. {p}" for i, p in enumerate(files[:limit], 1))
        return f"Archivos encontrados ({len(files)} mostrados hasta {limit}):\n{items}"

    def read_file(self, path: str, max_chars: int = 3500) -> str:
        file = ensure_allowed(path, self.settings.roots)
        check_regular_file(file)
        parts = extract_parts(file, max_bytes=self.settings.max_file_bytes)
        return "\n\n".join(f"[{p.location}] {p.text}" for p in parts)[:max_chars]

    def open_file(self, path: str, session: str = "default") -> str:
        file = ensure_allowed(path, self.settings.roots)
        if not file.is_dir():
            check_regular_file(file, for_open=True)
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return f"No hay sesión gráfica activa. Archivo localizado: {file}"
        subprocess.Popen(["xdg-open", str(file)], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.store.log(session, "open", str(file))
        return f"Solicitud de apertura enviada a Ubuntu: {file}"

    def propose_move(self, src: str, dest: str, session: str = "default") -> str:
        source = ensure_allowed(src, self.settings.roots)
        check_regular_file(source)
        target = ensure_allowed(dest, self.settings.roots, must_exist=False)
        if not target.parent.is_dir():
            raise AccessDenied("La carpeta de destino no existe; Orbi no crea directorios automáticamente")
        if target.exists():
            raise AccessDenied("El destino ya existe: nunca se sobrescribe")
        if source == target:
            raise AccessDenied("Origen y destino son iguales")
        if target.suffix.lower() not in READABLE_EXTENSIONS:
            raise AccessDenied("Tipo de destino no permitido")
        signature = source.stat()
        token = uuid.uuid4().hex[:12]
        with self.store.connect() as db:
            db.execute("INSERT INTO pending_moves(token,src,dest,mtime_ns,size,created_at) VALUES(?,?,?,?,?,?)",
                       (token, str(source), str(target), signature.st_mtime_ns, signature.st_size, time.time()))
        self.store.log(session, "move_requested", f"{source} -> {target}")
        return (f"Movimiento PENDIENTE, sin cambios en disco:\nOrigen: {source}\nDestino: {target}\n"
                f"Para autorizarlo (válido durante 10 minutos): orbi approve {token}\n"
                "Si no lo autorizas, no se mueve nada.")

    def approve_move(self, token: str, session: str = "default") -> str:
        if not re.fullmatch(r"[a-f0-9]{12}", token):
            raise AccessDenied("Token inválido")
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM pending_moves WHERE token=?", (token,)).fetchone()
            if not row or row["status"] != "pending":
                raise AccessDenied("Token inexistente, ya utilizado o revocado")
            if time.time() - row["created_at"] > 600:
                db.execute("UPDATE pending_moves SET status='expired' WHERE token=?", (token,))
                return "Autorización caducada. Solicita una nueva vista previa."
            src = ensure_allowed(row["src"], self.settings.roots)
            dest = ensure_allowed(row["dest"], self.settings.roots, must_exist=False)
            check_regular_file(src)
            if dest.exists() or not dest.parent.is_dir():
                raise AccessDenied("El destino ya existe o ha desaparecido su carpeta")
            stat = src.stat()
            if stat.st_mtime_ns != row["mtime_ns"] or stat.st_size != row["size"]:
                raise AccessDenied("El archivo cambió desde la vista previa; solicita una nueva aprobación")
            # link() crea el destino de forma exclusiva: jamás sobrescribe un archivo
            # creado entre la revisión y el movimiento. Requiere el mismo sistema de archivos.
            try:
                os.link(src, dest, follow_symlinks=False)
            except FileExistsError as exc:
                raise AccessDenied("Destino ocupado: no se sobrescribió") from exc
            except OSError as exc:
                raise AccessDenied("No se pudo mover de forma segura (puede ser otra partición): " + str(exc)) from exc
            try:
                src.unlink()
            except OSError:
                # Si falló eliminar el original, revertimos el enlace recién creado.
                dest.unlink(missing_ok=True)
                raise
            db.execute("UPDATE pending_moves SET status='completed' WHERE token=?", (token,))
        self.store.log(session, "move_approved", f"{src} -> {dest}")
        return f"Movimiento completado y registrado: {src.name} -> {dest}"
