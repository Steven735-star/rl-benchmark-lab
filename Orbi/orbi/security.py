"""Límites de acceso estrictos para todas las operaciones de Orbi."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


class AccessDenied(ValueError):
    """La ruta está fuera de las carpetas autorizadas o no cumple la política."""


READABLE_EXTENSIONS = {".pdf", ".md", ".txt", ".csv", ".json", ".ipynb", ".py", ".tex", ".rst", ".yaml", ".yml", ".log"}
OPENABLE_EXTENSIONS = READABLE_EXTENSIONS | {".png", ".jpg", ".jpeg", ".webp", ".svg"}


def ensure_allowed(path: str | Path, roots: Iterable[Path], *, must_exist: bool = True) -> Path:
    """Resuelve '..' y enlaces; se rechaza escapar de las carpetas autorizadas."""
    target = Path(path).expanduser().resolve(strict=False)
    normalized_roots = [Path(root).expanduser().resolve(strict=False) for root in roots]
    if not normalized_roots:
        raise AccessDenied("No hay carpetas autorizadas. Usa: orbi config add-root RUTA")
    if not any(target == root or root in target.parents for root in normalized_roots):
        raise AccessDenied("Acceso denegado: ruta fuera de las carpetas autorizadas")
    if must_exist and not target.exists():
        raise FileNotFoundError(f"No existe: {target}")
    return target


def check_regular_file(path: Path, *, for_open: bool = False) -> None:
    if not path.is_file():
        raise AccessDenied("Solo se permiten archivos regulares")
    extensions = OPENABLE_EXTENSIONS if for_open else READABLE_EXTENSIONS
    if path.suffix.lower() not in extensions:
        raise AccessDenied(f"Tipo de archivo no autorizado: {path.suffix or '(sin extensión)'}")
