"""Extracción limitada de datos de archivos locales, sin ejecución de código ni OCR."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import io
import json

from .security import READABLE_EXTENSIONS


@dataclass(frozen=True)
class Part:
    text: str
    location: str


def extract_parts(path: Path, max_bytes: int = 2_000_000) -> list[Part]:
    if path.suffix.lower() not in READABLE_EXTENSIONS:
        return []
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Archivo demasiado grande (límite {max_bytes} bytes)")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("PDF cifrado: no se indexa")
        result: list[Part] = []
        for i, page in enumerate(reader.pages[:80], 1):
            text = (page.extract_text() or "").strip()
            if text:
                result.append(Part(text[:100_000], f"página {i}"))
        return result
    if suffix == ".ipynb":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        result = []
        for i, cell in enumerate(data.get("cells", []), 1):
            # Se indexa solo el código/markdown escrito, nunca se ejecutan celdas.
            text = cell.get("source", "")
            text = "".join(text) if isinstance(text, list) else str(text)
            if text.strip():
                result.append(Part(text, f"celda {i} ({cell.get('cell_type','?')})"))
        return result
    if suffix == ".csv":
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        rows = list(csv.reader(io.StringIO(text[:250_000])))[:300]
        return [Part(" | ".join(row), f"fila {i}") for i, row in enumerate(rows, 1) if row]
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return [Part(text[:250_000], "contenido")]


def chunk_parts(parts: list[Part], *, chunk_chars: int = 1100, overlap: int = 150, limit: int = 24) -> list[Part]:
    result: list[Part] = []
    step = chunk_chars - overlap
    for part in parts:
        raw = " ".join(part.text.split())
        for start in range(0, len(raw), step):
            text = raw[start : start + chunk_chars]
            if text.strip():
                result.append(Part(text, part.location))
            if len(result) >= limit:
                return result
            if start + chunk_chars >= len(raw):
                break
    return result
