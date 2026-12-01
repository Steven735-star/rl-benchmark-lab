"""Indexación incremental y recuperación híbrida con vectores SQLite + numpy."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import re

import numpy as np

from .config import Settings
from .files import FileTools, normalize, search_groups, group_matches
from .models import ModelManager
from .parsers import extract_parts, chunk_parts
from .security import AccessDenied, ensure_allowed
from .storage import Store


class Retriever:
    def __init__(self, settings: Settings, store: Store, tools: FileTools, models: ModelManager):
        self.settings = settings
        self.store = store
        self.tools = tools
        self.models = models

    def index(self, progress=None, *, skip_embeddings: bool = False) -> dict:
        embedding = None if skip_embeddings else self.models.get_embeddings()
        model = self.settings.embedding_model if embedding is not None else "__lexical__"
        stats = {"indexed": 0, "unchanged": 0, "skipped": 0, "errors": [], "embedding_mode": embedding is not None}
        indexed_paths = set()
        for file in self.tools.iter_files():
            indexed_paths.add(str(file))
            try:
                if self.store.document_is_current(file, model):
                    stats["unchanged"] += 1
                    continue
                parts = chunk_parts(extract_parts(file, self.settings.max_file_bytes),
                                    chunk_chars=self.settings.chunk_chars,
                                    overlap=self.settings.chunk_overlap,
                                    limit=self.settings.max_chunks_per_file)
                if not parts:
                    stats["skipped"] += 1
                    continue
                if embedding is not None:
                    try:
                        vectors = embedding.embed_documents([p.text for p in parts])
                    except Exception as exc:
                        # Un fallo del embedding no inutiliza toda la búsqueda por texto.
                        stats["errors"].append(f"{file.name}: embeddings fallaron; índice léxico ({exc})")
                        vectors = [None] * len(parts)
                else:
                    vectors = [None] * len(parts)
                effective_model = model if any(v is not None for v in vectors) else "__lexical__"
                rows = []
                for p, vector in zip(parts, vectors):
                    arr = np.asarray(vector, dtype=np.float32) if vector is not None else None
                    rows.append((p.location, p.text, arr.tobytes() if arr is not None else None,
                                 len(arr) if arr is not None else 0))
                self.store.save_document(file, effective_model, rows)
                stats["indexed"] += 1
                if progress:
                    progress(f"Indexado: {file.name} ({len(parts)} fragmentos)")
            except (OSError, ValueError, RuntimeError) as exc:
                stats["errors"].append(f"{file}: {exc}")
            except Exception as exc:
                # Fallos de conexión/memoria de embeddings no deben tumbar la indexación.
                stats["errors"].append(f"{file}: {type(exc).__name__}: {exc}")
        # Quitar documentos de carpetas ya no autorizadas o eliminadas.
        # Solo afecta el índice, nunca los archivos físicos ni la memoria del chat.
        stats["removed_from_index"] = self.store.clean_missing(indexed_paths)
        return stats

    def semantic_search(self, query: str, limit: int = 10) -> list[dict]:
        # Cuando no hay embeddings se usa recuperación léxica sobre los mismos fragmentos.
        rows = self.store.chunks()
        if not rows:
            return []
        embed = self.models.get_embeddings()
        query_vector = None
        if embed is not None and any(r["vector"] is not None and r["dimension"] > 0 and
                                     self._row_matches_model(r, self.settings.embedding_model)
                                     for r in rows):
            try:
                vec = np.asarray(embed.embed_query(query), dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    query_vector = vec / norm
            except Exception:
                query_vector = None
        groups = search_groups(query)
        scored = []
        for row in rows:
            try:
                file = ensure_allowed(row["path"], self.settings.roots)
                if not file.is_file():
                    continue
            except (AccessDenied, OSError, FileNotFoundError):
                continue
            lexical = group_matches(groups, row["content"]) / max(len(groups), 1)
            if len(query) > 5 and normalize(query) in normalize(row["content"]):
                lexical = max(lexical, 1.0)
            similarity = 0.0
            valid_vector = (query_vector is not None and row["vector"] is not None and
                            row["embedding_model"] == self.settings.embedding_model and
                            row["dimension"] == len(query_vector))
            if valid_vector:
                arr = np.frombuffer(row["vector"], dtype=np.float32)
                denom = np.linalg.norm(arr)
                if denom > 0:
                    similarity = float(np.dot(query_vector, arr / denom))
            if valid_vector:
                # La similaridad coseno positiva por sí sola no demuestra relevancia.
                # Exigir evidencia semántica suficiente o coincidencias de conceptos.
                if lexical == 0 and similarity < 0.53:
                    continue
                score = 0.55 * max(0.0, similarity) + 0.45 * lexical
            else:
                score = lexical
            if score <= 0:
                continue
            scored.append({"path": str(file), "score": round(float(score), 5),
                           "snippet": row["content"][:650], "location": row["location"],
                           "source": "semantic" if valid_vector else "lexical"})
        scored.sort(key=lambda h: (-h["score"], h["path"]))
        if scored:
            # Si la mejor coincidencia es muy superior, evita mostrar ruido de baja calidad.
            best = scored[0]["score"]
            scored = [hit for hit in scored if hit["score"] >= max(0.12, best * 0.62)]
        return scored[:limit]

    def _row_matches_model(self, row, model: str) -> bool:
        return row["embedding_model"] == model and row["vector"] is not None

    @staticmethod
    def fuse(name_hits: list[dict], content_hits: list[dict], limit: int = 8) -> list[dict]:
        """Reciprocal Rank Fusion; conserva el fragmento con evidencia textual."""
        total = defaultdict(float)
        docs: dict[str, dict] = {}
        for hits in (name_hits, content_hits):
            for rank, hit in enumerate(hits, 1):
                path = hit["path"]
                total[path] += 1 / (45 + rank)
                if path not in docs or (hit.get("snippet") and not docs[path].get("snippet")):
                    docs[path] = dict(hit)
        return [dict(docs[p], score=round(total[p], 5))
                for p in sorted(total, key=lambda k: (-total[k], k))[:limit]]
