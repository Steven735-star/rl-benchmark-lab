"""Configuración explícita. Orbi nunca indexa toda la carpeta personal por defecto."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import os


def _config_location() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "orbi" / "config.json"


def _data_location() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "orbi"


def _default_roots() -> list[Path]:
    # Principio de mínimo privilegio: ninguna carpeta se indexa antes de autorizarla.
    return []


@dataclass
class Settings:
    roots: list[Path] = field(default_factory=_default_roots)
    data_dir: Path = field(default_factory=_data_location)
    llm_model: str = "qwen3:4b"
    fallback_model: str = "qwen3:1.7b"
    embedding_model: str = "embeddinggemma-2:latest"
    ollama_url: str = "http://127.0.0.1:11434"
    num_ctx: int = 2048
    max_files: int = 500
    max_file_bytes: int = 2_000_000
    max_chunks_per_file: int = 24
    chunk_chars: int = 1100
    chunk_overlap: int = 150
    bubble_enabled: bool = False
    llm_enabled: bool = True
    embeddings_enabled: bool = True

    def __post_init__(self) -> None:
        self.roots = list(dict.fromkeys(Path(p).expanduser().resolve() for p in self.roots))
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        if not self.ollama_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("Orbi solo permite conectar a Ollama mediante localhost por defecto.")
        if not 256 <= self.num_ctx <= 8192:
            raise ValueError("num_ctx debe estar entre 256 y 8192")
        if not 100 <= self.chunk_chars <= 8000 or not 0 <= self.chunk_overlap < self.chunk_chars:
            raise ValueError("Configuración de fragmentos inválida")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "orbi.db"

    def public_dict(self) -> dict:
        return {
            "roots": [str(r) for r in self.roots],
            "llm_model": self.llm_model,
            "fallback_model": self.fallback_model,
            "embedding_model": self.embedding_model,
            "ollama_url": self.ollama_url,
            "num_ctx": self.num_ctx,
            "max_files": self.max_files,
            "max_file_bytes": self.max_file_bytes,
            "max_chunks_per_file": self.max_chunks_per_file,
            "chunk_chars": self.chunk_chars,
            "chunk_overlap": self.chunk_overlap,
            "bubble_enabled": self.bubble_enabled,
        }


def load_settings(config_file: Path | None = None) -> Settings:
    path = config_file or _config_location()
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text(encoding="utf-8"))
    allowed = set(Settings.__dataclass_fields__.keys()) - {"data_dir"}
    return Settings(**{k: v for k, v in data.items() if k in allowed})


def save_settings(settings: Settings, config_file: Path | None = None) -> Path:
    path = config_file or _config_location()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings.public_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
