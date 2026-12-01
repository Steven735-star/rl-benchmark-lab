"""Prueba de extremo a extremo cuando LangGraph está instalado."""
from pathlib import Path
import pytest

pytest.importorskip("langgraph")

from orbi.app import OrbiService
from orbi.config import Settings


def test_parallel_graph_search_offline(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "stat.md").write_text("La distribución de Poisson tiene media lambda")
    st = Settings(roots=[root], data_dir=tmp_path / "db", llm_enabled=False, embeddings_enabled=False)
    service = OrbiService(st)
    assert service.index(skip_embeddings=True)["indexed"] == 1
    response = service.ask("Busca documento de Poisson", "test")
    assert "stat.md" in response["reply"]
    assert response["intent"] == "search"
    assert service.store.recent("test")


def test_action_does_not_move_without_approval(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    origin = root / "a.md"
    target = root / "b.md"
    origin.write_text("texto")
    st = Settings(roots=[root], data_dir=tmp_path / "db", llm_enabled=False, embeddings_enabled=False)
    service = OrbiService(st)
    result = service.ask(f"Mueve {origin} -> {target}", "test")
    assert "PENDIENTE" in result["reply"]
    assert origin.exists() and not target.exists()


def test_memory_followup_uses_previous_search(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "poisson.md").write_text("Poisson tiene esperanza lambda")
    st = Settings(roots=[root], data_dir=tmp_path / "db", llm_enabled=False, embeddings_enabled=False)
    service = OrbiService(st)
    service.index(skip_embeddings=True)
    service.ask("Busca las notas de Poisson", "test")
    response = service.ask("¿Qué dice el primero?", "test")
    assert "poisson.md" in response["reply"]
