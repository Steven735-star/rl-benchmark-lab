"""Regresiones de búsqueda en carpetas reales frente a archivos no relacionados."""
from pathlib import Path

from orbi.config import Settings
from orbi.files import FileTools
from orbi.storage import Store
from orbi.retrieval import Retriever


class OfflineModels:
    def get_embeddings(self):
        return None


def test_machine_learning_directory_and_notebook_outscore_noise(tmp_path):
    root = tmp_path / "Documents" / "SEMESTRE 8"
    folder = root / "AM - APRENDIZAJE DE MAQUINA"
    folder.mkdir(parents=True)
    (folder / "federated_experiment.ipynb").write_text('{"cells": []}')
    irrelevant = root / "BINANCE TRADING"
    irrelevant.mkdir()
    (irrelevant / "SECURITY.md").write_text("Security checklist")
    (irrelevant / "assets.yml").write_text("trading: market")
    st = Settings(roots=[root], data_dir=tmp_path / "state")
    hits = FileTools(st, Store(st.db_path)).name_search(
        "en que ruta se encuentran los notebooks de Machine learning, "
        "los temas de aprendizaje federado", limit=10)
    names = [h["path"] for h in hits]
    assert str(folder) in names
    assert str(folder / "federated_experiment.ipynb") in names
    assert not any("SECURITY.md" in name or "assets.yml" in name for name in names)
    assert names.index(str(folder)) < len(names) - 1


def test_name_search_not_limited_by_indexing_limit(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for i in range(530):
        (root / f"a{i:03d}.md").write_text("unrelated")
    target = root / "z_aprendizaje_federado.ipynb"
    target.write_text('{"cells": []}')
    st = Settings(roots=[root], data_dir=tmp_path / "state", max_files=500)
    found = FileTools(st, Store(st.db_path)).name_search("notebook de aprendizaje federado")
    assert any(hit["path"] == str(target) for hit in found)


def test_reindex_removes_files_from_previous_authorized_root(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "security.md").write_text("security notes")
    (new / "aprendizaje.md").write_text("Aprendizaje federado")
    settings = Settings(roots=[old], data_dir=tmp_path / "state")
    db = Store(settings.db_path)
    tools = FileTools(settings, db)
    retriever = Retriever(settings, db, tools, OfflineModels())
    retriever.index(skip_embeddings=True)
    assert db.doc_count()[0] == 1
    settings.roots = [new]
    stats = retriever.index(skip_embeddings=True)
    assert stats["removed_from_index"] == 1
    assert db.doc_count()[0] == 1
    assert db.chunks()[0]["path"] == str(new / "aprendizaje.md")
