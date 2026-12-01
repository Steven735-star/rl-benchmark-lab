from pathlib import Path
import json
import pytest

from orbi.config import Settings
from orbi.storage import Store
from orbi.files import FileTools
from orbi.parsers import Part, chunk_parts, extract_parts
from orbi.retrieval import Retriever


class OfflineModels:
    def get_embeddings(self):
        return None


def test_chunk_overlap():
    result = chunk_parts([Part("a" * 2500, "sección")], chunk_chars=500, overlap=100, limit=10)
    assert len(result) > 1
    assert all(len(item.text) <= 500 for item in result)


def test_notebook_parsing(tmp_path):
    file = tmp_path / "a.ipynb"
    file.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["print('hola')"]}]}))
    assert "hola" in extract_parts(file)[0].text


def test_pdf_parsing_demo():
    pdf = Path(__file__).resolve().parents[1] / "examples/demo_files/estadistica_exponencial_gamma.pdf"
    parts = extract_parts(pdf)
    assert any("Gamma" in part.text for part in parts)


def test_offline_index_and_search(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "notes.md").write_text("Una variable Poisson tiene esperanza lambda")
    st = Settings(roots=[root], data_dir=tmp_path / "state")
    db = Store(st.db_path)
    tools = FileTools(st, db)
    retriever = Retriever(st, db, tools, OfflineModels())
    stats = retriever.index(skip_embeddings=True)
    assert stats["indexed"] == 1
    assert retriever.index(skip_embeddings=True)["unchanged"] == 1
    hits = retriever.semantic_search("variable Poisson esperanza")
    assert hits and hits[0]["path"].endswith("notes.md")
    (root / "notes.md").write_text("Nuevo contenido Fourier")
    assert retriever.index(skip_embeddings=True)["indexed"] == 1
    assert retriever.semantic_search("Fourier")


def test_fusion_prioritizes_agreement():
    first = [{"path": "/a.md", "score": 3, "snippet": "", "source": "name"},
             {"path": "/b.md", "score": 2, "snippet": "", "source": "name"}]
    second = [{"path": "/b.md", "score": .8, "snippet": "evidencia", "source": "semantic"}]
    result = Retriever.fuse(first, second)
    assert result[0]["path"] == "/b.md"
    assert result[0]["snippet"] == "evidencia"


def test_history_persists(tmp_path):
    db = Store(tmp_path / "state.db")
    db.add_message("s", "user", "busca estadística")
    db.add_message("s", "assistant", "encontré A")
    db.set_recent("s", ["/a.pdf", "/b.pdf"])
    reopened = Store(tmp_path / "state.db")
    assert len(reopened.history("s")) == 2
    assert reopened.recent("s")[1] == "/b.pdf"
