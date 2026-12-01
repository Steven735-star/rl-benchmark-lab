import os
from pathlib import Path
import pytest

from orbi.config import Settings
from orbi.files import FileTools
from orbi.security import AccessDenied
from orbi.storage import Store


@pytest.fixture
def tool(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "Poisson_Math.md").write_text("Distribución de Poisson media lambda", encoding="utf-8")
    (root / "DQN_notes.txt").write_text("DQN en CartPole")
    settings = Settings(roots=[root], data_dir=tmp_path / "db")
    return FileTools(settings, Store(settings.db_path)), root


def test_name_search(tool):
    tools, root = tool
    hits = tools.name_search("Busca el archivo Poisson")
    assert hits and Path(hits[0]["path"]).name == "Poisson_Math.md"


def test_list_and_read(tool):
    tools, root = tool
    assert "Poisson_Math.md" in tools.list_files()
    assert "media lambda" in tools.read_file(str(root / "Poisson_Math.md"))


def test_move_really_requires_approval(tool):
    tools, root = tool
    src = root / "DQN_notes.txt"
    dst = root / "DQN_renamed.txt"
    msg = tools.propose_move(str(src), str(dst))
    assert "PENDIENTE" in msg
    assert src.exists() and not dst.exists()
    token = msg.split("orbi approve ")[1].splitlines()[0].strip()
    assert "completado" in tools.approve_move(token)
    assert not src.exists() and dst.exists()
    with pytest.raises(AccessDenied):
        tools.approve_move(token)


def test_move_rejects_existing_destination(tool):
    tools, root = tool
    with pytest.raises(AccessDenied):
        tools.propose_move(str(root / "DQN_notes.txt"), str(root / "Poisson_Math.md"))


def test_move_rejects_edit_between_approval(tool):
    tools, root = tool
    src = root / "DQN_notes.txt"
    msg = tools.propose_move(str(src), str(root / "renamed.txt"))
    token = msg.split("orbi approve ")[1].splitlines()[0].strip()
    src.write_text(src.read_text() + " cambiado")
    with pytest.raises(AccessDenied):
        tools.approve_move(token)
    assert src.exists()


def test_move_rejects_outside_destination(tool, tmp_path):
    tools, root = tool
    with pytest.raises(AccessDenied):
        tools.propose_move(str(root / "DQN_notes.txt"), str(tmp_path / "outside.md"))


def test_read_rejects_outside(tool, tmp_path):
    tools, root = tool
    with pytest.raises(AccessDenied):
        tools.read_file(str(tmp_path / "hidden.txt"))
