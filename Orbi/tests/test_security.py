from pathlib import Path
import pytest

from orbi.security import AccessDenied, ensure_allowed, check_regular_file
from orbi.config import Settings


def test_root_only(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    file = root / "a.txt"
    file.write_text("ok")
    assert ensure_allowed(file, [root]) == file
    with pytest.raises(AccessDenied):
        ensure_allowed(tmp_path / "outside.txt", [root], must_exist=False)


def test_traversal_blocked(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(AccessDenied):
        ensure_allowed(root / ".." / "sensitive", [root], must_exist=False)


def test_symlink_escape_blocked(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (root / "shortcut.txt").symlink_to(outside)
    with pytest.raises(AccessDenied):
        ensure_allowed(root / "shortcut.txt", [root])


def test_forbidden_file_type(tmp_path):
    path = tmp_path / "program.sh"
    path.write_text("echo hola")
    with pytest.raises(AccessDenied):
        check_regular_file(path)


def test_no_roots_denied(tmp_path):
    with pytest.raises(AccessDenied):
        ensure_allowed(tmp_path / "file.txt", [], must_exist=False)


def test_settings_reject_nonlocal_server(tmp_path):
    with pytest.raises(ValueError):
        Settings(roots=[tmp_path], data_dir=tmp_path / "data", ollama_url="http://example.com:11434")
