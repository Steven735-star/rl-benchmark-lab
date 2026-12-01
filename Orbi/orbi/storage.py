"""Memoria conversacional, índice y bitácora local en SQLite."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time
from typing import Iterator


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user','assistant')),
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS recent_files (
    session_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (session_id, rank)
);
CREATE TABLE IF NOT EXISTS documents (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
    location TEXT NOT NULL,
    content TEXT NOT NULL,
    vector BLOB,
    dimension INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE TABLE IF NOT EXISTS pending_moves (
    token TEXT PRIMARY KEY,
    src TEXT NOT NULL,
    dest TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(str(self.path), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO messages(session_id,role,content,created_at) VALUES(?,?,?,?)",
                       (session_id, role, content, time.time()))

    def history(self, session_id: str, limit: int = 8) -> list[dict[str, str]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT role,content FROM (SELECT id,role,content FROM messages "
                "WHERE session_id=? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (session_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_recent(self, session_id: str, paths: list[str]) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM recent_files WHERE session_id=?", (session_id,))
            db.executemany("INSERT INTO recent_files(session_id,rank,path) VALUES(?,?,?)",
                           [(session_id, i, path) for i, path in enumerate(paths[:10], 1)])

    def recent(self, session_id: str) -> list[str]:
        with self.connect() as db:
            rows = db.execute("SELECT path FROM recent_files WHERE session_id=? ORDER BY rank", (session_id,)).fetchall()
        return [row["path"] for row in rows]

    def log(self, session_id: str, event: str, detail: str) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO events(session_id,event,detail,created_at) VALUES(?,?,?,?)",
                       (session_id, event, detail[:1500], time.time()))

    def document_is_current(self, path: Path, embedding_model: str) -> bool:
        stat = path.stat()
        with self.connect() as db:
            row = db.execute("SELECT mtime_ns,size,embedding_model FROM documents WHERE path=?",
                             (str(path),)).fetchone()
        return bool(row and row["mtime_ns"] == stat.st_mtime_ns and row["size"] == stat.st_size
                    and row["embedding_model"] == embedding_model)

    def save_document(self, path: Path, embedding_model: str, chunks: list[tuple[str, str, bytes | None, int]]) -> None:
        stat = path.stat()
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO documents(path,mtime_ns,size,embedding_model,indexed_at) VALUES(?,?,?,?,?)",
                       (str(path), stat.st_mtime_ns, stat.st_size, embedding_model, time.time()))
            db.execute("DELETE FROM chunks WHERE path=?", (str(path),))
            db.executemany("INSERT INTO chunks(path,location,content,vector,dimension) VALUES(?,?,?,?,?)",
                           [(str(path), location, content, vector, dim) for location, content, vector, dim in chunks])

    def chunks(self, model: str | None = None) -> list[sqlite3.Row]:
        with self.connect() as db:
            if model is None:
                return db.execute("SELECT c.path,c.location,c.content,c.vector,c.dimension,d.embedding_model "
                    "FROM chunks c JOIN documents d ON c.path=d.path").fetchall()
            return db.execute(
                "SELECT c.path,c.location,c.content,c.vector,c.dimension,d.embedding_model FROM chunks c "
                "JOIN documents d ON c.path=d.path WHERE d.embedding_model=?",
                (model,),
            ).fetchall()

    def doc_count(self) -> tuple[int, int]:
        with self.connect() as db:
            docs = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return docs, chunks

    def clean_missing(self, allowed_paths: set[str]) -> int:
        with self.connect() as db:
            paths = [r[0] for r in db.execute("SELECT path FROM documents").fetchall()]
            stale = [path for path in paths if path not in allowed_paths]
            db.executemany("DELETE FROM documents WHERE path=?", [(p,) for p in stale])
        return len(stale)
