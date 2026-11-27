import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def _db():
    path = Path(os.getenv("RESEARCH_DB_PATH", "data/research.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_storage() -> None:
    with _db() as db:
        db.execute("CREATE TABLE IF NOT EXISTS research (id TEXT PRIMARY KEY, topic TEXT NOT NULL, report TEXT NOT NULL, sources TEXT NOT NULL, created_at TEXT NOT NULL, evidence_status TEXT NOT NULL DEFAULT 'unknown', retrieval_audit TEXT NOT NULL DEFAULT '{}')")
        research_columns = {row[1] for row in db.execute("PRAGMA table_info(research)").fetchall()}
        if "evidence_status" not in research_columns:
            db.execute("ALTER TABLE research ADD COLUMN evidence_status TEXT NOT NULL DEFAULT 'unknown'")
        if "retrieval_audit" not in research_columns:
            db.execute("ALTER TABLE research ADD COLUMN retrieval_audit TEXT NOT NULL DEFAULT '{}'")
        db.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, name TEXT NOT NULL, chunks INTEGER NOT NULL, created_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS gap_analyses (id TEXT PRIMARY KEY, topic TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL)")


def save_gap_analysis(item: dict) -> None:
    with _db() as db:
        db.execute("INSERT INTO gap_analyses VALUES (?, ?, ?, ?)", (item["id"], item["topic"], json.dumps(item), item["created_at"]))


def get_gap_analysis(analysis_id: str):
    with _db() as db:
        row = db.execute("SELECT payload FROM gap_analyses WHERE id=?", (analysis_id,)).fetchone()
    return json.loads(row["payload"]) if row else None


def list_gap_analyses(limit: int = 20):
    with _db() as db:
        rows = db.execute("SELECT id, topic, created_at FROM gap_analyses ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def save_research(item: dict) -> None:
    with _db() as db:
        db.execute("INSERT INTO research (id, topic, report, sources, created_at, evidence_status, retrieval_audit) VALUES (?, ?, ?, ?, ?, ?, ?)", (item["id"], item["topic"], item["report"], json.dumps(item["sources"]), item["created_at"], item.get("evidence_status", "unknown"), json.dumps(item.get("retrieval_audit", {}))))


def get_research(research_id: str):
    with _db() as db:
        row = db.execute("SELECT * FROM research WHERE id=?", (research_id,)).fetchone()
    return {**dict(row), "sources": json.loads(row["sources"]), "retrieval_audit": json.loads(row["retrieval_audit"] or "{}")} if row else None


def list_research():
    with _db() as db:
        rows = db.execute("SELECT id, topic, created_at FROM research ORDER BY created_at DESC LIMIT 50").fetchall()
    return [dict(row) for row in rows]


def save_document(document_id: str, name: str, chunks: int) -> None:
    with _db() as db:
        db.execute("INSERT INTO documents VALUES (?, ?, ?, ?)", (document_id, name, chunks, datetime.now(timezone.utc).isoformat()))


def list_documents():
    with _db() as db:
        return [dict(row) for row in db.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()]
