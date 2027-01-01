from __future__ import annotations
"""Account-scoped durable storage for user-uploaded training datasets."""
import hashlib
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("PLATFORM_DATA_DIR", str(ROOT / "database"))).expanduser() / "platform.db"
MAX_DATASET_BYTES = 200 * 1024 * 1024

def _postgres():
    return bool(os.getenv("DATABASE_URL", "").strip())

def _connect():
    if _postgres():
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=10)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=20000")
    return conn

def init_dataset_store():
    with _connect() as conn:
        if _postgres():
            conn.execute("""CREATE TABLE IF NOT EXISTS user_datasets (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                owner_id TEXT NOT NULL, dataset_name TEXT NOT NULL, disease_name TEXT NOT NULL,
                domain TEXT NOT NULL, file_name TEXT NOT NULL, file_type TEXT NOT NULL,
                size_bytes BIGINT NOT NULL, sha256 TEXT NOT NULL, uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                payload BYTEA NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_datasets_owner ON user_datasets(owner_id, uploaded_at DESC)")
        else:
            conn.execute("""CREATE TABLE IF NOT EXISTS user_datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL,
                dataset_name TEXT NOT NULL, disease_name TEXT NOT NULL, domain TEXT NOT NULL,
                file_name TEXT NOT NULL, file_type TEXT NOT NULL, size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL, uploaded_at TEXT NOT NULL, payload BLOB NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_datasets_owner ON user_datasets(owner_id, id DESC)")

def save_dataset(owner_id: str, dataset_name: str, disease_name: str, domain: str, file_name: str, raw: bytes):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Sign in with a persistent account to save datasets.")
    if not dataset_name.strip() or not disease_name.strip():
        raise ValueError("Enter both a dataset name and disease/task name.")
    raw = bytes(raw)
    if not raw or len(raw) > MAX_DATASET_BYTES:
        raise ValueError("Dataset must be non-empty and no larger than 200 MB.")
    ext = Path(file_name).suffix.lower()
    if ext not in {".csv", ".zip"}:
        raise ValueError("Supported upload formats are CSV for tabular data and ZIP for labelled image folders.")
    file_type = "csv" if ext == ".csv" else "image_zip"
    digest = hashlib.sha256(raw).hexdigest()
    init_dataset_store()
    with _connect() as conn:
        if _postgres():
            row = conn.execute("""INSERT INTO user_datasets
                (owner_id,dataset_name,disease_name,domain,file_name,file_type,size_bytes,sha256,payload)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (owner_id, dataset_name.strip()[:160], disease_name.strip()[:120], domain,
                 Path(file_name).name[:255], file_type, len(raw), digest, raw)).fetchone()
            return int(row["id"])
        cur = conn.execute("""INSERT INTO user_datasets
            (owner_id,dataset_name,disease_name,domain,file_name,file_type,size_bytes,sha256,uploaded_at,payload)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (owner_id, dataset_name.strip()[:160], disease_name.strip()[:120], domain,
             Path(file_name).name[:255], file_type, len(raw), digest,
             datetime.now(timezone.utc).isoformat(), raw))
        return int(cur.lastrowid)

def list_datasets(owner_id: str):
    if not owner_id or str(owner_id).startswith("session:"):
        return []
    init_dataset_store()
    with _connect() as conn:
        rows = conn.execute("""SELECT id,dataset_name,disease_name,domain,file_name,file_type,
            size_bytes,sha256,uploaded_at FROM user_datasets WHERE owner_id=%s
            ORDER BY uploaded_at DESC""" % ("%s" if _postgres() else "?"), (owner_id,)).fetchall()
    return [dict(row) for row in rows]

def get_dataset(owner_id: str, dataset_id: int):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Persistent account sign-in is required.")
    init_dataset_store()
    placeholder = "%s" if _postgres() else "?"
    with _connect() as conn:
        row = conn.execute(f"SELECT * FROM user_datasets WHERE id={placeholder} AND owner_id={placeholder}",
                           (int(dataset_id), owner_id)).fetchone()
    if not row:
        raise KeyError("Dataset not found for this account.")
    item = dict(row)
    item["payload"] = bytes(item["payload"])
    return item

def delete_dataset(owner_id: str, dataset_id: int):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Persistent account sign-in is required.")
    init_dataset_store()
    placeholder = "%s" if _postgres() else "?"
    with _connect() as conn:
        cur = conn.execute(f"DELETE FROM user_datasets WHERE id={placeholder} AND owner_id={placeholder}",
                           (int(dataset_id), owner_id))
        return int(cur.rowcount)
