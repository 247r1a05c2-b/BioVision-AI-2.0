from __future__ import annotations
"""Durable, owner-scoped storage for trained quantum/classical model artifacts."""
import io, json, os, sqlite3
from datetime import datetime, timezone
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("BIOVISION_DATA_DIR", str(ROOT / "database"))).expanduser() / "biovision.db"

def _postgres():
    return bool(os.getenv("DATABASE_URL", "").strip())

def _connect_sqlite():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=20000")
    return conn

def _connect_pg():
    import psycopg
    from psycopg.rows import dict_row
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=10)

def init_artifact_store():
    if _postgres():
        with _connect_pg() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS quantum_artifacts (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                owner_id TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb, payload BYTEA NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_quantum_artifacts_owner ON quantum_artifacts(owner_id, created_at DESC)")
    else:
        with _connect_sqlite() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS quantum_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL,
                name TEXT NOT NULL, kind TEXT NOT NULL, created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}', payload BLOB NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_quantum_artifacts_owner ON quantum_artifacts(owner_id, id DESC)")

def save_artifact(owner_id: str, name: str, kind: str, artifact: dict, metadata: dict | None = None):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Sign in with a persistent account before saving models across sessions.")
    init_artifact_store()
    buffer = io.BytesIO()
    joblib.dump(artifact, buffer, compress=3)
    payload = buffer.getvalue()
    meta = json.dumps(metadata or {}, default=str)
    if _postgres():
        with _connect_pg() as conn:
            row = conn.execute("""INSERT INTO quantum_artifacts(owner_id,name,kind,metadata,payload)
                VALUES(%s,%s,%s,%s::jsonb,%s) RETURNING id""",
                (owner_id, name[:160], kind[:40], meta, payload)).fetchone()
            return int(row["id"])
    with _connect_sqlite() as conn:
        cur = conn.execute("""INSERT INTO quantum_artifacts(owner_id,name,kind,created_at,metadata,payload)
            VALUES(?,?,?,?,?,?)""",
            (owner_id, name[:160], kind[:40], datetime.now(timezone.utc).isoformat(), meta, payload))
        return int(cur.lastrowid)

def list_artifacts(owner_id: str):
    if not owner_id or str(owner_id).startswith("session:"):
        return []
    init_artifact_store()
    if _postgres():
        with _connect_pg() as conn:
            rows = conn.execute("""SELECT id,name,kind,created_at,metadata FROM quantum_artifacts
                WHERE owner_id=%s ORDER BY created_at DESC""", (owner_id,)).fetchall()
        return [dict(r) for r in rows]
    with _connect_sqlite() as conn:
        rows = conn.execute("""SELECT id,name,kind,created_at,metadata FROM quantum_artifacts
            WHERE owner_id=? ORDER BY id DESC""", (owner_id,)).fetchall()
    output=[]
    for row in rows:
        item=dict(row)
        try: item["metadata"]=json.loads(item["metadata"] or "{}")
        except Exception: item["metadata"]={}
        output.append(item)
    return output

def load_artifact(owner_id: str, artifact_id: int):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Persistent account sign-in is required.")
    init_artifact_store()
    if _postgres():
        with _connect_pg() as conn:
            row=conn.execute("SELECT payload FROM quantum_artifacts WHERE id=%s AND owner_id=%s",
                (int(artifact_id),owner_id)).fetchone()
    else:
        with _connect_sqlite() as conn:
            row=conn.execute("SELECT payload FROM quantum_artifacts WHERE id=? AND owner_id=?",
                (int(artifact_id),owner_id)).fetchone()
    if not row:
        raise KeyError("Saved model was not found for this account.")
    payload=row["payload"]
    return joblib.load(io.BytesIO(bytes(payload)))

def delete_artifact(owner_id: str, artifact_id: int):
    if not owner_id or str(owner_id).startswith("session:"):
        raise ValueError("Persistent account sign-in is required.")
    init_artifact_store()
    if _postgres():
        with _connect_pg() as conn:
            return int(conn.execute("DELETE FROM quantum_artifacts WHERE id=%s AND owner_id=%s",
                (int(artifact_id),owner_id)).rowcount)
    with _connect_sqlite() as conn:
        return int(conn.execute("DELETE FROM quantum_artifacts WHERE id=? AND owner_id=?",
            (int(artifact_id),owner_id)).rowcount)
