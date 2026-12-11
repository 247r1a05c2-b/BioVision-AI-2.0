"""SQLite history storage."""
from __future__ import annotations
import io, json, os, sqlite3
from pathlib import Path
from datetime import datetime
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("BIOVISION_DATA_DIR", str(ROOT / "database"))).expanduser()
DB_PATH = DATA_DIR / "biovision.db"
def history_enabled():
    configured = os.getenv("BIOVISION_ENABLE_HISTORY")
    if configured is not None:
        return configured.strip().lower() in {"1", "true", "yes", "on"}
    return not bool(os.getenv("RENDER"))
def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=20000")
    return conn
def init_db():
    with _connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL,
            domain TEXT NOT NULL, finding TEXT NOT NULL,
            observations TEXT NOT NULL DEFAULT '[]', refs TEXT NOT NULL DEFAULT '[]',
            references_json TEXT NOT NULL DEFAULT '[]', result_json TEXT NOT NULL DEFAULT '{}',
            image BLOB, image_sha256 TEXT)""")
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(history)")}
        for column, definition in {
            "references_json": "TEXT NOT NULL DEFAULT '[]'",
            "result_json": "TEXT NOT NULL DEFAULT '{}'",
            "image_sha256": "TEXT",
        }.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE history ADD COLUMN {column} {definition}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_created ON history(created DESC)")
def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str)
def save_history(domain, result, image):
    from PIL import Image, ImageOps
    if domain not in {"plant", "human", "animal"}:
        raise ValueError("Invalid image domain.")
    if not isinstance(image, Image.Image):
        raise TypeError("A valid PIL image is required.")
    safe_image = ImageOps.exif_transpose(image).convert("RGB")
    safe_image.thumbnail((1600, 1600))
    buffer = io.BytesIO()
    safe_image.save(buffer, format="JPEG", quality=88, optimize=True)
    image_bytes = buffer.getvalue()
    findings = result.get("possible_findings") or []
    first = findings[0] if findings and isinstance(findings[0], dict) else {}
    created = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect() as conn:
        cursor = conn.execute("""INSERT INTO history(
            created, domain, finding, observations, refs, references_json,
            result_json, image, image_sha256
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
            created, domain, str(first.get("name", "No specific finding"))[:300],
            _json(result.get("visible_observations", [])),
            _json(result.get("used_reference_ids", [])),
            _json(result.get("retrieved_references", [])), _json(result),
            image_bytes, __import__("hashlib").sha256(image_bytes).hexdigest()))
        return int(cursor.lastrowid)
def history_rows(limit=100):
    limit = max(1, min(int(limit), 500))
    with _connect() as conn:
        rows = conn.execute("""SELECT id, created, domain, finding, observations,
            refs, references_json FROM history ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(row) for row in rows]
def get_history_record(record_id):
    with _connect() as conn:
        row = conn.execute("""SELECT id, created, domain, finding, observations,
            refs, references_json, result_json, image, image_sha256
            FROM history WHERE id=?""", (int(record_id),)).fetchone()
    return dict(row) if row else None
def clear_history():
    with _connect() as conn:
        return int(conn.execute("DELETE FROM history").rowcount)
def export_history_csv():
    import csv
    import io
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["id", "created", "domain", "finding", "observations", "refs"])
    writer.writeheader()
    writer.writerows(history_rows(500))
    return output.getvalue()
