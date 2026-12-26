"""PostgreSQL-backed session-scoped history with SQLite local fallback."""
from __future__ import annotations
import io, json, os, sqlite3, hashlib, csv
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("BIOVISION_DATA_DIR", str(ROOT / "database"))).expanduser()
DB_PATH = DATA_DIR / "biovision.db"

def _postgres():
    return bool(os.getenv("DATABASE_URL", "").strip())

def history_enabled():
    if _postgres(): return True
    configured = os.getenv("BIOVISION_ENABLE_HISTORY")
    if configured is not None: return configured.strip().lower() in {"1","true","yes","on"}
    return not bool(os.getenv("RENDER"))

def _sqlite_connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn=sqlite3.connect(DB_PATH,timeout=20)
    conn.row_factory=sqlite3.Row
    conn.execute("PRAGMA busy_timeout=20000")
    return conn

def _pg_connect():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError("PostgreSQL driver missing. Install psycopg[binary].") from exc
    return psycopg.connect(os.environ["DATABASE_URL"],row_factory=dict_row,connect_timeout=10)

def _connect():
    return _pg_connect() if _postgres() else _sqlite_connect()

def init_db():
    if _postgres():
        with _connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS analysis_history (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                owner_id TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                domain TEXT NOT NULL CHECK(domain IN ('plant','human','animal')),
                finding TEXT NOT NULL DEFAULT 'No specific finding',
                observations JSONB NOT NULL DEFAULT '[]'::jsonb,
                reference_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                references_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                result_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                image BYTEA, image_sha256 TEXT)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_history_owner_created ON analysis_history(owner_id,created_at DESC)")
            conn.execute("CREATE TABLE IF NOT EXISTS app_users (owner_id TEXT PRIMARY KEY, email TEXT NOT NULL DEFAULT '', display_name TEXT NOT NULL DEFAULT '', last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW())")
        return
    with _sqlite_connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL DEFAULT 'local',
            created TEXT NOT NULL, domain TEXT NOT NULL, finding TEXT NOT NULL,
            observations TEXT NOT NULL DEFAULT '[]', refs TEXT NOT NULL DEFAULT '[]',
            references_json TEXT NOT NULL DEFAULT '[]', result_json TEXT NOT NULL DEFAULT '{}',
            image BLOB, image_sha256 TEXT)""")
        existing={x["name"] for x in conn.execute("PRAGMA table_info(history)")}
        if "owner_id" not in existing: conn.execute("ALTER TABLE history ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'local'")
        for col,definition in {"references_json":"TEXT NOT NULL DEFAULT '[]'","result_json":"TEXT NOT NULL DEFAULT '{}'","image_sha256":"TEXT"}.items():
            if col not in existing: conn.execute(f"ALTER TABLE history ADD COLUMN {col} {definition}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_created ON history(created DESC)")


def upsert_user(owner_id, email="", display_name=""):
    if not _postgres() or not str(owner_id).startswith("oidc:"):
        return
    with _connect() as conn:
        conn.execute("""INSERT INTO app_users(owner_id,email,display_name,last_seen) VALUES(%s,%s,%s,NOW())
            ON CONFLICT(owner_id) DO UPDATE SET email=EXCLUDED.email,display_name=EXCLUDED.display_name,last_seen=NOW()""",
            (owner_id, str(email)[:320], str(display_name)[:200]))

def _json(value): return json.dumps(value,ensure_ascii=False,default=str)

def save_history(domain,result,image,owner_id="local"):
    from PIL import Image,ImageOps
    if domain not in {"plant","human","animal"}: raise ValueError("Invalid image domain.")
    if not isinstance(image,Image.Image): raise TypeError("A valid PIL image is required.")
    safe=ImageOps.exif_transpose(image).convert("RGB")
    safe.thumbnail((1600,1600))
    buf=io.BytesIO(); safe.save(buf,format="JPEG",quality=82,optimize=True)
    blob=buf.getvalue(); digest=hashlib.sha256(blob).hexdigest()
    findings=result.get("possible_findings") or []
    first=findings[0] if findings and isinstance(findings[0],dict) else {}
    finding=str(first.get("name","No specific finding"))[:300]
    obs=_json(result.get("visible_observations",[])); refs=_json(result.get("used_reference_ids",[]))
    refs_json=_json(result.get("retrieved_references",[])); result_json=_json(result)
    if _postgres():
        with _connect() as conn:
            row=conn.execute("""INSERT INTO analysis_history(owner_id,domain,finding,observations,reference_ids,references_json,result_json,image,image_sha256)
                VALUES(%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s) RETURNING id""",
                (owner_id,domain,finding,obs,refs,refs_json,result_json,blob,digest)).fetchone()
            return int(row["id"])
    with _sqlite_connect() as conn:
        cur=conn.execute("""INSERT INTO history(owner_id,created,domain,finding,observations,refs,references_json,result_json,image,image_sha256)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",(owner_id,datetime.now().astimezone().isoformat(timespec="seconds"),domain,finding,obs,refs,refs_json,result_json,blob,digest))
        return int(cur.lastrowid)

def history_rows(limit=100,owner_id="local"):
    limit=max(1,min(int(limit),500))
    if _postgres():
        with _connect() as conn:
            rows=conn.execute("""SELECT id,created_at AS created,domain,finding,observations,reference_ids AS refs,references_json
                FROM analysis_history WHERE owner_id=%s ORDER BY created_at DESC LIMIT %s""",(owner_id,limit)).fetchall()
        return [dict(x) for x in rows]
    with _sqlite_connect() as conn:
        rows=conn.execute("""SELECT id,created,domain,finding,observations,refs,references_json FROM history
            WHERE owner_id=? ORDER BY id DESC LIMIT ?""",(owner_id,limit)).fetchall()
    return [dict(x) for x in rows]

def get_history_record(record_id,owner_id="local"):
    if _postgres():
        with _connect() as conn:
            row=conn.execute("""SELECT id,created_at AS created,domain,finding,observations,reference_ids AS refs,references_json,result_json,image,image_sha256
                FROM analysis_history WHERE id=%s AND owner_id=%s""",(int(record_id),owner_id)).fetchone()
        return dict(row) if row else None
    with _sqlite_connect() as conn:
        row=conn.execute("""SELECT id,created,domain,finding,observations,refs,references_json,result_json,image,image_sha256
            FROM history WHERE id=? AND owner_id=?""",(int(record_id),owner_id)).fetchone()
    return dict(row) if row else None

def clear_history(owner_id="local"):
    if _postgres():
        with _connect() as conn: return int(conn.execute("DELETE FROM analysis_history WHERE owner_id=%s",(owner_id,)).rowcount)
    with _sqlite_connect() as conn: return int(conn.execute("DELETE FROM history WHERE owner_id=?",(owner_id,)).rowcount)

def export_history_csv(owner_id="local"):
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=["id","created","domain","finding","observations","refs"])
    writer.writeheader(); writer.writerows(history_rows(500,owner_id))
    return out.getvalue()
