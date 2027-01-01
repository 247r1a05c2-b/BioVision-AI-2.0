from __future__ import annotations
"""Persistence and account layer for the standalone Hybrid Quantum Disease Platform."""
import hashlib, hmac, os, secrets, sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
DB_PATH=Path(os.getenv("PLATFORM_DATA_DIR",str(ROOT/"database")))/"platform.db"

def _pg():
    return bool(os.getenv("DATABASE_URL","").strip())

def _sqlite():
    DB_PATH.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB_PATH,timeout=20)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA busy_timeout=20000")
    return c

def _postgres():
    import psycopg
    from psycopg.rows import dict_row
    return psycopg.connect(os.environ["DATABASE_URL"],row_factory=dict_row,connect_timeout=10)

def _db():
    return _postgres() if _pg() else _sqlite()

def init_store():
    with _db() as c:
        if _pg():
            c.execute("""CREATE TABLE IF NOT EXISTS platform_users(
                username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user', created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            c.execute("""CREATE TABLE IF NOT EXISTS disease_registry(
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, owner TEXT NOT NULL,
                name TEXT NOT NULL, category TEXT NOT NULL, description TEXT NOT NULL,
                symptoms TEXT NOT NULL, knowledge TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), UNIQUE(owner,name))""")
            c.execute("""CREATE TABLE IF NOT EXISTS platform_events(
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, owner TEXT NOT NULL,
                event_type TEXT NOT NULL, disease TEXT NOT NULL DEFAULT '',
                result TEXT NOT NULL DEFAULT '', score DOUBLE PRECISION,
                body_part TEXT NOT NULL DEFAULT '', created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_platform_events_owner ON platform_events(owner,created_at DESC)")
        else:
            c.execute("""CREATE TABLE IF NOT EXISTS platform_users(
                username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL)""")
            c.execute("""CREATE TABLE IF NOT EXISTS disease_registry(
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL,
                name TEXT NOT NULL, category TEXT NOT NULL, description TEXT NOT NULL,
                symptoms TEXT NOT NULL, knowledge TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL, UNIQUE(owner,name))""")
            c.execute("""CREATE TABLE IF NOT EXISTS platform_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL,
                event_type TEXT NOT NULL, disease TEXT NOT NULL DEFAULT '',
                result TEXT NOT NULL DEFAULT '', score REAL,
                body_part TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_platform_events_owner ON platform_events(owner,id DESC)")

def _hash(password,salt):
    return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=2**14,r=8,p=1).hex()

def register(username,password):
    init_store()
    username=username.strip().lower()
    if len(username)<3 or len(username)>64 or not username.replace("_","").replace("-","").isalnum():
        raise ValueError("Username must be 3–64 letters, numbers, _ or -.")
    if len(password)<10: raise ValueError("Use a password with at least 10 characters.")
    salt=secrets.token_hex(16); digest=_hash(password,salt)
    try:
        with _db() as c:
            if _pg():
                c.execute("INSERT INTO platform_users(username,password_hash,salt,role) VALUES(%s,%s,%s,'user')",(username,digest,salt))
            else:
                c.execute("INSERT INTO platform_users(username,password_hash,salt,role,created_at) VALUES(?,?,?,'user',?)",(username,digest,salt,datetime.now(timezone.utc).isoformat()))
    except Exception as exc:
        if "unique" in str(exc).lower() or "duplicate" in str(exc).lower(): raise ValueError("That username is already registered.") from exc
        raise
    return username

def authenticate(username,password):
    init_store(); username=username.strip().lower()
    with _db() as c:
        row=c.execute("SELECT username,password_hash,salt,role FROM platform_users WHERE username="+("%s" if _pg() else "?"),(username,)).fetchone()
    if not row or not hmac.compare_digest(_hash(password,row["salt"]),row["password_hash"]):
        return None
    return {"username":row["username"],"role":row["role"]}

def add_disease(owner,name,category,description,symptoms,knowledge=""):
    init_store()
    name=name.strip()
    if not name or len(name)>120: raise ValueError("Enter a disease name (maximum 120 characters).")
    if not category.strip(): raise ValueError("Choose a category.")
    if _pg():
        sql="INSERT INTO disease_registry(owner,name,category,description,symptoms,knowledge) VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(owner,name) DO UPDATE SET category=EXCLUDED.category,description=EXCLUDED.description,symptoms=EXCLUDED.symptoms,knowledge=EXCLUDED.knowledge"
        args=(owner,name,category.strip(),description.strip(),symptoms.strip(),knowledge.strip())
    else:
        sql="INSERT INTO disease_registry(owner,name,category,description,symptoms,knowledge,created_at) VALUES(?,?,?,?,?,?,?) ON CONFLICT(owner,name) DO UPDATE SET category=excluded.category,description=excluded.description,symptoms=excluded.symptoms,knowledge=excluded.knowledge"
        args=(owner,name,category.strip(),description.strip(),symptoms.strip(),knowledge.strip(),datetime.now(timezone.utc).isoformat())
    with _db() as c: c.execute(sql,args)

def list_diseases(owner):
    init_store()
    with _db() as c:
        rows=c.execute("SELECT id,name,category,description,symptoms,knowledge,created_at FROM disease_registry WHERE owner="+("%s" if _pg() else "?")+" ORDER BY name",(owner,)).fetchall()
    return [dict(r) for r in rows]

def record_event(owner,event_type,disease="",result="",score=None,body_part=""):
    init_store()
    vals=(owner,event_type,disease,result,score,body_part)
    if _pg():
        sql="INSERT INTO platform_events(owner,event_type,disease,result,score,body_part) VALUES(%s,%s,%s,%s,%s,%s)"
    else:
        sql="INSERT INTO platform_events(owner,event_type,disease,result,score,body_part,created_at) VALUES(?,?,?,?,?,?,?)"
        vals=vals+(datetime.now(timezone.utc).isoformat(),)
    with _db() as c: c.execute(sql,vals)

def get_events(owner,limit=1000):
    init_store()
    with _db() as c:
        rows=c.execute("SELECT event_type,disease,result,score,body_part,created_at FROM platform_events WHERE owner="+("%s" if _pg() else "?")+" ORDER BY created_at DESC LIMIT "+str(max(1,min(int(limit),5000))),(owner,)).fetchall()
    return [dict(r) for r in rows]
