from __future__ import annotations

import hashlib
import io
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator

import jwt
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, ImageOps, UnidentifiedImageError
from pwdlib import PasswordHash
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select, desc
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from utils.vision_rag import analyze_image, ask_assistant
from utils.report_generator import build_pdf

APP_ENV = os.getenv("APP_ENV", "development").lower()
DATABASE_URL = os.getenv("DATABASE_URL", "")
JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"
TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "720"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "12"))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1600"))
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./private_uploads")).resolve()
password_hash = PasswordHash.recommended()
bearer = HTTPBearer(auto_error=False)

if APP_ENV == "production":
    missing = [name for name, value in {
        "DATABASE_URL": DATABASE_URL, "JWT_SECRET": JWT_SECRET,
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", ""),
        "S3_BUCKET": os.getenv("S3_BUCKET", ""),
        "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID", ""),
        "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY", ""),
    }.items() if not value]
    if missing:
        raise RuntimeError("Missing production environment variables: " + ", ".join(missing))
if not JWT_SECRET:
    if APP_ENV == "production":
        raise RuntimeError("JWT_SECRET must be configured in production.")
    JWT_SECRET = "local-development-only-change-me"

engine = create_engine(DATABASE_URL, pool_pre_ping=True) if DATABASE_URL else create_engine("sqlite:///./biovision_dev.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(100))
    password_hash: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    domain: Mapped[str] = mapped_column(String(20))
    image_sha256: Mapped[str] = mapped_column(String(64))
    image_key: Mapped[str] = mapped_column(String(500))
    context: Mapped[str] = mapped_column(Text, default="")
    result_json: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

Base.metadata.create_all(bind=engine)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="BioVision AI API", version="3.0.0", description="Private image-review and evidence API.")
limiter = Limiter(key_func=get_remote_address, default_limits=["120/hour"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in os.getenv("CORS_ORIGINS", FRONTEND_ORIGIN).split(",") if x.strip()], allow_credentials=True, allow_methods=["GET","POST","DELETE","OPTIONS"], allow_headers=["Authorization","Content-Type"])

def db_session() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def token_for(user: User) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": str(user.id), "iat": now, "exp": now + timedelta(minutes=TOKEN_MINUTES)}, JWT_SECRET, algorithm=JWT_ALGORITHM)

def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(db_session)) -> User:
    if not credentials:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Session expired. Sign in again.")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="Account not found.")
    return user

class RegisterBody(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)

class LoginBody(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

class AssistantBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    domain: str = "plant"
    analysis_id: str | None = None

def safe_image(upload: UploadFile) -> tuple[Image.Image, bytes]:
    raw = upload.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not raw or len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image must be between 1 byte and {MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(raw)) as src:
            if src.width * src.height > 30_000_000:
                raise HTTPException(413, "Image exceeds the 30 megapixel safety limit.")
            img = ImageOps.exif_transpose(src).convert("RGB")
            img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=88, optimize=True)
            clean = out.getvalue()
            return img.copy(), clean
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Upload a valid JPG, PNG, or WEBP image.")

def store_private_image(key: str, data: bytes) -> str:
    bucket = os.getenv("S3_BUCKET")
    if bucket:
        import boto3
        client = boto3.client("s3", region_name=os.getenv("AWS_REGION", "ap-south-1"))
        client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="image/jpeg", ServerSideEncryption="AES256")
        return key
    if APP_ENV == "production":
        raise HTTPException(503, "Private object storage is not configured.")
    target = UPLOAD_DIR / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return str(target)

@app.get("/health")
def health():
    return {"status":"ok","service":"biovision-api","version":"3.0.0"}

@app.post("/auth/register")
@limiter.limit("5/hour")
def register(request: Request, body: RegisterBody, db: Session = Depends(db_session)):
    email = body.email.lower().strip()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists.")
    user = User(email=email, name=body.name.strip(), password_hash=password_hash.hash(body.password))
    db.add(user); db.commit(); db.refresh(user)
    return {"access_token":token_for(user),"token_type":"bearer","user":{"id":user.id,"name":user.name,"email":user.email}}

@app.post("/auth/login")
@limiter.limit("10/minute")
def login(request: Request, body: LoginBody, db: Session = Depends(db_session)):
    user = db.scalar(select(User).where(User.email == body.email.lower().strip()))
    if not user or not password_hash.verify(body.password, user.password_hash):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"access_token":token_for(user),"token_type":"bearer","user":{"id":user.id,"name":user.name,"email":user.email}}

@app.get("/auth/me")
def me(user: User = Depends(current_user)):
    return {"id":user.id,"name":user.name,"email":user.email}

@app.post("/analyses")
@limiter.limit("8/hour")
def create_analysis(request: Request, domain: str = Form(...), context: str = Form(""), image: UploadFile = File(...), user: User = Depends(current_user), db: Session = Depends(db_session)):
    domain = domain.lower().strip()
    if domain not in {"plant","human","animal"}:
        raise HTTPException(400, "Domain must be plant, human, or animal.")
    if len(context) > 600:
        raise HTTPException(400, "Context must be 600 characters or fewer.")
    prepared, encoded = safe_image(image)
    digest = hashlib.sha256(encoded).hexdigest()
    try:
        result = analyze_image(prepared, domain, context_query=context)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))
    key = f"{user.id}/{uuid.uuid4()}.jpg"
    stored_key = store_private_image(key, encoded)
    row = Analysis(user_id=user.id, domain=domain, image_sha256=digest, image_key=stored_key, context=context, result_json=__import__("json").dumps(result, ensure_ascii=False), model=str(result.get("model","")))
    db.add(row); db.commit(); db.refresh(row)
    return {"id":row.id,"domain":row.domain,"created_at":row.created_at.isoformat(),"image_sha256":digest,"result":result}

@app.get("/analyses")
def list_analyses(user: User = Depends(current_user), db: Session = Depends(db_session)):
    rows = db.scalars(select(Analysis).where(Analysis.user_id == user.id).order_by(desc(Analysis.created_at)).limit(100)).all()
    return [{"id":x.id,"domain":x.domain,"created_at":x.created_at.isoformat(),"model":x.model,"image_sha256":x.image_sha256} for x in rows]

@app.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    row = db.scalar(select(Analysis).where(Analysis.id == analysis_id, Analysis.user_id == user.id))
    if not row: raise HTTPException(404, "Analysis not found.")
    return {"id":row.id,"domain":row.domain,"created_at":row.created_at.isoformat(),"result":__import__("json").loads(row.result_json)}


def load_private_image(key: str) -> Image.Image:
    bucket = os.getenv("S3_BUCKET")
    if bucket:
        import boto3
        obj = boto3.client("s3", region_name=os.getenv("AWS_REGION", "ap-south-1")).get_object(Bucket=bucket, Key=key)
        raw = obj["Body"].read()
    else:
        raw = Path(key).read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert("RGB").copy()

@app.get("/analyses/{analysis_id}/report")
def download_report(analysis_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    row = db.scalar(select(Analysis).where(Analysis.id == analysis_id, Analysis.user_id == user.id))
    if not row:
        raise HTTPException(404, "Analysis not found.")
    try:
        image = load_private_image(row.image_key)
        result = __import__("json").loads(row.result_json)
        pdf = build_pdf(image, row.domain, result)
    except Exception:
        raise HTTPException(500, "The report could not be generated. Try again later.")
    filename = "BioVision_{}_{}.pdf".format(row.domain, row.id[:8])
    return StreamingResponse(io.BytesIO(pdf), media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="{}"'.format(filename)})

@app.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    row = db.scalar(select(Analysis).where(Analysis.id == analysis_id, Analysis.user_id == user.id))
    if not row: raise HTTPException(404, "Analysis not found.")
    if row.image_key.startswith(str(UPLOAD_DIR)):
        Path(row.image_key).unlink(missing_ok=True)
    elif os.getenv("S3_BUCKET"):
        import boto3
        boto3.client("s3", region_name=os.getenv("AWS_REGION","ap-south-1")).delete_object(Bucket=os.getenv("S3_BUCKET"), Key=row.image_key)
    db.delete(row); db.commit()
    return None

@app.post("/assistant")
@limiter.limit("20/hour")
def assistant(request: Request, body: AssistantBody, user: User = Depends(current_user), db: Session = Depends(db_session)):
    if body.domain not in {"plant","human","animal"}: raise HTTPException(400,"Invalid domain.")
    analysis = None
    if body.analysis_id:
        row = db.scalar(select(Analysis).where(Analysis.id == body.analysis_id, Analysis.user_id == user.id))
        if not row: raise HTTPException(404,"Analysis not found.")
        analysis = __import__("json").loads(row.result_json)
    try:
        answer = ask_assistant(body.question, body.domain, analysis)
    except RuntimeError as exc:
        raise HTTPException(502,str(exc))
    return {"answer":answer}

@app.get("/")
def root():
    return {"name":"BioVision AI API","docs":"/docs","health":"/health"}
