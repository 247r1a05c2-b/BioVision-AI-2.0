# BioVision API

FastAPI service for authenticated, per-user image review. It reuses the existing Gemini Vision + local RAG implementation in `utils/vision_rag.py`; the Streamlit prototype remains available as `app.py`.

## Local run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements-api.txt
copy api/.env.example .env
# Set GEMINI_API_KEY and a private JWT_SECRET in .env
uvicorn api.main:app --reload
```

API docs: http://localhost:8000/docs

## Production requirements

Set `APP_ENV=production`, `DATABASE_URL` (Neon PostgreSQL), `JWT_SECRET`, `GEMINI_API_KEY`, `S3_BUCKET`, `AWS_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `CORS_ORIGINS` in the hosting provider's secret environment settings. The API refuses to start in production when core secrets/storage are missing. Use a private S3-compatible bucket with public access blocked and lifecycle/retention rules configured.

Passwords are Argon2-hashed; JWTs are short-lived bearer tokens; analysis rows are scoped to the authenticated user; uploaded images are re-encoded to JPEG to remove metadata; upload, login, registration, analysis and assistant routes are rate-limited. Add a managed migration workflow (Alembic), email verification, password reset, refresh-token rotation, security monitoring and a formal privacy review before a public launch.

This is not a clinical diagnostic service. Do not use model output for diagnosis, treatment or emergency decisions.
