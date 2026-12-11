# BioVision AI 3.0 — SaaS platform track

This branch adds a separate Next.js + FastAPI application while preserving the existing Streamlit prototype and its original BioVision 1 predecessor.

## Architecture

- `frontend/`: Next.js 15 / React 19 responsive dashboard and account UI.
- `api/`: FastAPI service with registration, login, Argon2 password hashing, JWT authentication, account-scoped analyses, private image storage, assistant endpoint and rate limits.
- `utils/vision_rag.py`: shared Gemini Vision + transparent local lexical RAG implementation.
- PostgreSQL: set `DATABASE_URL` to a Neon connection string.
- S3-compatible private bucket: images are stored under user-specific object keys; public access must remain blocked.
- Vercel: deploy the `frontend` directory as the project root.
- Render: use `render-saas.yaml` to deploy the API. Review the plan and pricing before provisioning.

## Local development

API (Python 3.12 recommended):

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements-api.txt
Copy-Item api/.env.example .env
# Fill local secrets in .env; never commit it.
uvicorn api.main:app --reload
```

Frontend (Node.js 20+):

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
npm run dev
```

Open http://localhost:3000. API docs: http://localhost:8000/docs.

## Deploy checklist

1. Revoke any API key that has been pasted into chat, logs, screenshots, or source control. Generate a replacement.
2. Create a Neon PostgreSQL database and set Render's `DATABASE_URL` to its pooled connection string using the `postgresql+psycopg://` driver prefix.
3. Create a private S3-compatible bucket with public access blocked. Add bucket credentials as Render environment secrets.
4. Deploy the API using `render-saas.yaml`; set `GEMINI_API_KEY`, `DATABASE_URL`, `S3_BUCKET`, credentials and a secure `JWT_SECRET`.
5. Deploy `frontend/` to Vercel and set `NEXT_PUBLIC_API_URL` to the Render API URL.
6. Set Render `FRONTEND_ORIGIN` and `CORS_ORIGINS` to the exact Vercel production domain.
7. Verify health, registration, login, image upload, user isolation, history deletion and assistant requests before inviting users.

## Important readiness boundary

This is a functional SaaS foundation, not a certified or clinically validated product. Before real public multi-user launch, add Alembic migrations, verified email and password reset, refresh-token rotation, CSRF strategy if moving to cookies, stronger session revocation, audit events, malware/content scanning, image retention/deletion policy, backups, observability, load/security testing and legal/privacy review. Human/animal image analysis must not be marketed as diagnosis. The current RAG corpus is small and lexical; expand it only with licensed, verified, domain-reviewed sources.
