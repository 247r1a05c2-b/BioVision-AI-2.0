# BioVision AI 2.0

BioVision AI 2.0 is a Python 3.12 / Streamlit educational image-review prototype for plant, human-skin, and animal images. It combines Gemini Vision with a small, transparent local text-reference library (RAG).

> **Safety boundary:** BioVision is not a medical, veterinary, or agricultural diagnostic device. It cannot diagnose, rule out disease, estimate validated severity, prescribe treatment, or replace a qualified professional. Do not use it for emergencies or treatment decisions.

## What is included

- Image upload and camera capture for plant, human, and animal domains.
- Image type/size checks, EXIF orientation correction, image resizing, and metadata-stripping re-encoding before analysis.
- Gemini Vision domain/quality review and structured visible observations.
- Local, inspectable lexical RAG over \`knowledge_base/references.json\`; retrieved IDs, titles, content, and sources are included in reports.
- Context text field to improve retrieval relevance.
- Heuristic colour-outlier overlay, clearly labelled as a visual heuristic rather than disease segmentation.
- Guided Gemini assistant with safety instructions.
- Optional local text-to-speech extra.
- SQLite history with schema migration, complete analysis JSON, retrieved reference details, image digest, and PDF restoration.
- History is opt-in per analysis and disabled by default on Render/public hosting unless explicitly enabled.
- PDF reports and CSV export.
- Evaluation metrics based only on manually reviewed labels; results are agreement with the submitted review set, not validated diagnostic accuracy.
- Automated unit tests and GitHub Actions CI.

## Project history

This repository is the separate BioVision AI 2.0 project. The original BioVision 1 project is not modified by this repository.

1. **Original BioVision concept:** the earlier BioVision application included domain-specific screens and image workflows. Its classifier/training-dependent components are not carried into this version.
2. **Hybrid prototype:** the Gemini/RAG hybrid was used as the starting point for a lighter implementation. Training pipelines, TensorFlow disease-classifier dependencies, bundled disease datasets, and pretrained disease weights were excluded.
3. **BioVision AI 2.0 repository:** a separate repository was created with a Streamlit app, Gemini Vision, local reference retrieval, visual heuristic overlay, evaluation, PDF reports, voice helper, and SQLite history.
4. **Hardening update:** history now stores complete result/evidence payloads with a migration for existing SQLite databases; upload handling, consent, privacy controls, report restoration, model fallback, RAG ranking, PDF escaping, domain-separated evaluation, CI, and Render configuration have been improved.

## Requirements

- Python 3.12
- Gemini API key from Google AI Studio
- Internet access when calling Gemini
- No local disease-model training or pretrained disease weights are required

## Windows / Anaconda Prompt setup

From the repository folder:

\`\`\`bat
conda create -n biovision python=3.12 -y
conda activate biovision
python -m pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

Create a local \`.env\` file from \`.env.example\`, then put your own key only in that local file:

\`\`\`env
GEMINI_API_KEY=your_private_key
GEMINI_MODEL=gemini-2.5-flash
BIOVISION_ENABLE_HISTORY=true
\`\`\`

The \`.env\` file is ignored by Git. Never commit API keys, paste them into source files, or share them in screenshots.

Run:

\`\`\`bat
python -m streamlit run app.py
\`\`\`

Alternatively, use Streamlit Secrets in \`.streamlit/secrets.toml\`:

\`\`\`toml
GEMINI_API_KEY = "your_private_key"
GEMINI_MODEL = "gemini-2.5-flash"
BIOVISION_ENABLE_HISTORY = true
\`\`\`

The example secrets file contains only placeholders and is safe to commit.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| \`GEMINI_API_KEY\` | Private Google Gemini API key | Required for AI features |
| \`GEMINI_MODEL\` | Gemini model name | \`gemini-2.5-flash\` |
| \`BIOVISION_ENABLE_HISTORY\` | Enable server-side SQLite history | Enabled locally; disabled on Render |
| \`BIOVISION_DATA_DIR\` | Directory for SQLite and reviewed labels | Project \`database/\` folder |
| \`BIOVISION_MAX_UPLOAD_MB\` | Maximum uploaded image size | 15 MB |
| \`BIOVISION_MAX_IMAGE_SIDE\` | Maximum image width/height after preparation | 1600 px |

The application attempts a secondary model only when the configured model is not found. Quota, permission, and API-key errors are not hidden by model fallback.

## Deploy on Render

Render is the recommended host for this Streamlit/Python application. Vercel is designed primarily for frontend and serverless workloads and is not the straightforward native host for a persistent Streamlit server.

1. Push this repository to GitHub.
2. In Render, create a new Blueprint and select this repository.
3. Render reads \`render.yaml\` and creates the web service.
4. In the service environment settings, add \`GEMINI_API_KEY\` with your private key.
5. Optionally set \`GEMINI_MODEL\` to a model enabled for your Google AI Studio project.
6. Deploy and check the service logs.

The included Render configuration disables server-side image history by default. The free instance may sleep and its filesystem is ephemeral. Do not enable shared history on a public service without authentication, per-user data isolation, a retention policy, and persistent storage. If durable history is required, add a managed database and private object storage as a separate production phase.

## Tests

\`\`\`bat
python -m unittest discover -s tests -v
\`\`\`

Tests cover retrieval, invalid domains, overlay semantics, reviewed-label metrics, and JSON parsing. CI runs these tests on Python 3.12. Live Gemini integration requires a private API key and is intentionally not part of CI.

## Architecture

\`\`\`text
BioVision-AI-2.0/
├── app.py
├── utils/
│   ├── vision_rag.py
│   ├── visual_analysis.py
│   ├── evaluation.py
│   ├── report_generator.py
│   ├── storage.py
│   └── voice.py
├── knowledge_base/
│   └── references.json
├── tests/
│   └── test_core.py
├── .github/workflows/ci.yml
├── render.yaml
├── requirements.txt
└── requirements-voice.txt
\`\`\`

## Known limitations and production roadmap

- The current reference library is small (six initial entries) and is not a comprehensive disease knowledge base. It must be expanded with verified, licensed, domain-reviewed sources and update/version metadata.
- Retrieval is local lexical ranking, not embedding-based semantic search. It does not perform image-to-reference similarity.
- Gemini is a general multimodal model, not a validated diagnostic model. Outputs can be inaccurate, biased, or inconsistent.
- The visual overlay detects local colour deviations only. It is not a lesion detector, segmentation mask, infection map, or severity estimate.
- The current app does not include user authentication, role-based access, per-user data isolation, audit logging, rate limiting, or formal consent management. Public history is therefore disabled by default.
- SQLite is suitable for local/private prototype use. Multi-user production needs a managed database, private object storage, access control, backups, retention/deletion workflows, and monitoring.
- Human/animal use requires qualified clinical review, representative validation, privacy/security assessment, and applicable regulatory review before any real-world diagnostic claim.
- Plant recommendations require local species, crop, geography, and growing-condition context; pesticide decisions must follow local rules and qualified advice.

## Privacy

When analysis is run, the selected image and prompt are sent to Google's Gemini API. The app re-encodes images to strip EXIF metadata, but users should still avoid uploading identifiable or sensitive images unless they have appropriate consent and authority. Review Google's current Gemini API terms and privacy documentation before deployment.

## License

No license is currently declared. Add an explicit license before accepting external contributions or redistributing the project.
