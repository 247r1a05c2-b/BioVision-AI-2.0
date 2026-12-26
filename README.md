# BioVision AI 2.0

**Multimodal educational image-review workspace for plants, humans, and animals.**

This branch upgrades the Streamlit interface to a dark navy / electric-blue dashboard and adds structured user context, workflow overview, analytics, and Docker deployment support. The application remains an educational prototype; it is not a medical, veterinary, or agricultural diagnostic device.

## What works in this version

- Upload or camera capture for plant, human, and animal images.
- Subject/species, symptoms, affected body/plant part, and optional context fields.
- Optional soil/growing-medium field for plants and optional blood-type field for human/animal records (not used for inference).
- Image format and size validation, EXIF orientation correction, RGB conversion, resizing, and metadata-stripping re-encoding.
- Gemini Vision image review and structured visible observations.
- Optional perceptual-hash comparison between an uploaded image and a user-supplied reference image, with a transparent visual-similarity score and method disclosure.
- Local lexical RAG over `knowledge_base/references.json`, with retrieved IDs, source titles, content, and source URLs.
- Experimental colour-deviation overlay, clearly labelled as a heuristic and not disease segmentation.
- AI assistant, PDF report, optional local voice helper, SQLite history, CSV export, and reviewer-entered evaluation metrics.
- Dark navy / blue theme, workflow overview, and analytics dashboard.
- Render Blueprint and Dockerfile for hosting.

## Important: what is not implemented

The architecture illustration includes several advanced model features that are not present in the current source and must not be represented as working:

- No trained CNN / EfficientNet disease classifier or validated classifier weights.
- No CLIP image embeddings or semantic disease-image similarity score. The optional pHash tool measures visual resemblance only between two images supplied in the current session.
- No Grad-CAM explainability.
- No YOLO lesion localization or verified affected-region segmentation.
- No calibrated confidence percentage, symptom-match percentage, or validated severity percentage.
- No FAISS/vector database; current retrieval is local lexical ranking.
- No comprehensive external disease database.
- No user authentication or per-user history isolation.

The dashboard explicitly labels these limitations. The reference-image comparison requires the user to provide a reference image and source; no trusted image collection is bundled. Metrics in Evaluation Lab are calculated only from independently reviewed labels; they are not clinical or diagnostic accuracy.

## Windows / Anaconda Prompt setup

Python 3.12 is recommended.

```bat
conda create -n biovision python=3.12 -y
conda activate biovision
git clone -b upgrade/dark-blue-multimodal-dashboard https://github.com/247r1a05c2-b/BioVision-AI-2.0.git
cd BioVision-AI-2.0
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your private Gemini API key:

```env
GEMINI_API_KEY=your_private_key
GEMINI_MODEL=gemini-2.5-flash
BIOVISION_ENABLE_HISTORY=true
```

Run locally:

```bat
python -m streamlit run app.py
```

Open http://localhost:8501.

Never commit `.env`, API keys, private images, or local databases.

## Deploy as a public webpage

### Option 1 — Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/.
2. Select this GitHub repository.
3. Choose branch `upgrade/dark-blue-multimodal-dashboard`.
4. Set the main file path to `app.py`.
5. In App settings → Secrets, add:

```toml
GEMINI_API_KEY = "your-private-key"
GEMINI_MODEL = "gemini-2.5-flash"
BIOVISION_ENABLE_HISTORY = false
```

6. Deploy. Streamlit will provide a public `*.streamlit.app` URL.

### Option 2 — Render

1. Create a new Blueprint at https://render.com/.
2. Connect this repository and select branch `upgrade/dark-blue-multimodal-dashboard`.
3. Render reads `render.yaml`.
4. Add `GEMINI_API_KEY` in the service environment.
5. Deploy and inspect the build logs.

The free service may sleep and its local filesystem is ephemeral. Public history is disabled by default.

### Option 3 — Docker / any container host

```bash
docker build -t biovision-ai .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="your-private-key" biovision-ai
```

Open http://localhost:8501. The Dockerfile listens on the platform-provided `PORT` when deployed.

## Configuration

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Private Gemini API key |
| `GEMINI_MODEL` | Gemini model name; default `gemini-2.5-flash` |
| `BIOVISION_ENABLE_HISTORY` | Local SQLite history; keep false on public multi-user hosting |
| `BIOVISION_DATA_DIR` | Optional path for database and reviewed labels |
| `BIOVISION_MAX_UPLOAD_MB` | Maximum image upload size |
| `BIOVISION_MAX_IMAGE_SIDE` | Maximum prepared image side length |

## Tests

```bat
python -m unittest discover -s tests -v
```

Live Gemini requests require a private API key and are not part of automated tests.

## Privacy and safety

Images are sent to Google's Gemini API when the user requests analysis and confirms permission. Avoid uploading identifiable or sensitive images. The app is not intended for emergency decisions, diagnosis, prescribing, treatment selection, or pesticide recommendations. Seek qualified professional assessment.

## Project separation

BioVision AI 2.0 remains a separate lightweight project. It does not modify BioVision 1 and does not pull in BioVision 1's TensorFlow training stack or synthetic placeholder datasets.
