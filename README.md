# BioVision AI 2.0

Gemini Vision + Retrieval-Augmented Generation (RAG) educational image-review app for **plants, humans and animals**. This edition does not train or load a disease classifier and does not bundle disease-training datasets or pretrained disease weights.

## Features
- Upload or capture an image; Gemini Vision checks domain relevance and image quality before discussing visible observations.
- Local, inspectable lexical RAG over `knowledge_base/references.json`; each returned reference exposes its ID, title and source.
- Separate observations, possible findings, cautions, safe next steps and limitations.
- Transparent colour/texture outlier overlay. It is a visual heuristic, **not** infection segmentation, disease severity, or a diagnosis.
- Guided Gemini assistant, optional local text-to-speech, SQLite history, PDF reports and CSV export.
- Accuracy, macro precision, macro recall and macro F1 computed only from manually reviewed labels. No labels means no metrics; the app never invents a benchmark.

## Windows 11 setup (Python 3.12 recommended)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
streamlit run app.py
```
Get a Gemini API key from Google AI Studio. Do not commit the key. Alternatively create `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-2.5-flash"
```

## Streamlit Community Cloud
- Set the app entry point to `app.py`.
- Add `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in App settings → Secrets.
- SQLite is local. Ephemeral deployment filesystems may reset; use local runs for persistent history or add managed storage in a future release.

## Evaluation protocol
After analysis, enter an independently reviewed reference label and save it. The Evaluation Lab compares the top returned possible finding with that label. Metrics are agreement with this small reviewed set, **not** validated clinical accuracy. Keep reviewer protocol, sampling method and domain-specific datasets documented in any formal report. Do not tune and evaluate on the same images.

## Important limitations
- Gemini is a general multimodal model, not a validated disease classifier. Its outputs can be wrong and are not calibrated confidence scores.
- The included RAG library is small and textual. No reference-image corpus is bundled, so no image-to-reference similarity percentage is claimed.
- The overlay is a heuristic based on local colour deviation; highlighted pixels are not confirmed infected regions.
- Human skin review is not diagnosis or treatment advice. Consult a qualified clinician. For animals, consult a veterinarian. For plants, confirm with a plant pathologist/agricultural extension service before pesticide use.
- Image content is sent to the Gemini API when analysis is run. Do not upload sensitive or identifiable images without appropriate consent.
