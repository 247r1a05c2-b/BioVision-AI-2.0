# BioVision AI 2.0 — System Architecture

## Implemented end-to-end flow

```mermaid
flowchart TD
    U[User: Plant / Human / Animal] --> UI[Streamlit User Interface]
    UI --> CONSENT[Consent + Image Validation]
    CONSENT --> PRE[EXIF Correction / RGB / Resize]
    PRE --> ROUTE[Domain Routing]
    ROUTE --> GEM[Gemini Vision API]
    ROUTE --> RAG[Local Knowledge Base: references.json]
    RAG --> RET[Keyword / Lexical Retrieval]
    GEM --> FUSE[LLM Response + Retrieved Evidence]
    RET --> FUSE
    FUSE --> OUT[Observations + One Cautious Finding + Safe Next Steps]
    OUT --> PDF[PDF Report]
    OUT --> VOICE[Browser Voice Guidance]
    OUT --> REVIEW[Human Reviewer Labels]
    REVIEW --> METRICS[Accuracy / Macro Precision / Recall / F1]
    UI --> SIM[Optional pHash: User Image vs User Reference]
    SIM --> SIMOUT[Visual Resemblance Only]
    UI --> SQLITE[(SQLite Local History)]
    SQLITE --> DASH[History / Dashboard]
```

## What each module does

| Layer | Implementation | Important boundary |
|---|---|---|
| Interface | Streamlit, domain selector, upload/camera, optional context | Requires a valid subject/species description and image |
| Image preprocessing | Pillow orientation correction, RGB conversion, resizing | Does not identify a disease |
| Vision model | Gemini Vision through Google Gen AI SDK | LLM output is a hypothesis, not a calibrated classifier |
| Retrieval | Local lexical ranking over `knowledge_base/references.json` | Not embeddings, vector search, or a live medical database |
| Guidance | LLM response grounded with retrieved text and safety rules | No medication doses or pesticide prescriptions |
| Image comparison | 64-bit pHash against a reference image uploaded by the user | Similarity is not disease identity or verification |
| Region visualisation | RGB local-deviation heuristic | Not segmentation, Grad-CAM, or infected-area measurement |
| Database | SQLite `database/biovision.db` history table | Render public history is disabled by default; local filesystem may be ephemeral |
| Evaluation | Human-entered reviewed labels | Metrics describe only the reviewed sample; not clinical validation |
| Reporting | ReportLab PDF, CSV exports | Reports retain the same uncertainty as the analysis |

## Planned research components — not currently implemented

- Curated, source-attributed reference image collections for each domain.
- Semantic image embeddings and calibrated reference retrieval.
- A labelled, representative, held-out evaluation dataset.
- Validated disease classifier with per-class metrics.
- Validated lesion/affected-region segmentation and explainability.
- Authenticated users and persistent managed database for public multi-user deployment.

Do not present planned components as working features in an IOMP demo.
