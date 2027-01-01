# Target architecture and implementation status

## End-to-end pipeline

Multi-modal input (medical/biological images, clinical CSVs, vital signs and ECG/EEG/PPG-like sequence CSVs) → cleaning and feature engineering → classical models + deep ResNet18/LSTM branches → learned embeddings → PennyLane four-qubit VQC → comparative/hybrid scores → explainability and analytics → account-scoped disease catalogue, feedback and retraining.

## Feature matrix

| Architecture block | Implementation |
|---|---|
| Image and tabular data ingestion | Implemented |
| Numeric clinical/biosignal CSV ingestion | Implemented |
| CSV imputation, scaling and feature selection | Implemented |
| Classical ML baselines | Implemented |
| PennyLane VQC simulator | Implemented |
| Hybrid RF + VQC score comparison | Implemented |
| Handcrafted image feature baseline | Implemented |
| ResNet18 image branch | Optional PyTorch module; install optional requirements |
| CNN embedding → classical/VQC branch | Implemented when deep dependencies and sufficient labelled data are available |
| LSTM grouped sequence branch | Optional PyTorch module; install optional requirements |
| LSTM embedding → classical/VQC branch | Implemented when deep dependencies and sufficient labelled sequences are available |
| Grad-CAM attention overlay | Implemented for ResNet18; attention is not lesion segmentation |
| Account-scoped disease knowledge retrieval | TF-IDF retrieval and optional Gemini grounded generation implemented; requires GEMINI_API_KEY |
| Add new disease and train custom model | Implemented after labelled data is supplied |
| Dashboard, history, feedback and saved models | Implemented |
| Unified SQLite/PostgreSQL persistence | Implemented; hosted persistence requires configured PostgreSQL |
| IBM Quantum execution | Optional real hardware circuit demonstration |
| Lesion segmentation / medical-grade heatmaps | Not implemented |
| LLM answer generation | Optional Gemini grounded generation implemented; requires GEMINI_API_KEY |
| Clinical validation | Not established |

## Running the optional deep learning branch

Install `requirements-deep-learning.txt`, restart the app and use **Deep Learning Studio**. ResNet18 requires two labelled image folders. The LSTM expects long-form signal data grouped by recording/patient, sorted by a time column, with one target label per recording.

The CNN/LSTM embeddings can be passed to the classical and four-qubit VQC trainer. If a dataset is too small for the secondary hybrid classifier, the deep model remains available and the app reports the reason rather than fabricating a quantum result.

## Limitations that cannot be solved by code alone

- Real IBM hardware access requires an account, token, operational backend, queue availability and provider permissions.
- Clinical validity requires a real-world study, ethics/privacy approval, expert adjudication and independent external cohorts. A software benchmark is not clinical validation.
- Grad-CAM indicates where a network's output is sensitive; it does not identify a true infected region.
- TF-IDF RAG retrieves user-entered notes; it is not a medical LLM and cannot safely invent treatment.
- The quantum model uses classical simulation. No quantum advantage is asserted.
