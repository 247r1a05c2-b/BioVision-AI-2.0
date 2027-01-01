# BioVision AI 2.0 — Multimodal Healthcare + Hybrid Quantum ML Platform

BioVision AI 2.0 combines multimodal image review, retrieval-augmented educational guidance, and a hybrid quantum-classical machine-learning research workspace.

## Multimodal BioVision workspace
- Human, animal and plant analysis domains.
- Image upload and camera capture with format, size and EXIF checks.
- Gemini Vision observations (requires GEMINI_API_KEY).
- Local lexical RAG over curated health, veterinary and plant references.
- Follow-up assistant, voice guidance and source trail.
- PDF reports, optional session history, review labels and analytics.
- Responsible-use warnings and explicit uncertainty; not a diagnostic device.

## Hybrid Quantum ML workspace
- Wisconsin Diagnostic Breast Cancer public benchmark.
- Optional UCI Heart Disease and Diabetes Health Indicators datasets.
- Upload a labelled binary tabular CSV and optionally a separate independent test CSV.
- Logistic Regression, Random Forest and SVM baselines.
- Four-qubit PennyLane variational quantum classifier (angle embedding + trainable entangling layers).
- Hybrid Random Forest + VQC score fusion.
- Held-out accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves and CSV export.
- Experimental feature-input screening for trained tabular models.

## Run locally (Windows / Anaconda Prompt)

    conda create -n biovision python=3.12 -y
    conda activate biovision
    pip install -r requirements.txt
    streamlit run app.py

GEMINI_API_KEY is optional and is used only for Gemini Vision and LLM features. Quantum ML does not require a Gemini key.

## Data sources
- Wisconsin Diagnostic Breast Cancer: scikit-learn public mirror of the UCI dataset.
- Heart Disease: UCI Machine Learning Repository dataset ID 45.
- Diabetes Health Indicators: UCI Machine Learning Repository dataset ID 891.
- User datasets: upload only de-identified, licensed data you have permission to use.

UCI datasets are fetched on demand. If retrieval fails, the app reports the error and does not silently substitute synthetic rows. Preprocessing is fitted on training data only. A stratified hold-out split is used unless a separate test CSV is supplied.

## Quantum implementation
The VQC uses four simulated qubits, angle embedding, trainable entangling layers, Pauli-Z expectation measurement and a classical optimizer. The simulator runs on ordinary CPU hardware. The hybrid score is a simple 50/50 average of Random Forest and VQC scores and is not calibrated.

## Important limitations
- Student research prototype, not a medical, veterinary or agricultural diagnostic device.
- Benchmark scores do not prove clinical validity, generalizability, patient-level risk calibration or early-detection benefit.
- Quantum simulation is not quantum hardware; no quantum advantage is claimed.
- Gemini describes visible observations; it is not a trained image disease classifier.
- Segmentation requires a validated domain-specific checkpoint; lesion masks are not invented.
- Custom uploaded disease models remain in the active session and are not permanent after a server restart.
- Do not upload identifiable patient records or use outputs for emergency, treatment, medication or pesticide decisions.
- Human and animal concerns require qualified professionals; plant issues require local agronomy expertise.

See docs/DATA_GOVERNANCE.md, docs/BENCHMARK_PROTOCOL.md and data/reference_catalog.json before using external datasets.
