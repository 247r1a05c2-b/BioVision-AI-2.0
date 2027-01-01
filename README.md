# BioVision AI 2.0 — Multimodal Healthcare + Hybrid Quantum ML Platform

BioVision AI 2.0 combines image-based educational review, local retrieval-augmented guidance, tabular and image-feature hybrid quantum ML experiments, independent benchmark reporting, optional IBM Quantum hardware execution, and account-scoped model artifacts.

## Multimodal BioVision workspace
- Human, animal and plant analysis domains.
- Image upload and camera capture with format, size and EXIF checks.
- Gemini Vision observations (requires GEMINI_API_KEY).
- Local lexical RAG over curated health, veterinary and plant references.
- Follow-up assistant, voice guidance and source trail.
- PDF reports, optional history, reviewer feedback and analytics.
- Responsible-use warnings and explicit uncertainty; not a diagnostic device.

## Hybrid Quantum ML workspace
- Wisconsin Diagnostic Breast Cancer public benchmark.
- Optional UCI Heart Disease and Diabetes Health Indicators datasets.
- Upload a labelled binary tabular CSV and optionally a separate independent test CSV.
- Logistic Regression, Random Forest and SVM baselines.
- Four-qubit PennyLane variational quantum classifier (angle embedding + trainable entangling layers).
- Hybrid Random Forest + VQC score fusion.
- Held-out accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves and CSV export.
- Feature screening for trained tabular models.

## Image-to-quantum integration
- Upload a ZIP with exactly two class folders, e.g. healthy/*.jpg and disease/*.jpg.
- Four transparent handcrafted features are extracted: mean red, green and blue channel values, plus grayscale texture standard deviation.
- Classical baselines, VQC and RF+VQC are trained on those image-derived features.
- A new image can be passed through the saved image-feature model for experimental scores.
- This is an explainable baseline demonstrating the image-to-quantum data path. It is not a pretrained medical image encoder or validated image diagnostic model.
- Dataset must be licensed, de-identified and split by patient/subject/site before claiming independent performance.

## Independent clinical / domain validation framework
- Upload a manifest containing image_id, group_id, domain, split, true_label, predicted_label, reviewer_id, adjudicated, source_id.
- Group IDs are checked for leakage across train/validation/test.
- Metrics are calculated only on adjudicated held-out test rows, with per-class and domain subgroup reporting.
- A benchmark report is not clinical validation. Prospective studies, qualified expert review, representative external cohorts, ethics/privacy approval, calibration and applicable regulatory review remain necessary.

## Real quantum hardware
- Optional IBM Quantum integration submits a 4-qubit angle-encoding / entangling circuit and records backend, job ID, shots and measurement counts.
- The token is entered for the run and is not saved by the application.
- Hardware execution is a circuit smoke test, not training of the disease classifier on hardware.
- Requires an IBM Quantum account, API token, available operational backend, account access/credits and Qiskit dependencies.
- PennyLane VQC training still runs on the classical state-vector simulator. No quantum advantage is claimed.

## Persistent custom model storage
- Model artifacts and optional source dataset bytes are stored in the PostgreSQL quantum_artifacts table.
- Artifacts are scoped to the authenticated OIDC subject; SQLite is used for local development.
- Cross-session persistence on the hosted app requires configuring Streamlit OIDC sign-in. Do not use session IDs for durable ownership.
- Only store licensed, de-identified data. Avoid patient identifiers and sensitive records.

## Run locally (Windows / Anaconda Prompt)

    conda create -n biovision python=3.12 -y
    conda activate biovision
    pip install -r requirements.txt
    streamlit run app.py

GEMINI_API_KEY is optional and is used only for Gemini Vision and LLM features. Quantum ML does not require a Gemini key. IBM hardware execution requires an IBM Quantum token at run time.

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
- Quantum simulation is not quantum hardware; the IBM circuit runner is a separate hardware execution demonstration.
- Gemini describes visible observations; it is not a trained image disease classifier.
- The image-to-quantum path uses handcrafted RGB/texture features, not learned medical image embeddings.
- Segmentation requires a validated domain-specific checkpoint; lesion masks are not invented.
- Do not upload identifiable patient records or use outputs for emergency, treatment, medication or pesticide decisions.
- Human and animal concerns require qualified professionals; plant issues require local agronomy expertise.

See docs/DATA_GOVERNANCE.md and docs/BENCHMARK_PROTOCOL.md before importing external datasets.
