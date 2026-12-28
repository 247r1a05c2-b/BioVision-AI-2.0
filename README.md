# BioVision AI 2.0 — Hybrid Quantum Machine Learning Platform

A Streamlit research prototype for comparing classical machine learning, a PennyLane variational quantum classifier (VQC), and a simple hybrid score-fusion model across diabetes, heart-disease and breast-tumour benchmark tasks.

## Implemented modules
- Dataset acquisition: UCI Machine Learning Repository (Diabetes Health Indicators and Heart Disease) with an explicit synthetic fallback when a remote source is unavailable; Wisconsin Diagnostic Breast Cancer benchmark through scikit-learn.
- Data preparation: numeric-column selection, median imputation, standardization, ANOVA feature selection, stratified train/test split.
- Classical baselines: Logistic Regression, Random Forest and SVM.
- Quantum ML: four-qubit angle embedding, trainable entangling layers, Pauli-Z measurement on PennyLane default.qubit simulator.
- Hybrid model: equal-weight average of Random Forest and VQC class scores.
- Patient feature entry for an experimental model demonstration.
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix and downloadable CSV.
- Explainability: Random Forest feature importance and SHAP global feature contributions where SHAP is available.
- Local RAG: TF-IDF retrieval over a small, curated educational health-information knowledge base.
- Optional Gemini image description: user-supplied API key enables descriptive, non-diagnostic image review only.
- PDF research report and dataset sample downloads.
- Basic automated preprocessing tests.

## Run locally
Python 3.11 is recommended.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Set GEMINI_API_KEY only if using Gemini through an environment-managed deployment. The app also supports entering a key in the sidebar for the current session.

## Deploy
Render configuration is in render.yaml. The configured service tracks branch hybrid-quantum-rebuild.

## Important scientific limitations
- This is a student research and educational prototype, not a clinical decision-support device.
- Benchmark performance does not prove early-detection benefit, clinical validity, generalizability or patient-level risk calibration.
- The hybrid score is a simple average of two model outputs and is not calibrated.
- Quantum circuits run on a classical state-vector simulator. No quantum hardware or quantum advantage is claimed.
- If UCI retrieval fails, the interface labels the synthetic demonstration fallback.
- The local RAG corpus is intentionally small and must be expanded and reviewed against authoritative clinical sources before any broader use.
- Gemini image review is descriptive only; it is not a disease classifier.
- Do not upload personally identifiable or sensitive patient records.

## Data sources
- UCI Machine Learning Repository: https://archive.ics.uci.edu/
- Wisconsin Diagnostic Breast Cancer: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- PennyLane: https://docs.pennylane.ai/
- WHO: https://www.who.int/
- MedlinePlus: https://medlineplus.gov/


## Add a new disease from the application
The **Add New Disease** page accepts a labelled tabular CSV training dataset and an optional separate testing CSV. Users enter a disease name, choose the target column, select numeric input features, and start training. The app evaluates Logistic Regression, Random Forest and SVM; it also attempts the four-feature PennyLane VQC and hybrid score when compatible. Newly trained disease models are available in Patient Screening and Model Evaluation during the current Streamlit session.

CSV expectations:
- One record per row and a header row.
- Numeric input feature columns.
- One target/output column with exactly two labelled classes (for example, Positive and Negative).
- If a separate test CSV is supplied, it must contain the same selected feature columns and target labels.
- If no test CSV is supplied, the app creates a stratified 75/25 train/test split.
- Use a genuinely independent test dataset for a more meaningful final evaluation; do not reuse training rows as test data.

Custom disease registrations currently live in the active Streamlit session and are not permanent across browser sessions or server restarts. This feature supports binary tabular classification; image datasets, multiclass tasks and permanent model storage require additional implementation. Uploaded data should be de-identified and used only for research demonstrations.
