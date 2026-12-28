# BioVision AI 2.0 — Hybrid Quantum Machine Learning Platform

A research and educational prototype comparing classical machine learning, a variational quantum classifier (VQC), and a hybrid probability-fusion model for three public-health dataset tasks: diabetes, heart disease, and breast tumour classification.

## Current implementation
- UCI dataset retrieval for Diabetes Health Indicators, Heart Disease, and Breast Cancer.
- Clearly labelled synthetic fallback data if UCI is unavailable (except breast cancer, which falls back to the built-in Wisconsin dataset).
- Median imputation, scaling, feature selection, and stratified train/test split.
- Logistic Regression, Random Forest, SVM, PennyLane VQC, and RF+VQC hybrid.
- Held-out evaluation: accuracy, precision, recall, F1, ROC-AUC, and confusion matrices.
- Streamlit dashboard, selected-record demo, quantum lab, CSV downloads.

## Run locally
Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Render
This repository includes `render.yaml`. Connect the repository and select branch `hybrid-quantum-rebuild`, then create the web service. The app runs on the free plan where available; first boot may take time. The service fetches public UCI datasets at runtime.

## Scientific and medical limitations
- This is not a clinical diagnostic device and is not validated for patient care.
- Public benchmark datasets may not represent a user's population or clinical setting.
- Quantum circuits execute on PennyLane's classical state-vector simulator; no quantum hardware or quantum advantage is claimed.
- The hybrid output is a simple average of Random Forest and VQC scores, not a clinically calibrated risk probability.
- The Diabetes UCI dataset may be a population survey dataset rather than patient-level diagnostic records; interpret its labels and features in the source context.
- If UCI cannot be reached, the app may use synthetic demonstration records. The interface displays the actual data source.
- Do not enter identifiable patient information.

## Sources
- UCI Machine Learning Repository: https://archive.ics.uci.edu/
- Scikit-learn Wisconsin Diagnostic Breast Cancer: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- PennyLane documentation: https://docs.pennylane.ai/
