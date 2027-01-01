# Target system architecture

This document defines the standalone Hybrid Quantum Machine Learning Platform shown in the supplied architecture reference.

## End-to-end flow

1. **Multi-modal data collection** — medical images, clinical records, symptoms, vital signs, ECG/EEG/PPG measurements and public/open datasets.
2. **Data preprocessing and feature engineering** — data validation, cleaning, missing-value handling, normalization, image-safe loading, feature extraction and numeric feature encoding.
3. **Hybrid machine-learning core**
   - Classical baseline: Logistic Regression, Random Forest and SVM on numeric clinical data and image-derived features.
   - Quantum ML: four-qubit variational quantum circuit implemented in PennyLane with angle encoding and trainable entangling layers.
   - Hybrid fusion: transparent 50/50 Random Forest and VQC score blend for comparison.
4. **Disease detection and explainability** — experimental model scores, selected features, confusion matrix, ROC curve and held-out benchmark metrics.
5. **Add new disease** — account-private disease name, category, symptoms, description and reviewed reference notes; a new model is trained only after a labelled dataset is supplied.
6. **Analytics and feedback loop** — per-account prediction history, score distributions, user feedback and explicit retraining.
7. **Infrastructure and security** — Streamlit web application, account registration, salted scrypt password hashes, PostgreSQL in hosted deployment and SQLite for local development.

## Honest implementation status

| Architecture block | Current status |
|---|---|
| Image and tabular data upload | Implemented |
| Clinical / biosignal CSV ingestion | Implemented as numeric tabular/window features |
| Cleaning, imputation, scaling, feature selection | Implemented |
| Classical ML baselines | Implemented |
| PennyLane VQC simulator | Implemented |
| Hybrid RF + VQC score fusion | Implemented |
| Image-to-model pipeline | Implemented using handcrafted RGB and texture features |
| Add disease and knowledge notes | Implemented, account-scoped |
| Dashboard, confusion matrix, ROC, history and feedback | Implemented |
| Persistent model artefacts | Implemented with owner-scoped database storage |
| IBM Quantum circuit execution | Optional; requires IBM credentials and available backend |
| Production CNN / ResNet | Not implemented in this release |
| LSTM / Transformer sequence training | Not implemented in this release |
| Automated infected-region segmentation / Grad-CAM | Not implemented |
| Clinical validation | Not established; requires prospective, independently adjudicated studies |

## Important distinction

The PennyLane variational model runs on a classical state-vector simulator. The IBM Quantum page can submit a separate circuit to real hardware, but this is not hardware training of the disease classifier. No quantum advantage is claimed.

The image pipeline uses transparent handcrafted colour and texture statistics; it is not a validated medical image encoder. Numeric CSV time windows are not equivalent to a trained LSTM or Transformer. Clinical accuracy and early-detection benefit cannot be established by a demo or a dashboard alone.
