# Hybrid Quantum Machine Learning Platform for Early Disease Detection

A standalone research application for MedTech, BioTech and HealthTech. This repository contains one project only: the Hybrid Quantum Machine Learning Platform for Early Disease Detection. It is not a BioVision product and does not depend on another application.

## Architecture

1. Multi-modal data collection: labelled medical/biological image archives, clinical CSVs, vital signs and biosignal CSVs, plus public datasets.
2. Preprocessing and feature engineering: data inspection, numeric conversion, missing-value imputation, scaling, feature selection and safe image extraction.
3. Classical ML: Logistic Regression, Random Forest and SVM baselines.
4. Quantum ML: four-qubit PennyLane variational quantum classifier (angle embedding, trainable entangling layers and Pauli-Z measurement).
5. Hybrid fusion: compare classical models, VQC and a simple Random Forest + VQC score blend.
6. Disease detection and explainability: model scores, selected features, confusion matrix, ROC curves and class-level metrics.
7. Add new disease: per-account disease catalogue with category, symptoms, descriptions and knowledge notes; train a model by uploading labelled data.
8. Analytics and feedback loop: account-scoped prediction history, score distributions, feedback records and explicit retraining.
9. Deployment and security: Streamlit web app, account registration, salted scrypt password hashes, SQLite locally and PostgreSQL when DATABASE_URL is set.

## Run locally (Windows / Anaconda Prompt)

    conda create -n quantum-health python=3.12 -y
    conda activate quantum-health
    pip install -r requirements.txt
    streamlit run app.py

Open the local URL printed by Streamlit (normally http://localhost:8501). Create an account in the application. The app creates its database tables automatically.

## Deploy

The app is configured for Render with a Python runtime and Streamlit health endpoint. Set DATABASE_URL to a PostgreSQL connection string in the Render service environment for persistent hosted storage. Without it, SQLite is used; on ephemeral hosting, local SQLite may be reset on redeploy or instance replacement.

## Data sources

- Wisconsin Diagnostic Breast Cancer: scikit-learn public dataset mirror.
- Heart Disease: UCI Machine Learning Repository dataset ID 45.
- Diabetes Health Indicators: UCI Machine Learning Repository dataset ID 891.
- User-supplied data: CSV or a ZIP containing two labelled image folders.

Public UCI datasets are fetched on demand. If retrieval fails, the application reports the error; it does not silently replace missing data with synthetic samples. Only upload licensed, de-identified data.

## Supported custom datasets

### Tabular / clinical / biosignal CSV
Use numeric input features and one binary target column. At least 24 labelled rows and eight rows per class are required by the current benchmark trainer. An optional independent test CSV must contain the same feature columns and target labels.

### Image ZIP
Use exactly two class directories, e.g.:

    dataset.zip
      healthy/
        image001.jpg
        image002.jpg
      disease/
        image101.jpg
        image102.jpg

At least 24 readable images and eight per class are required. Four transparent features are extracted (mean red, green and blue channels, grayscale texture standard deviation) and passed to the same classical/VQC trainer. This is a baseline bridge from images to quantum ML, not a medical-grade CNN or pretrained image encoder.

## Quantum implementation and limitations

The VQC uses four qubits on PennyLane's classical state-vector simulator. It does not run on quantum hardware. The separate IBM Quantum page submits a four-qubit circuit to real hardware when the user provides an IBM Quantum token and has access to an operational backend. That hardware circuit is a demonstration, not quantum training of the disease classifier.

The current release does not include production CNN/ResNet training, LSTM/Transformer sequence models, automated lesion segmentation/heatmaps, or prospective clinical validation. Biosignal CSVs are currently treated as numeric tabular/window features. These are explicit next development phases, not claimed features.

The hybrid score is a simple 50/50 average of Random Forest and VQC outputs and is not calibrated. A model score is not a patient-specific disease probability. No quantum advantage is claimed.

## Clinical and safety boundary

This is a student research prototype, not a medical device or clinical decision-support system. Benchmark scores do not prove early-detection benefit, clinical validity, generalizability, patient-level calibration or regulatory clearance. Qualified professionals must interpret any health-related information. Never use the application for emergencies or treatment decisions.

## Project structure

- app.py — Streamlit application and navigation.
- utils/hybrid_quantum.py — classical and PennyLane VQC training.
- utils/quantum_image.py — image feature extraction and image-model inference.
- utils/quantum_hardware.py — optional IBM Quantum circuit execution.
- utils/quantum_artifacts.py — account-scoped model persistence.
- utils/platform_store.py — accounts, disease catalogue and feedback/history.
- utils/clinical_validation.py — independent manifest metrics and leakage checks.
