# Hybrid Quantum Machine Learning Platform for Early Disease Detection

A standalone research prototype for MedTech, BioTech and HealthTech. This repository contains one project: the Hybrid Quantum Machine Learning Platform for Early Disease Detection.

## Architecture and modules

1. **Multi-modal data** — labelled medical/biological image ZIPs, clinical CSVs, numeric biosignal sequences and public benchmark datasets.
2. **Preprocessing** — CSV validation, missing-value imputation, scaling, feature selection, image resizing/normalization and grouped signal sequence preparation.
3. **Classical ML** — Logistic Regression, Random Forest and SVM.
4. **Quantum ML** — four-qubit PennyLane variational quantum classifier with angle embedding and trainable entangling layers on a classical state-vector simulator.
5. **Deep image learning (optional)** — ResNet18 trained from scratch on labelled image folders, Grad-CAM attention visualization, and a second-stage classical/VQC model trained on learned CNN embeddings.
6. **Deep signal learning (optional)** — bidirectional LSTM trained on grouped ECG/EEG/PPG-like sequence CSVs, with classical/VQC classification on learned sequence embeddings.
7. **Hybrid fusion** — classical and quantum models are evaluated side-by-side; the learned ResNet/LSTM representations can also feed the VQC branch. Fusion scores are experimental and uncalibrated.
8. **Disease knowledge retrieval** — account-scoped TF-IDF retrieval over disease descriptions, symptoms and user-entered reference notes, with optional Gemini grounded-answer generation when GEMINI_API_KEY is configured. Without the key, retrieval still works. The LLM is instructed not to diagnose or prescribe.
9. **Continuous learning** — private disease catalogue, labelled custom dataset training, explicit retraining, saved models and feedback records.
10. **Analytics and validation** — class distribution, score plots, confusion matrix, ROC curves, group leakage checks and an independently adjudicated validation-manifest evaluator.
11. **Persistence/security** — salted scrypt account passwords, account-scoped disease/history/model records, SQLite locally and PostgreSQL when `DATABASE_URL` is configured.

## Run locally (Windows / Anaconda Prompt)

    conda create -n quantum-health python=3.12 -y
    conda activate quantum-health
    git clone -b hybrid-quantum-rebuild https://github.com/247r1a05c2-b/BioVision-AI-2.0.git
    cd BioVision-AI-2.0
    pip install -r requirements.txt
    streamlit run app.py

Open the local URL (normally http://localhost:8501) and create an account. Copy .env.example to .env and set GEMINI_API_KEY only if you want the optional grounded language-model response.

### Enable ResNet18 and LSTM

Deep learning is an optional dependency to keep the hosted lightweight app from exceeding free-tier memory:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Then restart Streamlit and open **Deep Learning Studio**. PyTorch/torchvision CPU training can take several minutes. CUDA users should install a matching PyTorch build from the official PyTorch installation selector.

## Use the application

1. Register and sign in.
2. Add a disease in **Add New Disease** and enter reviewed notes.
3. Load a public dataset or upload a licensed, de-identified labelled CSV/image ZIP.
4. Save reusable CSV or labelled-image ZIP files in **Dataset Library**, then select them from **Preprocessing & Training**. Train tabular models or use **Deep Learning Studio** for optional image/signal models.
5. Inspect training metrics and saved models.
6. Open **Disease Detection** to test images, tabular features or signal recordings.
7. Use **Disease Knowledge RAG** to retrieve matching notes from your own disease catalogue.
8. Review analytics, feedback and held-out evaluation in the corresponding pages.

## Dataset formats

### Tabular clinical CSV
Use numeric feature columns and one binary target column. At least 24 labelled rows and eight rows per class are required. The optional independent test CSV must contain the same feature columns and target labels.

### Image ZIP
Use exactly two class folders, for example:

    dataset.zip
      healthy/image001.jpg
      healthy/image002.jpg
      disease/image101.jpg
      disease/image102.jpg

The lightweight image baseline extracts mean RGB and grayscale texture statistics. The optional ResNet18 branch learns image features and uses Grad-CAM for model attention. At least 10 readable images per class are required for ResNet training; larger, subject-separated datasets are strongly recommended.

### Signal sequence CSV
Long-form format: one row per timestep, with a recording/patient-group ID, a sortable time/timestep column, numeric signal features and one constant binary target per recording. The LSTM splits by recording ID to reduce window-level leakage. At least 20 recordings are required; more are recommended. Do not put the same patient's recordings into both train and test cohorts.

## Public datasets

- Wisconsin Diagnostic Breast Cancer: scikit-learn public dataset.
- Heart Disease: UCI Machine Learning Repository dataset ID 45.
- Diabetes Health Indicators: UCI Machine Learning Repository dataset ID 891.

Public UCI datasets are fetched on demand. If retrieval fails, the app reports the error; it does not silently substitute synthetic data. Only use datasets whose licences and consent permit the intended use.

## Persistence and deployment

Account records, uploaded dataset binaries and saved model artefacts use the same database. The Dataset Library stores the original uploaded CSV/ZIP bytes, SHA-256 checksum and owner metadata. The account tables and saved model artefacts use the same database path. Locally, SQLite is created in `database/platform.db`. On Render, configure a managed PostgreSQL `DATABASE_URL` to persist records across ephemeral instance replacement. Do not rely on the free instance's local filesystem for durable data. The deployed lightweight service does not install PyTorch by default; install the optional dependencies in a suitable host or use local training.

## Quantum and hardware limitations

The PennyLane VQC executes on a classical state-vector simulator. The optional IBM Quantum page sends a separate four-qubit circuit to an available IBM backend when the user supplies a token. This is a hardware execution demonstration, not training the disease classifier on quantum hardware. No quantum advantage is claimed.

## Clinical and safety boundary

This is a student research prototype, not a medical device or clinical decision-support system. Benchmark accuracy does not establish early-detection benefit, clinical validity, generalizability, patient-level calibration or regulatory clearance. Clinical validation requires ethically approved prospective cohorts, representative independent external data, qualified adjudicators, calibration analysis and appropriate regulatory review. Never use this application for emergencies or treatment decisions.
