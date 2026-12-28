# Dataset notes

The application retrieves public benchmark datasets at runtime:
- Diabetes: UCI Machine Learning Repository dataset ID 891 (when available).
- Heart Disease: UCI Machine Learning Repository dataset ID 45.
- Breast Cancer: Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn.

If a UCI request fails, the app clearly labels the generated synthetic fallback. Synthetic data is for interface and pipeline demonstrations only; it must never be presented as real patient evidence. No patient-identifiable records should be committed to this repository.
