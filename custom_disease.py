from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from quantum_engine import QuantumClassifier


def train_uploaded_disease(train_df, target, feature_columns, test_df=None, steps=4):
    """Train a binary tabular disease benchmark from user-provided CSV files."""
    if target not in train_df.columns:
        raise ValueError("The target column is not present in the training CSV.")
    if not feature_columns:
        raise ValueError("Select at least one input feature.")
    if target in feature_columns:
        raise ValueError("The target column cannot also be an input feature.")

    X = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y_raw = train_df[target].astype("string")
    valid = y_raw.notna() & X.notna().any(axis=1)
    X, y_raw = X.loc[valid].reset_index(drop=True), y_raw.loc[valid].astype(str).reset_index(drop=True)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    if len(encoder.classes_) != 2:
        raise ValueError("This version supports two outcome classes (for example Positive/Negative).")
    if len(X) < 20:
        raise ValueError("Please provide at least 20 usable labelled training rows.")

    if test_df is not None:
        missing = [c for c in feature_columns + [target] if c not in test_df.columns]
        if missing:
            raise ValueError("Testing CSV is missing columns: " + ", ".join(missing))
        Xtr, ytr = X, y
        Xte = test_df[feature_columns].apply(pd.to_numeric, errors="coerce")
        yte_raw = test_df[target].astype("string")
        valid_test = yte_raw.notna() & Xte.notna().any(axis=1)
        Xte = Xte.loc[valid_test].reset_index(drop=True)
        yte_raw = yte_raw.loc[valid_test].astype(str).reset_index(drop=True)
        unknown = sorted(set(yte_raw) - set(encoder.classes_))
        if unknown:
            raise ValueError("Testing CSV contains unseen target labels: " + ", ".join(unknown))
        yte = encoder.transform(yte_raw)
        if len(Xte) < 2:
            raise ValueError("Testing CSV needs at least two usable labelled rows.")
        split_label = "User-provided separate test CSV"
    else:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        split_label = "Stratified 75/25 split from training CSV"

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(4, len(feature_columns))))
    ])
    A = prep.fit_transform(Xtr, ytr).astype(float)
    B = prep.transform(Xte).astype(float)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=42),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
    }
    probs, metrics = {}, {}
    for name, model in models.items():
        model.fit(A, ytr)
        p = model.predict_proba(B)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        try:
            auc = roc_auc_score(yte, p)
        except Exception:
            auc = 0.0
        metrics[name] = {
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred, zero_division=0),
            "Recall": recall_score(yte, pred, zero_division=0),
            "F1": f1_score(yte, pred, zero_division=0),
            "ROC-AUC": auc,
        }

    # The quantum simulator is optional: retain classical training if it fails.
    quantum = None
    try:
        q = QuantumClassifier(n_qubits=4, steps=steps)
        q.fit(A, ytr)
        qp = q.predict_proba(B)
        probs["Quantum VQC"] = qp
        probs["Hybrid RF + VQC"] = 0.5 * probs["Random Forest"] + 0.5 * qp
        quantum = q
        for name in ("Quantum VQC", "Hybrid RF + VQC"):
            p = probs[name]
            pred = (p >= 0.5).astype(int)
            try:
                auc = roc_auc_score(yte, p)
            except Exception:
                auc = 0.0
            metrics[name] = {
                "Accuracy": accuracy_score(yte, pred),
                "Precision": precision_score(yte, pred, zero_division=0),
                "Recall": recall_score(yte, pred, zero_division=0),
                "F1": f1_score(yte, pred, zero_division=0),
                "ROC-AUC": auc,
            }
    except Exception as exc:
        quantum_error = str(exc)
    else:
        quantum_error = None

    selected = prep.named_steps["select"].get_support()
    selected_features = list(np.asarray(feature_columns)[selected])
    return {
        "prep": prep, "models": models, "quantum": quantum, "encoder": encoder,
        "features": list(feature_columns), "selected_features": selected_features,
        "metrics": metrics, "probabilities": probs, "ytest": yte,
        "Xtest": Xte, "split_label": split_label, "quantum_error": quantum_error,
        "class_names": list(encoder.classes_),
    }
