from __future__ import annotations
"""Independent, adjudicated benchmark evaluation; metrics do not themselves prove clinical validity."""
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

REQUIRED = ["image_id","group_id","domain","split","true_label","predicted_label","reviewer_id","adjudicated","source_id"]

def evaluate_manifest(uploaded_file):
    frame = pd.read_csv(uploaded_file)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Manifest is missing required columns: " + ", ".join(missing))
    frame = frame.copy()
    frame["split"] = frame["split"].astype(str).str.lower().str.strip()
    frame["adjudicated"] = frame["adjudicated"].astype(str).str.lower().isin(["true","1","yes","y"])
    if not frame["split"].isin(["train","validation","test"]).all():
        raise ValueError("split must contain only train, validation or test.")
    group_splits = frame.groupby("group_id")["split"].nunique()
    leaked = group_splits[group_splits > 1]
    if len(leaked):
        raise ValueError(f"Data leakage: {len(leaked)} group_id values occur in multiple splits.")
    test = frame[(frame["split"] == "test") & frame["adjudicated"]].copy()
    if len(test) < 20:
        raise ValueError("At least 20 independently adjudicated held-out test rows are required for this research report.")
    if test["reviewer_id"].isna().any() or test["source_id"].isna().any():
        raise ValueError("Every test row must identify a reviewer and source.")
    y_true = test["true_label"].astype(str)
    y_pred = test["predicted_label"].astype(str)
    labels = sorted(set(y_true) | set(y_pred))
    if len(set(y_true)) < 2:
        raise ValueError("The held-out test set must contain at least two true classes.")
    precision, recall, f1, support = precision_recall_fscore_support(y_true,y_pred,labels=labels,average=None,zero_division=0)
    report = {
        "n_test": int(len(test)),
        "n_groups": int(test["group_id"].nunique()),
        "n_domains": int(test["domain"].nunique()),
        "accuracy": float(accuracy_score(y_true,y_pred)),
        "macro_precision": float(precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)[1]),
        "macro_f1": float(precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)[2]),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true,y_pred,labels=labels).tolist(),
        "per_class": {label: {"precision":float(p),"recall":float(r),"f1":float(f),"support":int(s)} for label,p,r,f,s in zip(labels,precision,recall,support)},
        "subgroups": {},
        "protocol_warning": "A valid independent benchmark is necessary but not sufficient for clinical validation. Qualified reviewers, ethics/privacy approval, representative external cohorts, calibration, prospective evaluation and regulatory review may still be required."
    }
    for key in ("domain",):
        for value, group in test.groupby(key):
            if group["true_label"].nunique() >= 2:
                report["subgroups"][str(value)] = {
                    "n": int(len(group)),
                    "accuracy": float(accuracy_score(group["true_label"].astype(str),group["predicted_label"].astype(str))),
                    "macro_f1": float(precision_recall_fscore_support(group["true_label"].astype(str),group["predicted_label"].astype(str),average="macro",zero_division=0)[2])
                }
    return report, test
