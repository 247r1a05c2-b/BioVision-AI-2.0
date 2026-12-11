"""Evaluation metrics from independently human-reviewed labels only."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import io

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "database" / "reviewed_labels.jsonl"
VALID_DOMAINS = {"plant", "human", "animal"}


def add_review(domain, truth, prediction):
    domain = str(domain).strip().lower()
    truth = str(truth).strip()
    prediction = str(prediction).strip()
    if domain not in VALID_DOMAINS:
        raise ValueError("Choose plant, human, or animal domain.")
    if not truth or not prediction:
        raise ValueError("Both reviewed label and model output are required.")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "domain": domain,
        "truth": truth[:200],
        "prediction": prediction[:200],
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_reviews():
    if not PATH.exists():
        return []
    rows = []
    for line in PATH.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            if (
                item.get("truth")
                and item.get("prediction")
                and item.get("domain") in VALID_DOMAINS
            ):
                rows.append(item)
        except (json.JSONDecodeError, TypeError):
            continue
    return rows


def _metric_block(rows):
    truth = [str(row["truth"]).strip().casefold() for row in rows]
    prediction = [str(row["prediction"]).strip().casefold() for row in rows]
    labels = sorted(set(truth) | set(prediction))
    matrix = [[0 for _ in labels] for _ in labels]
    for actual, predicted in zip(truth, prediction):
        matrix[labels.index(actual)][labels.index(predicted)] += 1

    class_metrics = {}
    precisions, recalls, f1_scores = [], [], []
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(labels)) if row != index)
        false_negative = sum(matrix[index][col] for col in range(len(labels)) if col != index)
        support = sum(matrix[index])
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    correct = sum(matrix[index][index] for index in range(len(labels)))
    count = len(truth)
    return {
        "sample_count": count,
        "accuracy": correct / count if count else 0.0,
        "precision_macro": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall_macro": sum(recalls) / len(recalls) if recalls else 0.0,
        "f1_macro": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": class_metrics,
    }


def calculate_metrics(rows):
    valid = [
        row for row in rows
        if row.get("truth") and row.get("prediction")
        and row.get("domain", "unknown") in VALID_DOMAINS | {"unknown"}
    ]
    if len(valid) < 2:
        return None

    aggregate_rows = [
        {
            "truth": f"{row.get('domain', 'unknown')}::{str(row['truth']).strip()}",
            "prediction": f"{row.get('domain', 'unknown')}::{str(row['prediction']).strip()}",
        }
        for row in valid
    ]
    overall = _metric_block(aggregate_rows)
    by_domain = {}
    for domain in sorted({row.get("domain", "unknown") for row in valid}):
        subset = [row for row in valid if row.get("domain", "unknown") == domain]
        if len(subset) >= 2:
            by_domain[domain] = _metric_block(subset)
    overall["by_domain"] = by_domain
    overall["interpretation"] = (
        "Agreement with the small manually reviewed set only; not clinical accuracy or diagnostic validation."
    )
    return overall


def export_reviews():
    output = io.StringIO()
    fields = ["domain", "truth", "prediction", "reviewed_at"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(load_reviews())
    return output.getvalue()
