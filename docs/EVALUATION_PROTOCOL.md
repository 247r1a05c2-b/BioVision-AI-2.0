# BioVision AI 2.0 — Evaluation Protocol

## Metrics and what they mean

- Accuracy = correct predictions / all evaluated predictions.
- Precision = TP / (TP + FP): how often a predicted class is correct.
- Recall = TP / (TP + FN): how many actual examples of a class are found.
- F1 = 2 × precision × recall / (precision + recall).
- Macro averages give each class equal weight.

## Current application behaviour

The Evaluation Lab computes accuracy, macro precision, macro recall, macro F1, a confusion matrix, and per-class scores from manually entered reviewer labels. It needs at least two reviewed records to display metrics. This is a small agreement check only; it is not a representative benchmark or clinical/agricultural validation.

## Minimum defensible evaluation before claiming model performance

1. Define the task and label taxonomy separately for plants, humans, and animals.
2. Obtain a legally usable, expert-labelled dataset with source, class, subject, and image provenance.
3. Deduplicate near-identical images and split by subject/source, not randomly by individual image, to reduce leakage.
4. Keep a held-out test set untouched during development.
5. Report class counts, class-wise precision/recall/F1, macro and weighted scores, confusion matrix, and confidence intervals.
6. Include a no-finding / out-of-domain class and measure abstention behaviour.
7. Have qualified domain experts adjudicate labels and review failure cases.
8. Report results separately for each domain. Do not combine unlike medical, veterinary, and plant tasks into one headline accuracy.

## Score terminology

- LLM confidence: do not show as a probability unless calibrated and validated.
- pHash similarity: visual resemblance between two supplied images only.
- RAG match: retrieved text relevance, not diagnostic correctness.
- Infected-region percentage: unavailable until a validated segmentation model and labelled masks exist.
