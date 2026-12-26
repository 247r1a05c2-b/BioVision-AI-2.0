# Independent benchmark protocol

The benchmark runner accepts only adjudicated, independently labelled held-out test rows. Required fields: `image_id, group_id, domain, split, true_label, predicted_label, reviewer_id, adjudicated, source_id`.

## Split design
- Split by patient, animal, plant, leaf, farm, camera session or other acquisition group—not by individual image.
- Keep a locked test split untouched during model development.
- Include external-site / external-camera data where legally and ethically available.
- Stratify reporting by domain, species, class, lighting, device and image-quality band.
- Document exclusions, missing labels and class imbalance.

## Review
- Use qualified human/animal/plant domain reviewers appropriate to the task.
- For high-impact human or veterinary tasks, use independent double review and adjudication.
- Keep reviewer identifiers pseudonymous and retain the source/annotation provenance.
- Predictions must be generated before test labels are revealed to model developers.

## Metrics
The script reports accuracy, macro precision, macro recall, macro F1, confusion matrix and per-class support. For segmentation, report Dice and IoU against pixel masks separately; classification metrics do not validate segmentation.

## Current status
No independent test manifest is bundled. Therefore BioVision reports no disease-model accuracy, precision, recall or F1 until a genuine benchmark file is supplied and evaluated. Manual review entries in the application are useful feedback, not a substitute for an independent test set.
