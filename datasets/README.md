# Research datasets

This repository stores dataset instructions and preparation code, not large raw datasets.

## Why raw datasets are external

Keep large image archives and ECG CSV files outside Git history. This keeps clones and deployments manageable and avoids GitHub's browser upload limit. Do not commit private, licensed, or personally identifiable data.

## Dataset sources

### Chest X-ray Pneumonia
- Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Classes for the initial binary experiment: `NORMAL` and `PNEUMONIA`.
- Expected extracted structure:

```text
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

Keep the official train/validation/test split where available. Do not mix images across splits. The app's image uploader currently accepts a ZIP archive up to 250 MB; larger collections should be staged in external storage or trained locally.

### ECG Heartbeat Categorization
- Source: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
- Keep the original training and testing CSV files unchanged.
- Inspect column names, labels, and sample counts before preprocessing.
- The current sequence-model workflow expects a recording/group identifier, a time-step column, numeric signal features, and a target label. The Kaggle heartbeat CSV may not provide a recording identifier or explicit time column, so it must not be uploaded to the LSTM workflow unchanged. Create and document a validated conversion step first.

## Suggested local layout

```text
datasets/
  README.md
  raw/
    chest_xray/
    ecg/
  processed/
    chest_xray/
    ecg/
```

The `raw/` and `processed/` data directories are intentionally not tracked by Git. Add only small, non-sensitive metadata, data dictionaries, and reproducible preparation scripts to this repository.

## Reproducibility checklist

For each dataset version, record:
- Original source URL and access date
- Dataset license/terms
- Downloaded archive name and SHA-256 checksum
- Class counts and split counts
- Any filtering, resizing, resampling, or label mapping
- Random seed and preprocessing script version

Never describe results from these public benchmark datasets as clinical validation or as evidence of quantum advantage.