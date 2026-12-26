# Dataset governance and provenance

BioVision keeps dataset provenance separate from model claims. The registry in `data/reference_catalog.json` records candidate sources, intended label type, licence status and import status.

## Current source audit

- **PlantVillage**: candidate plant image-classification dataset. The Hugging Face dataset card identifies CC BY-SA 3.0 and 54,306 images across 14 crop species and 26 diseases. It supplies image-level labels, not lesion masks. Its controlled-image distribution does not establish field performance. Preserve attribution and share-alike obligations if used.
- **PlantSeg**: candidate in-the-wild plant segmentation collection with pixel masks. Mirrors expose inconsistent licence metadata; the exact Zenodo version and permitted use must be checked before importing or creating derivatives. It is deliberately marked `license_review_required`.
- **ISIC Archive**: specialist human dermoscopy resource. Per-image terms, privacy/ethics and task suitability must be checked; it is not a general human disease dataset.
- **Oxford-IIIT Pet**: animal foreground segmentation, not disease diagnosis labels. It cannot be used to claim animal disease performance.

No images are copied into this repository. The app must display the source, version, licence, label type and split for any imported reference.

## Admission requirements

1. Record canonical URL/DOI, version, download date, licence text and SHA-256 manifest.
2. Keep subject/patient/animal/plant grouping identifiers to prevent leakage across splits.
3. Preserve original annotations and reviewer provenance; do not infer labels from Gemini output.
4. Human and veterinary datasets require privacy, ethics and domain-expert approval before use.
5. Do not expose reference images in a public gallery unless redistribution rights are explicit.

## What is not yet present

There is no complete, audited, balanced reference-image corpus covering all three domains. In particular, the available candidate sources do not provide a single comparable disease dataset across human, animal and plant tasks. The application must not imply otherwise.
