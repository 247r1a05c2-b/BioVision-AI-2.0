# BioVision AI — 30-class training pipeline

This is a training pipeline scaffold. No trained weights or benchmark results are bundled.

## Provisional class taxonomy (10 per domain)

- Plant, tomato-focused: healthy, bacterial_spot, early_blight, late_blight, leaf_mold, septoria_leaf_spot, spider_mites, target_spot, tomato_yellow_leaf_curl_virus, tomato_mosaic_virus.
- Human skin: acne, atopic_dermatitis, benign_nevus, melanoma, psoriasis, rosacea, seborrheic_keratosis, tinea, vitiligo, healthy_skin.
- Animal (dog/cat visible-condition categories): healthy_skin, dermatophytosis, sarcoptic_mange, demodectic_mange, flea_allergy_dermatitis, hot_spot, superficial_pyoderma, papilloma, otitis_externa, conjunctivitis.

These are provisional candidate labels, not a validated universal taxonomy. Confirm labels against each dataset and a qualified reviewer. A photograph cannot reliably distinguish many medical or veterinary conditions.

## Folder layout

```
data/<domain>/{train,val,test}/<class_name>/*.(jpg|jpeg|png|webp)
```

Keep test data untouched. Split by patient/animal/plant source where possible; remove duplicates and near-duplicates across splits. Record dataset source, licence, label provenance and split manifest. A few images per class are only a smoke test, not enough for dependable results.

## Prepare the plant dataset automatically\n\nThe repository includes a downloader/exporter for the 10 tomato categories in PlantVillage. It uses the upstream train/test split; validation is carved out of upstream train, and upstream test remains untouched. First install the optional dependencies, then run:\n\n\\`\\`\\`bat\npip install -r training/requirements-training.txt\npython training/prepare_plantvillage.py --output data/plant\n\\`\\`\\`\n\nThe first download is large (PlantVillage contains over 54,000 images across 38 classes); the script exports only the 10 tomato classes. Check the exported folders and counts before training.\n\n## Install and train (Windows / Anaconda Prompt)

```bat
pip install -r training/requirements-training.txt
python training/train_classifier.py --domain plant --data data --output models --epochs 15
python training/train_classifier.py --domain human --data data --output models --epochs 15
python training/train_classifier.py --domain animal --data data --output models --epochs 15
```

Trains ResNet18 from random initialization (no pretrained weights), selects by validation accuracy and writes held-out test accuracy, macro precision/recall/F1, per-class report and confusion matrix. Run each domain independently.

Metrics describe only the supplied test set. They are not proof of clinical, veterinary or agricultural diagnostic accuracy. A softmax score is not calibrated probability. Never publish an accuracy headline without sample counts, per-class metrics, split method and independent review.
