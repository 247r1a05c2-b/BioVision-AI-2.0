# BioVision AI — 30-class training pipeline

This is a training scaffold, not a claim that trained weights already exist.

## Provisional class taxonomy

Class names are starter labels to be confirmed against the exact dataset annotations and a qualified reviewer before use.

- Plant (tomato-focused, 10): healthy, bacterial_spot, early_blight, late_blight, leaf_mold, septoria_leaf_spot, spider_mites, target_spot, tomato_yellow_leaf_curl_virus, tomato_mosaic_virus.
- Human skin (10): acne, atopic_dermatitis, benign_nevus, melanoma, psoriasis, rosacea, seborrheic_keratosis, tinea, vitiligo, healthy_skin.
- Animal (10; dog/cat skin and visible-condition categories): healthy_skin, dermatophytosis, sarcoptic_mange, demodectic_mange, flea_allergy_dermatitis, hot_spot, superficial_pyoderma, papilloma, otitis_externa, conjunctivitis.

These are candidate classes, not a validated universal disease taxonomy. Some conditions cannot be reliably distinguished from photographs alone. Use only datasets whose labels, species, image rights, and licence have been checked. Do not combine incompatible label definitions.

## Dataset folder layout

Create separate folders for each domain, with a patient/animal/plant-source-aware split where possible:

```
data/
  plant/{train,val,test}/<class_name>/*.jpg
  human/{train,val,test}/<class_name>/*.jpg
  animal/{train,val,test}/<class_name>/*.jpg
```

Keep the test split untouched until final evaluation. Avoid near-duplicate images or images from the same patient/animal/plant in multiple splits. Aim for balanced classes; a handful of images per class is not sufficient for reliable performance. Record source, licence, label provenance, and split manifest.

## Install and train

Install the optional training dependencies:

```bash
pip install -r training/requirements-training.txt
python training/train_classifier.py --domain plant --data data --output models --epochs 15
python training/train_classifier.py --domain human --data data --output models --epochs 15
python training/train_classifier.py --domain animal --data data --output models --epochs 15
```

The script trains a ResNet18 from random initialization (no pretrained weights), selects the checkpoint using validation accuracy, and reports held-out test accuracy, macro precision/recall/F1, per-class report, and confusion matrix.

## Interpretation

The output metrics describe only the supplied test set. They are not proof of clinical, veterinary, or agricultural diagnostic accuracy. Do not display a model confidence as accuracy. A softmax score is not calibrated probability. Do not publish a headline accuracy without sample counts, class-wise results, split methodology, and independent review.
