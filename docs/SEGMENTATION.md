# Disease-region segmentation

The prior RGB local-deviation heuristic is not a segmentation model and is no longer presented as one in the analysis result. BioVision now looks for a TorchScript model at `models/lesion_segmenter.pt` (or the path in `BIOVISION_SEGMENTATION_MODEL`).

The checkpoint must accept a float RGB tensor shaped `[1,3,512,512]` in the range 0–1 and return either one binary logit mask or multi-class logits. The output is resized to the source image dimensions for display.

**Important:** no trained checkpoint is included. The UI therefore reports segmentation as unavailable rather than drawing an unvalidated overlay. A real checkpoint must be trained or obtained under a compatible licence using domain-specific pixel masks, then evaluated on held-out annotated images. Report Dice, IoU, sensitivity and specificity per domain/species/device. A plant mask cannot be assumed to work for skin or animal lesions.
