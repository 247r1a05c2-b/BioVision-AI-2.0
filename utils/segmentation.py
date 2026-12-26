"""Disease-region segmentation inference.

A model is used only when a project-trained TorchScript checkpoint exists. The old
colour-deviation heuristic is intentionally not relabelled as a segmentation model.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "lesion_segmenter.pt"

def segment_region(image: Image.Image, domain: str):
    checkpoint = Path(os.getenv("BIOVISION_SEGMENTATION_MODEL", str(DEFAULT_CHECKPOINT)))
    if not checkpoint.is_file():
        return None, None, "No validated segmentation checkpoint is installed. Region percentage is unavailable; the experimental colour heuristic is not used as a substitute."
    try:
        import torch
        model = torch.jit.load(str(checkpoint), map_location="cpu")
        model.eval()
        rgb = image.convert("RGB").resize((512,512))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2,0,1)).unsqueeze(0)
        with torch.inference_mode():
            output = model(tensor)
        if isinstance(output, (tuple,list)): output = output[0]
        if output.ndim == 4: output = output[0]
        if output.shape[0] > 1:
            mask = output.argmax(0).cpu().numpy().astype(np.uint8)
        else:
            mask = (torch.sigmoid(output[0,0]) >= 0.5).cpu().numpy().astype(np.uint8)
        mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)
        mask = np.asarray(mask_img) > 0
        overlay = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        overlay[mask] = overlay[mask] * 0.42 + np.array([255, 50, 65], dtype=np.float32) * 0.58
        pct = float(mask.mean() * 100)
        return Image.fromarray(np.clip(overlay,0,255).astype(np.uint8)), pct, "Model output from the installed TorchScript checkpoint. Validity depends on the checkpoint's documented domain, labels, test set and validation report."
    except Exception as exc:
        return None, None, "Segmentation model could not run: " + str(exc)[:240]
