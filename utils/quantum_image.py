from __future__ import annotations
"""Image-to-feature bridge for the hybrid quantum disease research pipeline.

This is a transparent handcrafted-feature baseline, not a pretrained medical image
classifier. Train it only with a labelled, licensed, subject-separated image dataset.
"""
import io
import zipfile
from pathlib import PurePosixPath
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from utils.hybrid_quantum import train_models

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FEATURE_NAMES = ["red_mean", "green_mean", "blue_mean", "texture_std"]

def extract_image_features(image: Image.Image) -> dict:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((256, 256))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    # Stable, explainable four-dimensional colour/texture representation.
    gray = 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2]
    return {
        "red_mean": float(arr[:,:,0].mean()),
        "green_mean": float(arr[:,:,1].mean()),
        "blue_mean": float(arr[:,:,2].mean()),
        "texture_std": float(gray.std()),
    }

def train_from_image_zip(uploaded_zip, steps=4, max_images=1000):
    raw = uploaded_zip.getvalue() if hasattr(uploaded_zip, "getvalue") else uploaded_zip.read()
    if len(raw) > 200 * 1024 * 1024:
        raise ValueError("Image ZIP exceeds the 200 MB upload limit.")
    rows, labels = [], []
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("Upload a valid ZIP file.") from exc
    with archive:
        members = [m for m in archive.infolist() if not m.is_dir() and PurePosixPath(m.filename).suffix.lower() in IMAGE_EXTENSIONS]
        if len(members) > max_images:
            raise ValueError(f"ZIP contains {len(members)} images; maximum is {max_images}.")
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe path detected in ZIP.")
            parts = [p for p in path.parts if p not in ("", ".")]
            if len(parts) < 2:
                continue
            label = parts[-2]
            if member.file_size > 15 * 1024 * 1024:
                continue
            try:
                with archive.open(member) as fh, Image.open(fh) as im:
                    image = ImageOps.exif_transpose(im).convert("RGB")
                    if image.width * image.height > 30_000_000:
                        continue
                    rows.append(extract_image_features(image))
                    labels.append(label[:80])
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                continue
    if len(rows) < 24:
        raise ValueError("Need at least 24 readable images in two labelled class folders.")
    counts = pd.Series(labels).value_counts()
    if len(counts) != 2:
        raise ValueError(f"Exactly two class folders are required; found {len(counts)}: {list(counts.index)}")
    if counts.min() < 8:
        raise ValueError("Each class needs at least eight readable images.")
    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(labels, name="label")
    bundle = train_models(X, y, steps=steps)
    bundle["source"] = "User-provided labelled image ZIP · handcrafted RGB/texture features"
    bundle["dataset_name"] = "Image dataset: " + " vs ".join(sorted(counts.index))
    bundle["image_class_counts"] = counts.to_dict()
    bundle["image_feature_method"] = "RGB channel means + grayscale texture standard deviation"
    return bundle

def predict_image(bundle, image: Image.Image):
    row = pd.DataFrame([extract_image_features(image)], columns=bundle["features"])
    transformed = bundle["preprocessor"].transform(row).astype(float)
    result = {}
    for name, model in bundle["models"].items():
        result[name] = float(model.predict_proba(transformed)[0, 1])
    if bundle.get("quantum_model") is not None:
        qinput = np.pad(transformed, ((0,0),(0,max(0,4-transformed.shape[1]))))[:,:4]
        qscore = float(bundle["quantum_model"].predict_proba(qinput)[0])
        result["Quantum VQC"] = qscore
        if "Random Forest" in result:
            result["Hybrid RF + VQC"] = .5 * (result["Random Forest"] + qscore)
    return {"scores": result, "classes": bundle["classes"], "features": extract_image_features(image)}
