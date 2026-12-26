"""Perceptual image similarity against user-supplied reference images.

This is a lightweight pHash comparison, not a disease classifier or semantic
medical-image matcher. Scores indicate visual resemblance only.
"""
from __future__ import annotations

from PIL import Image, ImageOps
import numpy as np
from scipy.fft import dctn


def perceptual_hash(image: Image.Image) -> int:
    """Return a 64-bit perceptual hash for a PIL image."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")
    gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    transformed = dctn(pixels, type=2, norm="ortho")[:8, :8]
    values = transformed.flatten()
    median = float(np.median(values[1:]))
    bits = values > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bool(bit))
    return result


def compare_images(uploaded: Image.Image, reference: Image.Image) -> dict:
    """Compare two images with 64-bit pHash and return an interpretable score."""
    first = perceptual_hash(uploaded)
    second = perceptual_hash(reference)
    distance = (first ^ second).bit_count()
    similarity = max(0.0, 1.0 - distance / 64.0) * 100.0
    return {
        "similarity_percent": round(similarity, 1),
        "hamming_distance": distance,
        "method": "64-bit perceptual hash (pHash)",
        "interpretation": "Visual resemblance only; not evidence that the images show the same disease or condition.",
    }
