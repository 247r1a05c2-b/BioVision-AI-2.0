"""Transparent non-ML colour/texture outlier overlay; not disease segmentation."""
import numpy as np
from PIL import Image, ImageFilter

def create_overlay(image, domain='plant'):
    rgb=np.asarray(image.convert('RGB'),dtype=np.float32)
    base=np.asarray(image.convert('RGB').filter(ImageFilter.GaussianBlur(radius=9)),dtype=np.float32)
    delta=np.sqrt(np.mean((rgb-base)**2,axis=2))
    threshold=max(13.0,float(np.percentile(delta,82)))
    mask=delta>=threshold
    from scipy.ndimage import median_filter
    mask=median_filter(mask.astype(np.uint8),size=3).astype(bool)
    overlay=rgb.copy()
    overlay[mask]=overlay[mask]*0.35+np.array([255,35,55],dtype=np.float32)*0.65
    pct=float(mask.mean()*100)
    return Image.fromarray(np.clip(overlay,0,255).astype('uint8')),pct,'Method: local RGB deviation from a Gaussian-smoothed image, percentile threshold, and median denoising. The highlighted fraction is not disease severity or infection percentage.'
