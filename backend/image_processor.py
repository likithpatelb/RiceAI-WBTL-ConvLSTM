import os
import sys
import numpy as np
import io
import tifffile
from PIL import Image

def process_single_band_file(contents: bytes, filename: str) -> np.ndarray:
    """
    Reads a single uploaded band file (.tif, .png, .jpg, .npy) and resizes it to (32, 32)
    """
    filename_lower = filename.lower()
    if filename_lower.endswith(".npy"):
        arr = np.load(io.BytesIO(contents)).astype(np.float32)
    elif filename_lower.endswith((".tif", ".tiff")):
        try:
            arr = tifffile.imread(io.BytesIO(contents)).astype(np.float32)
        except Exception:
            pil_img = Image.open(io.BytesIO(contents))
            arr = np.array(pil_img).astype(np.float32)
    else:
        try:
            pil_img = Image.open(io.BytesIO(contents)).convert("L")
            arr = np.array(pil_img).astype(np.float32) / 255.0
        except Exception:
            arr = tifffile.imread(io.BytesIO(contents)).astype(np.float32)
            
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    
    # If 3D, take first channel
    if len(arr.shape) > 2:
        arr = arr[:, :, 0]
        
    # Resize to 32x32
    pil_c = Image.fromarray(arr)
    pil_c_resized = pil_c.resize((32, 32), Image.Resampling.BILINEAR)
    return np.array(pil_c_resized, dtype=np.float32)
