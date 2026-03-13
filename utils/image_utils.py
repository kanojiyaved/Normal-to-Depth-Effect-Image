"""
utils/image_utils.py
--------------------
Image resizing helpers used throughout the pipeline.
"""

import numpy as np
from PIL import Image
import cv2


def resize_for_model(image: Image.Image, max_side: int = 1024) -> Image.Image:
    """
    Resize so the longer edge == max_side, preserving aspect ratio.
    MiDaS also requires dimensions divisible by 32.
    """
    w, h = image.size
    scale = max_side / max(w, h)
    new_w = int(round(w * scale / 32)) * 32
    new_h = int(round(h * scale / 32)) * 32
    return image.resize((new_w, new_h), Image.LANCZOS)


def resize_to_original(
    depth_small: np.ndarray,
    original_image: Image.Image,
) -> np.ndarray:
    """
    Upscale a depth map (H'×W' float32) back to original image dimensions.
    Uses bicubic interpolation for smooth gradients.
    """
    target_w, target_h = original_image.size
    resized = cv2.resize(
        depth_small,
        (target_w, target_h),
        interpolation=cv2.INTER_CUBIC,
    )
    # Re-clamp after interpolation
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def pil_to_numpy_rgb(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.dtype != np.uint8:
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L")
    return Image.fromarray(arr)