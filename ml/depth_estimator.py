"""
ml/depth_estimator.py
---------------------
Wraps MiDaS DPT-Large (or Depth Anything v2) to produce a
normalized float32 depth map from any input image.

Depth values:  0.0 = closest (foreground)
               1.0 = farthest (background)
"""

import numpy as np
import torch
import torch.nn as nn
import cv2
from PIL import Image
from pathlib import Path
from torchvision import transforms as T


# ── Model registry ────────────────────────────────────────────────────────────
MODELS = {
    # model_key : (torch.hub repo,  model_name,  transform_name)
    "midas_small":  ("intel-isl/MiDaS", "MiDaS_small",    "small"),
    "midas_large":  ("intel-isl/MiDaS", "DPT_Large",      "dpt_large"),
    "midas_hybrid": ("intel-isl/MiDaS", "DPT_Hybrid",     "dpt_hybrid"),
}
DEFAULT_MODEL = "midas_large"


class DepthEstimator:
    """
    Loads a MiDaS depth model once and runs inference on images.

    Usage
    -----
    estimator = DepthEstimator(model_key="midas_large")
    depth_map = estimator.predict(pil_image)   # returns H×W float32 ndarray
    """

    def __init__(self, model_key: str = DEFAULT_MODEL, device: str = "auto"):
        self.model_key = model_key
        self.device = self._resolve_device(device)
        self.model, self.transform = self._load_model(model_key)

    # ── public ────────────────────────────────────────────────────────────────

    def predict(self, image: Image.Image) -> np.ndarray:
        """
        Run depth estimation on a PIL image.

        Returns
        -------
        depth : np.ndarray  shape (H, W), dtype float32
            Values in [0.0, 1.0].  0 = nearest, 1 = farthest.
        """
        # Use standard torchvision transforms - pass PIL image directly
        original_size = image.size[::-1]  # (H, W)
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            raw = self.model(input_tensor)
            
            # Handle different output shapes from MiDaS models
            # DPT models output shape [B, 1, H, W] or [B, H*W] or [B, H, W]
            if raw.ndim == 3:
                # Handle [B, H*W] -> [B, 1, H, W] or [B, 1, H, W]
                if raw.shape[1] == 1:
                    raw = raw  # Already [B, 1, H, W]
                else:
                    # Reshape [B, H*W] to [B, 1, H, W]
                    h = w = int(raw.shape[1] ** 0.5)
                    if h * w == raw.shape[1]:
                        raw = raw.view(1, 1, h, w)
                    else:
                        # Fallback: interpolate to get proper shape
                        raw = raw.unsqueeze(1)
            elif raw.ndim == 2:
                # Handle [B, H*W] -> [B, 1, H, W]
                h = w = int(raw.shape[1] ** 0.5)
                if h * w == raw.shape[1]:
                    raw = raw.view(1, 1, h, w)
                else:
                    raw = raw.unsqueeze(1).unsqueeze(0)
            elif raw.ndim == 1:
                # Handle single channel output - reshape to 2D
                h = w = int(raw.shape[0] ** 0.5)
                if h * w == raw.shape[0]:
                    raw = raw.view(h, w)
                else:
                    # Cannot determine shape, use linear interpolation fallback
                    raw = raw.unsqueeze(0).unsqueeze(0)
            
            # Now interpolate to original image size
            raw = torch.nn.functional.interpolate(
                raw,
                size=original_size,  # (H, W)
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth = raw.cpu().numpy().astype(np.float32)

        # MiDaS outputs INVERSE depth (closer = higher value), so flip it.
        depth = self._normalize(depth)          # 0…1
        depth = 1.0 - depth                     # invert: 0=near, 1=far

        return depth

    def predict_and_save(
        self,
        image: Image.Image,
        out_path: str | Path,
        colorize: bool = True,
    ) -> np.ndarray:
        """Predict depth and optionally save a visualization."""
        depth = self.predict(image)
        out_path = Path(out_path)

        if colorize:
            vis = self._colorize(depth)
            Image.fromarray(vis).save(out_path)
        else:
            # Save as 16-bit grayscale for precision
            gray16 = (depth * 65535).astype(np.uint16)
            cv2.imwrite(str(out_path), gray16)

        return depth

    # ── private ───────────────────────────────────────────────────────────────

    def _load_model(self, model_key: str):
        repo, name, transform_name = MODELS[model_key]
        print(f"[DepthEstimator] Loading '{name}' from {repo} …")

        model = torch.hub.load(repo, name, pretrained=True)
        model.to(self.device).eval()

        # Define transforms manually as the hub transforms are deprecated
        # MiDaS expects specific preprocessing
        if transform_name == "small":
            transform = T.Compose([
                T.Resize((256, 256)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:  # dpt_large or dpt_hybrid
            transform = T.Compose([
                T.Resize((384, 384)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        print(f"[DepthEstimator] Model ready on {self.device}")
        return model, transform

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-6:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    @staticmethod
    def _colorize(depth: np.ndarray) -> np.ndarray:
        """Turbo colormap visualization (blue=near, red=far)."""
        d8 = (depth * 255).astype(np.uint8)
        colored = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)