"""
ml/layer_segmenter.py
---------------------
Takes a float32 depth map (0=near, 1=far) and the original image,
then produces N RGBA layers — each layer contains only the pixels
that belong to that depth band, with soft feathered alpha edges.

Layer 0  →  farthest  (background / sky)
Layer N-1 → nearest   (foreground)

This layering is what the Web UI animates with gyroscope parallax.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from dataclasses import dataclass, field


@dataclass
class LayerConfig:
    n_layers:       int   = 5      # number of depth slices
    feather_sigma:  float = 18.0   # gaussian blur radius for soft alpha edges
    inpaint_radius: int   = 12     # pixel radius for background fill inpainting
    # parallax speed multipliers per layer (index 0 = far, index N-1 = near)
    # These are written to metadata.json and used by the Web UI
    speed_multipliers: list = field(default_factory=lambda: [0.2, 0.5, 0.9, 1.4, 2.0])


class LayerSegmenter:
    """
    Splits an image into N RGBA parallax layers using a depth map.

    Usage
    -----
    seg = LayerSegmenter(LayerConfig(n_layers=5))
    layers = seg.segment(pil_image, depth_map)
    # layers → list of PIL RGBA images, index 0 = far background
    """

    def __init__(self, config: LayerConfig | None = None):
        self.cfg = config or LayerConfig()
        # Ensure speed_multipliers matches n_layers
        if len(self.cfg.speed_multipliers) != self.cfg.n_layers:
            self.cfg.speed_multipliers = list(
                np.linspace(0.2, 2.2, self.cfg.n_layers)
            )

    # ── public ────────────────────────────────────────────────────────────────

    def segment(
        self,
        image: Image.Image,
        depth: np.ndarray,
    ) -> list[Image.Image]:
        """
        Parameters
        ----------
        image : PIL.Image  (RGB or RGBA)
        depth : np.ndarray  H×W float32,  0=near 1=far

        Returns
        -------
        layers : list[PIL.Image RGBA]  length == cfg.n_layers
            Index 0 = farthest layer, index N-1 = nearest layer.
        """
        img_rgba = np.array(image.convert("RGBA")).astype(np.float32)
        H, W    = depth.shape

        # Smooth depth to reduce noise before thresholding
        smooth_depth = gaussian_filter(depth, sigma=2.0)

        # Compute depth bin edges (equal-width slices 0→1)
        edges = np.linspace(0.0, 1.0, self.cfg.n_layers + 1)

        layers = []
        for i in range(self.cfg.n_layers):
            lo, hi = edges[i], edges[i + 1]
            alpha  = self._soft_alpha(smooth_depth, lo, hi)
            layer  = self._apply_alpha(img_rgba, alpha)
            layers.append(Image.fromarray(layer.astype(np.uint8), mode="RGBA"))

        return layers  # index 0 = far, index N-1 = near

    def build_metadata(self, image: Image.Image) -> dict:
        """Returns the JSON metadata the Web UI needs to animate layers."""
        n = self.cfg.n_layers
        return {
            "n_layers":          n,
            "image_width":       image.width,
            "image_height":      image.height,
            "speed_multipliers": self.cfg.speed_multipliers,
            "layer_files":       [f"layer_{i:02d}.png" for i in range(n)],
            # layer 0 = background (farthest), layer N-1 = foreground (nearest)
            "layer_order":       "0=far, N-1=near",
        }

    # ── private ───────────────────────────────────────────────────────────────

    def _soft_alpha(
        self,
        depth:    np.ndarray,
        lo:       float,
        hi:       float,
    ) -> np.ndarray:
        """
        Build a soft alpha mask for pixels in depth range [lo, hi].
        Uses gaussian feathering so layer edges blend naturally.
        """
        # Hard membership mask
        mask = ((depth >= lo) & (depth < hi)).astype(np.float32)

        # Soft feather with gaussian blur
        alpha = gaussian_filter(mask, sigma=self.cfg.feather_sigma)

        # Re-normalize so layer centers stay opaque
        if alpha.max() > 0:
            alpha = alpha / alpha.max()

        return (alpha * 255).astype(np.float32)

    @staticmethod
    def _apply_alpha(img_rgba: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Merge computed alpha into image RGBA array."""
        result        = img_rgba.copy()
        result[:, :, 3] = alpha
        return result