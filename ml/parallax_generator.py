"""
ml/parallax_generator.py
------------------------
Top-level pipeline: image → depth → layers → ZIP output.

This is the single entry point you call from the API or CLI.
"""

import io
import json
import uuid
import zipfile
from pathlib import Path
from PIL import Image

from ml.depth_estimator import DepthEstimator, DEFAULT_MODEL
from ml.layer_segmenter  import LayerSegmenter, LayerConfig
from utils.image_utils   import resize_for_model, resize_to_original
from utils.export_utils  import build_zip


class ParallaxGenerator:
    """
    Full pipeline: image → depth map → RGBA layers → ZIP download.

    Usage
    -----
    gen    = ParallaxGenerator()
    result = gen.process(pil_image)

    result = {
        "job_id":     "abc123",
        "zip_bytes":  b"...",           # ready to send as HTTP response
        "zip_path":   Path("outputs/abc123.zip"),
        "depth_vis":  PIL.Image,        # depth map visualization
        "n_layers":   5,
        "metadata":   { … },
    }
    """

    def __init__(
        self,
        model_key:    str        = DEFAULT_MODEL,
        n_layers:     int        = 5,
        max_side:     int        = 1024,   # resize long edge before inference
        output_dir:   str | Path = "outputs",
        device:       str        = "auto",
    ):
        self.max_side   = max_side
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("[ParallaxGenerator] Initializing models …")
        self.estimator = DepthEstimator(model_key=model_key, device=device)
        self.segmenter = LayerSegmenter(LayerConfig(n_layers=n_layers))
        print("[ParallaxGenerator] Ready.")

    # ── public ────────────────────────────────────────────────────────────────

    def process(self, image: Image.Image) -> dict:
        """
        Run the full pipeline on a single PIL image.

        Returns a result dict (see class docstring).
        """
        job_id = uuid.uuid4().hex[:12]
        print(f"[ParallaxGenerator] Job {job_id} started")

        # 1. Resize for model (keeps aspect ratio)
        img_model = resize_for_model(image, self.max_side)

        # 2. Depth estimation
        print("[ParallaxGenerator]  ↳ Running depth estimation …")
        depth_small = self.estimator.predict(img_model)

        # 3. Scale depth map back to original image resolution
        depth = resize_to_original(depth_small, image)

        # 4. Layer segmentation
        print("[ParallaxGenerator]  ↳ Segmenting layers …")
        layers   = self.segmenter.segment(image, depth)
        metadata = self.segmenter.build_metadata(image)
        metadata["job_id"] = job_id

        # 5. Depth visualization (turbo colormap)
        depth_vis = self.estimator._colorize(depth)
        from PIL import Image as PILImage
        depth_pil = PILImage.fromarray(depth_vis)

        # 6. Package into ZIP
        print("[ParallaxGenerator]  ↳ Packaging ZIP …")
        zip_path  = self.output_dir / f"{job_id}.zip"
        zip_bytes = build_zip(layers, metadata, depth_pil, zip_path)

        print(f"[ParallaxGenerator] Job {job_id} done → {zip_path}")
        return {
            "job_id":    job_id,
            "zip_bytes": zip_bytes,
            "zip_path":  zip_path,
            "depth_vis": depth_pil,
            "layers":    layers,
            "n_layers":  metadata["n_layers"],
            "metadata":  metadata,
        }

    def process_path(self, image_path: str | Path) -> dict:
        """Convenience wrapper — load from file path."""
        img = Image.open(image_path).convert("RGB")
        return self.process(img)