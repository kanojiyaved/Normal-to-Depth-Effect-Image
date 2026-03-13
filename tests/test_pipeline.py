"""
tests/test_pipeline.py
-----------------------
Quick end-to-end smoke test — runs without a real GPU.
Uses a small synthetic image so no model download is needed for CI.

Run:
    python -m pytest tests/test_pipeline.py -v
    # or just:
    python tests/test_pipeline.py
"""

import sys
import numpy as np
from pathlib import Path
from PIL import Image

# Make sure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.layer_segmenter  import LayerSegmenter, LayerConfig
from utils.image_utils   import resize_for_model, resize_to_original
from utils.export_utils  import build_zip


def make_synthetic_image(w=256, h=192) -> Image.Image:
    """Create a gradient RGB test image."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)   # R gradient
    arr[:, :, 2] = np.linspace(255, 0, h, dtype=np.uint8).reshape(h, 1)  # B gradient
    return Image.fromarray(arr)


def make_synthetic_depth(w=256, h=192) -> np.ndarray:
    """Create a simple distance-gradient depth map."""
    xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    depth  = (xx * 0.5 + yy * 0.5).astype(np.float32)
    return depth


def test_resize_helpers():
    img = make_synthetic_image()
    resized = resize_for_model(img, max_side=128)
    assert resized.width <= 128 and resized.height <= 128
    assert resized.width  % 32 == 0
    assert resized.height % 32 == 0
    print("✓ resize_for_model")

    depth  = make_synthetic_depth(resized.width, resized.height)
    depth2 = resize_to_original(depth, img)
    assert depth2.shape == (img.height, img.width)
    print("✓ resize_to_original")


def test_layer_segmenter():
    img   = make_synthetic_image()
    depth = make_synthetic_depth()
    cfg   = LayerConfig(n_layers=5)
    seg   = LayerSegmenter(cfg)

    layers = seg.segment(img, depth)
    assert len(layers) == 5
    for i, layer in enumerate(layers):
        assert layer.mode == "RGBA"
        assert layer.size == img.size
    print(f"✓ LayerSegmenter produced {len(layers)} RGBA layers")

    meta = seg.build_metadata(img)
    assert meta["n_layers"] == 5
    assert len(meta["layer_files"]) == 5
    print("✓ build_metadata OK")


def test_zip_export(tmp_path):
    img    = make_synthetic_image()
    depth  = make_synthetic_depth()
    seg    = LayerSegmenter(LayerConfig(n_layers=3))
    layers = seg.segment(img, depth)
    meta   = seg.build_metadata(img)

    # Fake depth vis
    depth_vis = Image.fromarray((depth * 255).astype(np.uint8))

    zip_path  = tmp_path / "test_output.zip"
    zip_bytes = build_zip(layers, meta, depth_vis, zip_path)

    assert len(zip_bytes) > 0
    assert zip_path.exists()

    import zipfile
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "metadata.json"   in names
        assert "layer_00.png"    in names
        assert "depth_vis.png"   in names
        assert "viewer.html"     in names
    print(f"✓ ZIP export OK  ({zip_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    import tempfile, pathlib
    print("\n── Parallax Depth Pipeline Tests ──\n")
    test_resize_helpers()
    test_layer_segmenter()
    with tempfile.TemporaryDirectory() as td:
        test_zip_export(pathlib.Path(td))
    print("\n✅ All tests passed!\n")