"""
utils/export_utils.py
---------------------
Packages parallax layers + metadata into a ZIP file for download.

ZIP contents
------------
  layer_00.png     ← farthest / background  (RGBA)
  layer_01.png
  …
  layer_N-1.png    ← nearest / foreground   (RGBA)
  depth_vis.png    ← colorized depth map    (RGB)
  metadata.json    ← layer speeds, dimensions, file names
  viewer.html      ← self-contained HTML viewer with gyro parallax
"""

import io
import json
import zipfile
from pathlib import Path
from PIL import Image


VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">
<title>Parallax Depth Viewer</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #000; display: flex; flex-direction: column;
         align-items: center; justify-content: center; min-height: 100vh;
         font-family: sans-serif; color: #fff; overflow: hidden; }
  #scene { position: relative; width: 100vw; height: 100vh; }
  .layer { position: absolute; inset: 0; width: 110%; height: 110%;
           left: -5%; top: -5%;
           background-size: cover; background-position: center;
           will-change: transform; }
  #ui { position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
        display: flex; gap: 10px; z-index: 99; }
  button { padding: 10px 20px; background: rgba(255,255,255,0.15);
           border: 1px solid rgba(255,255,255,0.3); color: #fff;
           border-radius: 20px; cursor: pointer; font-size: 13px;
           backdrop-filter: blur(10px); }
  #status { position: fixed; top: 16px; left: 50%; transform: translateX(-50%);
            font-size: 12px; color: rgba(255,255,255,0.5); letter-spacing: .1em; }
</style>
</head>
<body>
<div id="status">LOADING LAYERS…</div>
<div id="scene"></div>
<div id="ui">
  <button onclick="toggleGyro()">🌀 Enable Gyro</button>
</div>
<script>
const META_FILE = 'metadata.json';
let meta, layers = [], smooth = {x:0,y:0}, raw = {x:0,y:0}, gyroOn = false;

async function init() {
  const res  = await fetch(META_FILE);
  meta       = await res.json();
  const scene = document.getElementById('scene');

  for (let i = 0; i < meta.n_layers; i++) {
    const div = document.createElement('div');
    div.className = 'layer';
    div.style.backgroundImage = `url('${meta.layer_files[i]}')`;
    scene.appendChild(div);
    layers.push(div);
  }
  document.getElementById('status').style.display = 'none';

  window.addEventListener('mousemove', e => {
    if (gyroOn) return;
    raw.x = (e.clientX / window.innerWidth  - 0.5) * 2;
    raw.y = (e.clientY / window.innerHeight - 0.5) * 2;
  });
  requestAnimationFrame(animate);
}

function animate() {
  smooth.x += (raw.x - smooth.x) * 0.07;
  smooth.y += (raw.y - smooth.y) * 0.07;
  const maxPx = 28;
  layers.forEach((el, i) => {
    const spd  = meta.speed_multipliers[i];
    const tx   = -smooth.x * maxPx * spd;
    const ty   = -smooth.y * maxPx * spd * 0.4;
    el.style.transform = `translate(${tx}px, ${ty}px)`;
  });
  requestAnimationFrame(animate);
}

async function toggleGyro() {
  if (gyroOn) { gyroOn = false; return; }
  if (typeof DeviceOrientationEvent !== 'undefined' &&
      typeof DeviceOrientationEvent.requestPermission === 'function') {
    const perm = await DeviceOrientationEvent.requestPermission();
    if (perm !== 'granted') return;
  }
  window.addEventListener('deviceorientation', e => {
    if (!gyroOn) return;
    raw.x = Math.max(-1, Math.min(1, (e.gamma || 0) / 25));
    raw.y = Math.max(-1, Math.min(1, (e.beta  || 0) / 25));
  });
  gyroOn = true;
}

init();
</script>
</body>
</html>
"""


def build_zip(
    layers:    list[Image.Image],
    metadata:  dict,
    depth_vis: Image.Image,
    zip_path:  Path,
) -> bytes:
    """
    Write all layers + metadata + viewer into a ZIP.

    Returns the raw bytes (also written to zip_path).
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # Layer PNGs
        for i, layer in enumerate(layers):
            layer_buf = io.BytesIO()
            layer.save(layer_buf, format="PNG", optimize=False)
            zf.writestr(f"layer_{i:02d}.png", layer_buf.getvalue())

        # Depth visualization
        depth_buf = io.BytesIO()
        depth_vis.save(depth_buf, format="PNG")
        zf.writestr("depth_vis.png", depth_buf.getvalue())

        # Metadata JSON
        zf.writestr("metadata.json", json.dumps(metadata, indent=2))

        # Self-contained HTML viewer
        zf.writestr("viewer.html", VIEWER_HTML)

    zip_bytes = buf.getvalue()

    # Also save to disk
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(zip_bytes)

    return zip_bytes