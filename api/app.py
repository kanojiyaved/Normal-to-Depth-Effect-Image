"""
api/app.py
----------
FastAPI server exposing the parallax pipeline as REST endpoints.

Endpoints
---------
POST /process
    Upload an image → returns job_id + preview URLs
    Body: multipart/form-data  { file: <image>, n_layers: int (optional) }

GET  /status/{job_id}
    Poll processing status

GET  /download/{job_id}
    Download the ZIP of layers (once processing is complete)

GET  /preview/depth/{job_id}
    Preview the depth map visualization (PNG)

GET  /health
    Liveness check

Run
---
    uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import io
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from PIL import Image
from fastapi.templating import Jinja2Templates

from ml.parallax_generator import ParallaxGenerator

templates = Jinja2Templates(directory="api/templates")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Parallax Depth API",
    description="Convert any image into a gyroscope-animated parallax wallpaper.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Thread pool so CPU-bound ML work doesn't block the event loop
_executor = ThreadPoolExecutor(max_workers=2)

# Lazy-loaded generator (loads MiDaS model on first request)
_generator: ParallaxGenerator | None = None

# In-memory job store  { job_id: { status, zip_path, depth_vis_path, error } }
_jobs: dict[str, dict] = {}

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)



def get_generator(n_layers: int = 5) -> ParallaxGenerator:
    global _generator
    if _generator is None or _generator.segmenter.cfg.n_layers != n_layers:
        _generator = ParallaxGenerator(n_layers=n_layers, output_dir=OUTPUT_DIR)
    return _generator


# ── Background task ───────────────────────────────────────────────────────────

def _run_pipeline(job_id: str, image_bytes: bytes, n_layers: int):
    """Runs in thread pool — CPU-intensive ML work."""
    try:
        _jobs[job_id]["status"] = "processing"
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        gen   = get_generator(n_layers)
        result = gen.process(image)

        # Save depth vis for preview endpoint
        depth_path = OUTPUT_DIR / f"{job_id}_depth.png"
        result["depth_vis"].save(depth_path)

        # Save layers for preview endpoint
        layer_paths = []
        for i, layer in enumerate(result["layers"]):
            layer_path = OUTPUT_DIR / f"{job_id}_layer_{i:02d}.png"
            layer.save(layer_path)
            layer_paths.append(str(layer_path))

        _jobs[job_id].update({
            "status":     "done",
            "zip_path":   str(result["zip_path"]),
            "depth_path": str(depth_path),
            "layer_paths": layer_paths,
            "n_layers":   result["n_layers"],
            "metadata":   result["metadata"],
        })
    except Exception as exc:
        _jobs[job_id].update({"status": "error", "error": str(exc)})
        raise


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_image(
    background_tasks: BackgroundTasks,
    file:     UploadFile = File(...),
    n_layers: int        = Form(5),
):
    """
    Upload an image and start the parallax pipeline.
    Returns immediately with a job_id to poll.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image.")
    if not (2 <= n_layers <= 10):
        raise HTTPException(400, "n_layers must be between 2 and 10.")

    image_bytes = await file.read()
    job_id      = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"status": "queued"}

    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        _executor,
        _run_pipeline,
        job_id,
        image_bytes,
        n_layers,
    )

    return JSONResponse({
        "job_id":     job_id,
        "status":     "queued",
        "status_url": f"/status/{job_id}",
    })



@app.get("/")
def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/status/{job_id}")
def get_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")

    resp = {"job_id": job_id, "status": job["status"]}
    if job["status"] == "done":
        resp["download_url"]    = f"/download/{job_id}"
        resp["depth_preview_url"] = f"/preview/depth/{job_id}"
        resp["n_layers"]        = job["n_layers"]
        resp["metadata"]        = job["metadata"]
    elif job["status"] == "error":
        resp["error"] = job.get("error", "Unknown error")
    return JSONResponse(resp)


@app.get("/download/{job_id}")
def download_zip(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if job["status"] != "done":
        raise HTTPException(409, f"Job status is '{job['status']}', not done.")

    zip_path = Path(job["zip_path"])
    if not zip_path.exists():
        raise HTTPException(500, "ZIP file missing on server.")

    return StreamingResponse(
        io.BytesIO(zip_path.read_bytes()),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=parallax_{job_id}.zip"},
    )


@app.get("/preview/depth/{job_id}")
def preview_depth(job_id: str):
    job = _jobs.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Depth preview not available yet.")

    depth_path = Path(job["depth_path"])
    return Response(depth_path.read_bytes(), media_type="image/png")


@app.get("/layers/{job_id}/{layer_index}")
def get_layer(job_id: str, layer_index: int):
    job = _jobs.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Layer not available.")

    if layer_index < 0 or layer_index >= len(job["layer_paths"]):
        raise HTTPException(404, "Invalid layer index.")

    layer_path = Path(job["layer_paths"][layer_index])
    return Response(layer_path.read_bytes(), media_type="image/png")


@app.get("/metadata/{job_id}")
def get_metadata(job_id: str):
    job = _jobs.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Metadata not available.")

    return JSONResponse(job["metadata"])