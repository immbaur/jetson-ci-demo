"""Detector service: object detection over HTTP. API: contracts/detector.yaml."""

import io
import os
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from . import backends
from .yolox import COCO_CLASSES, postprocess, preprocess

VERSION = "0.1.0"
BACKEND = os.environ.get("DETECTOR_BACKEND", "onnxruntime-cpu")
MODEL = Path(os.environ.get("DETECTOR_MODEL", "/models/detector.onnx"))
ENGINE_CACHE = Path(os.environ.get("DETECTOR_ENGINE_CACHE", "/cache"))
DEFAULT_MIN_SCORE = float(os.environ.get("DETECTOR_MIN_SCORE", "0.5"))
CAMERA_URL = os.environ.get("CAMERA_URL", "http://camera:8001").rstrip("/")
CAMERA_TIMEOUT_S = float(os.environ.get("CAMERA_TIMEOUT_S", "5"))


class State:
    backend: backends.Backend | None = None
    error: str | None = None
    model_sha256: str = ""
    lock = threading.Lock()  # one inference at a time: GPU / CPU are the bottleneck anyway


state = State()


def _load() -> None:
    try:
        state.model_sha256 = backends.sha256(MODEL)
        state.backend = backends.load(BACKEND, MODEL, ENGINE_CACHE)
    except Exception as e:  # keep serving /health with the reason
        state.error = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load in the background: building a TensorRT engine takes a minute, /health says "loading".
    threading.Thread(target=_load, daemon=True).start()
    async with httpx.AsyncClient(timeout=CAMERA_TIMEOUT_S) as client:
        app.state.http = client
        yield


app = FastAPI(title="Detector service", version=VERSION, lifespan=lifespan)


def error(status: int, message: str, detail: str | None = None) -> JSONResponse:
    body = {"error": message} | ({"detail": detail} if detail else {})
    return JSONResponse(body, status_code=status)


def not_ready() -> JSONResponse | None:
    if state.backend is None:
        return error(503, "not ready", state.error or "model loading")
    return None


@app.get("/health")
def health():
    if state.backend is not None:
        return {"status": "ok", "backend": BACKEND, "version": VERSION}
    status = "error" if state.error else "loading"
    body = {"status": status, "backend": BACKEND, "version": VERSION}
    return JSONResponse(body | ({"detail": state.error} if state.error else {}), status_code=503)


@app.get("/info")
def info():
    if (r := not_ready()) is not None:
        return r
    b = state.backend
    return {
        "backend": b.name,
        "precision": b.precision,
        "model": {"name": MODEL.name, "sha256": state.model_sha256},
        "input_size": [b.input_size, b.input_size],
        "classes": list(COCO_CLASSES),
        "versions": b.versions(),
    }


def run_detection(jpeg: bytes, min_score: float) -> dict:
    t0 = time.perf_counter()
    image = Image.open(io.BytesIO(jpeg))
    image.load()
    b = state.backend
    tensor, ratio = preprocess(image, b.input_size)
    t1 = time.perf_counter()
    with state.lock:
        raw = b.infer(tensor)
    t2 = time.perf_counter()
    dets = postprocess(raw, ratio, image.size, b.input_size, min_score)
    t3 = time.perf_counter()
    detections = [
        {
            "label": d.label,
            "class_id": d.class_id,
            "score": round(d.score, 4),
            "box": dict(zip(("x1", "y1", "x2", "y2"), (round(v, 4) for v in d.box), strict=True)),
        }
        for d in dets
    ]
    return {
        "detections": detections,
        "counts": dict(Counter(d["label"] for d in detections)),
        "image": {"width": image.width, "height": image.height},
        "timing": {
            "preprocess_ms": round((t1 - t0) * 1e3, 2),
            "inference_ms": round((t2 - t1) * 1e3, 2),
            "postprocess_ms": round((t3 - t2) * 1e3, 2),
            "total_ms": round((t3 - t0) * 1e3, 2),
        },
        "backend": b.name,
    }


async def detect_bytes(jpeg: bytes, min_score: float | None) -> dict | JSONResponse:
    try:
        return await run_in_threadpool(
            run_detection, jpeg, DEFAULT_MIN_SCORE if min_score is None else min_score
        )
    except (UnidentifiedImageError, OSError) as e:
        return error(400, "body is not a decodable image", str(e))


@app.post("/detect")
async def detect(request: Request, min_score: float | None = Query(None, ge=0, le=1)):
    if (r := not_ready()) is not None:
        return r
    return await detect_bytes(await request.body(), min_score)


class CameraRequest(BaseModel):
    frame_id: str | None = Field(None, pattern=r"^[A-Za-z0-9._-]+$")


@app.post("/detect/camera")
async def detect_camera(
    request: Request, body: CameraRequest | None = None, min_score: float | None = Query(None, ge=0, le=1)
):
    if (r := not_ready()) is not None:
        return r
    path = f"/frames/{body.frame_id}" if body and body.frame_id else "/frame"
    t0 = time.perf_counter()
    try:
        resp = await request.app.state.http.get(CAMERA_URL + path)
    except httpx.HTTPError as e:
        return error(502, "camera unreachable", f"{type(e).__name__}: {e}")
    fetch_ms = round((time.perf_counter() - t0) * 1e3, 2)
    if resp.status_code == 404:
        return error(404, "unknown frame id", body.frame_id if body else None)
    if resp.status_code != 200:
        return error(502, "camera error", f"HTTP {resp.status_code}: {resp.text[:200]}")
    result = await detect_bytes(resp.content, min_score)
    if isinstance(result, dict):
        result["frame_id"] = resp.headers.get("x-frame-id", "")
        result["timing"]["fetch_ms"] = fetch_ms
    return result
