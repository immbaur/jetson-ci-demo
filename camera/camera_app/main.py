"""Camera service: serves JPEG frames from a replay folder or a USB camera. API: contracts/camera.yaml."""

import itertools
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, Response

VERSION = "0.1.0"
MODE = os.environ.get("CAMERA_MODE", "replay")
REPLAY_DIR = Path(os.environ.get("CAMERA_REPLAY_DIR", "/data/images"))
DEVICE = int(os.environ.get("CAMERA_DEVICE", "0"))
WIDTH, HEIGHT = (int(v) for v in os.environ.get("CAMERA_SIZE", "1280x720").lower().split("x"))
FRAME_ID = r"^[A-Za-z0-9._-]+$"


class Replay:
    """Fixed set of JPEGs, served in name order; /frame cycles through them."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.frames = {p.stem: p for p in sorted(folder.glob("*.jpg"))}
        self._cycle = itertools.cycle(list(self.frames)) if self.frames else None
        self._lock = threading.Lock()

    def ready(self) -> bool:
        return bool(self.frames)

    def next(self) -> tuple[str, bytes] | None:
        if not self._cycle:
            return None
        with self._lock:
            frame_id = next(self._cycle)
        return frame_id, self.frames[frame_id].read_bytes()

    def get(self, frame_id: str) -> bytes | None:
        path = self.frames.get(frame_id)
        return path.read_bytes() if path else None


class Live:
    """USB camera via OpenCV/V4L2. A background thread keeps only the newest frame, so a request
    never gets a stale frame from the driver's buffer."""

    def __init__(self, device: int, width: int, height: int):
        import cv2

        self.cv2 = cv2
        self.device = device
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.resolution = (
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        )
        self.frame, self.count, self.captured_at = None, 0, None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._grab, daemon=True).start()

    def _grab(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            with self._lock:
                self.frame, self.count, self.captured_at = frame, self.count + 1, datetime.now(UTC)

    def ready(self) -> bool:
        return self.cap.isOpened() and self.frame is not None

    def next(self) -> tuple[str, bytes, datetime] | None:
        with self._lock:
            frame, count, ts = self.frame, self.count, self.captured_at
        if frame is None:
            return None
        ok, jpg = self.cv2.imencode(".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, 90])
        return (f"live-{count}", jpg.tobytes(), ts) if ok else None

    def close(self):
        self._stop.set()
        self.cap.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.source = Live(DEVICE, WIDTH, HEIGHT) if MODE == "live" else Replay(REPLAY_DIR)
    yield
    if MODE == "live":
        app.state.source.close()


app = FastAPI(title="Camera service", version=VERSION, lifespan=lifespan)


def jpeg(frame_id: str, data: bytes, ts: datetime | None = None) -> Response:
    ts = ts or datetime.now(UTC)
    headers = {"X-Frame-Id": frame_id, "X-Frame-Timestamp": ts.isoformat(timespec="milliseconds")}
    return Response(data, media_type="image/jpeg", headers=headers)


def error(status: int, message: str, detail: str | None = None) -> JSONResponse:
    return JSONResponse({"error": message} | ({"detail": detail} if detail else {}), status_code=status)


@app.get("/health")
def health():
    src = app.state.source
    body = {"status": "ok" if src.ready() else "unavailable", "mode": MODE, "version": VERSION}
    if MODE == "live":
        body |= {"source": f"/dev/video{DEVICE}", "frame_count": src.count, "resolution": src.resolution}
    else:
        body |= {"source": str(REPLAY_DIR), "frame_count": len(src.frames)}
    return JSONResponse(body, status_code=200 if src.ready() else 503)


@app.get("/frame")
def frame():
    item = app.state.source.next()
    if item is None:
        return error(503, "no frame available")
    return jpeg(*item)


@app.get("/frames")
def frames():
    ids = list(app.state.source.frames) if MODE == "replay" else []
    return {"mode": MODE, "frames": ids}


@app.get("/frames/{frame_id}")
def frame_by_id(frame_id: str = PathParam(pattern=FRAME_ID)):
    data = app.state.source.get(frame_id) if MODE == "replay" else None
    if data is None:
        return error(404, "unknown frame id", frame_id)
    return jpeg(frame_id, data)
