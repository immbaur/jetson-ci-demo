import io

import httpx
import numpy as np
import pytest
from detector_app import main
from detector_app.yolox import COCO_CLASSES, STRIDES
from fastapi.testclient import TestClient
from PIL import Image

SIZE = 64  # tiny fake model input


class FakeBackend:
    """Always 'detects' one person in the top-left quarter."""

    name, precision, input_size = "onnxruntime-cpu", "fp32", SIZE

    def infer(self, tensor):
        assert tensor.shape == (1, 3, SIZE, SIZE)
        n = sum((SIZE // s) ** 2 for s in STRIDES)
        out = np.zeros((1, n, 5 + len(COCO_CLASSES)), dtype=np.float32)
        out[0, 0, 0:2] = 1.0  # center (8, 8) on stride 8
        out[0, 0, 2:4] = np.log(2.0)  # 16 x 16
        out[0, 0, 4] = out[0, 0, 5] = 0.95  # class 0 = person
        return out

    def versions(self):
        return {"onnxruntime": "fake"}


def jpeg_bytes(size=(SIZE, SIZE)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_load", lambda: None)
    monkeypatch.setattr(main.state, "backend", FakeBackend())
    monkeypatch.setattr(main.state, "error", None)
    monkeypatch.setattr(main.state, "model_sha256", "0" * 64)
    with TestClient(main.app) as c:
        yield c


def test_health_and_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/info").json()
    assert info["backend"] == "onnxruntime-cpu" and info["input_size"] == [SIZE, SIZE]
    assert len(info["classes"]) == 80


def test_detect(client):
    r = client.post("/detect", content=jpeg_bytes(), headers={"content-type": "image/jpeg"})
    assert r.status_code == 200
    body = r.json()
    assert body["counts"] == {"person": 1}
    assert body["detections"][0]["box"] == {"x1": 0.0, "y1": 0.0, "x2": 0.25, "y2": 0.25}
    assert body["timing"]["total_ms"] >= body["timing"]["inference_ms"] >= 0


def test_detect_min_score_filters(client):
    r = client.post("/detect?min_score=0.99", content=jpeg_bytes())
    assert r.json()["detections"] == []


def test_detect_rejects_non_image(client):
    r = client.post("/detect", content=b"not a jpeg")
    assert r.status_code == 400 and r.json()["error"]


def test_not_ready_returns_503(client, monkeypatch):
    monkeypatch.setattr(main.state, "backend", None)
    assert client.get("/health").status_code == 503
    assert client.post("/detect", content=jpeg_bytes()).status_code == 503


def test_detect_camera_fetches_frame(client, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/frames/road_01":
            return httpx.Response(200, content=jpeg_bytes(), headers={"X-Frame-Id": "road_01"})
        return httpx.Response(404, json={"error": "unknown frame id"})

    monkeypatch.setattr(client.app.state, "http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    r = client.post("/detect/camera", json={"frame_id": "road_01"})
    assert r.status_code == 200 and r.json()["frame_id"] == "road_01"
    assert r.json()["timing"]["fetch_ms"] >= 0
    assert client.post("/detect/camera", json={"frame_id": "nope"}).status_code == 404


def test_detect_camera_unreachable_is_502(client, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(client.app.state, "http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert client.post("/detect/camera").status_code == 502
