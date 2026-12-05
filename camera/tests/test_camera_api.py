import io

import pytest
from camera_app import main
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name, color in [("b_frame", "blue"), ("a_frame", "red")]:
        Image.new("RGB", (32, 24), color).save(tmp_path / f"{name}.jpg")
    monkeypatch.setattr(main, "MODE", "replay")
    monkeypatch.setattr(main, "REPLAY_DIR", tmp_path)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["mode"] == "replay" and body["frame_count"] == 2


def test_frames_listed_in_name_order(client):
    assert client.get("/frames").json() == {"mode": "replay", "frames": ["a_frame", "b_frame"]}


def test_next_frame_cycles(client):
    ids = [client.get("/frame").headers["x-frame-id"] for _ in range(3)]
    assert ids == ["a_frame", "b_frame", "a_frame"]


def test_frame_by_id_returns_that_jpeg(client):
    r = client.get("/frames/b_frame")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-frame-id"] == "b_frame" and r.headers["x-frame-timestamp"]
    assert Image.open(io.BytesIO(r.content)).size == (32, 24)


def test_unknown_frame_404(client):
    assert client.get("/frames/missing").status_code == 404


def test_invalid_frame_id_rejected(client):
    assert client.get("/frames/..%2Fetc").status_code in (404, 422)


def test_empty_replay_dir_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODE", "replay")
    monkeypatch.setattr(main, "REPLAY_DIR", tmp_path)
    with TestClient(main.app) as c:
        assert c.get("/health").status_code == 503
        assert c.get("/frame").status_code == 503
