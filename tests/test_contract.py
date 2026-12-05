"""The running services honour contracts/*.yaml."""

from .conftest import CAMERA_URL, DETECTOR_URL, LABELS
from .contract import validate


def test_camera_health(http):
    validate("camera", "Health", http.get(CAMERA_URL + "/health").json())


def test_camera_serves_the_labeled_test_set(http):
    body = http.get(CAMERA_URL + "/frames").json()
    assert body["mode"] == "replay"
    assert set(body["frames"]) == set(LABELS), "camera replay set and testdata/labels.json differ"


def test_camera_frame_headers(http):
    r = http.get(CAMERA_URL + "/frame")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-frame-id"] in LABELS


def test_detector_health_and_info(http, report):
    validate("detector", "Health", http.get(DETECTOR_URL + "/health").json())
    info = http.get(DETECTOR_URL + "/info").json()
    validate("detector", "Info", info)
    report["info"] = info


def test_detector_result_schema(http):
    r = http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": next(iter(LABELS))})
    assert r.status_code == 200
    validate("detector", "DetectionResult", r.json())
