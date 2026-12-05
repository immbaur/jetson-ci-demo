"""Error handling at the API boundaries."""

from .conftest import CAMERA_URL, DETECTOR_URL, LABELS


def test_detect_rejects_non_image(http):
    r = http.post(DETECTOR_URL + "/detect", content=b"definitely not a jpeg")
    assert r.status_code == 400 and r.json()["error"]


def test_unknown_frame_is_404_on_both_services(http):
    assert http.get(CAMERA_URL + "/frames/no_such_frame").status_code == 404
    assert http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": "no_such_frame"}).status_code == 404


def test_min_score_one_returns_nothing(http):
    frame = next(iter(LABELS))
    r = http.post(DETECTOR_URL + "/detect/camera?min_score=1", json={"frame_id": frame})
    assert r.status_code == 200 and r.json()["detections"] == []


def test_uploaded_image_gives_same_result_as_camera_path(http):
    frame = sorted(LABELS)[0]
    jpeg = http.get(f"{CAMERA_URL}/frames/{frame}").content
    direct = http.post(DETECTOR_URL + "/detect", content=jpeg).json()
    via_camera = http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": frame}).json()
    assert direct["detections"] == via_camera["detections"]
