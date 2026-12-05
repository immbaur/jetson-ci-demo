"""Detections on every replayed test image match the ground truth (rules in matching.py)."""

import pytest

from .conftest import DETECTOR_URL, LABELS
from .matching import evaluate


@pytest.mark.parametrize("frame_id", sorted(LABELS))
def test_frame(http, report, frame_id):
    r = http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": frame_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["frame_id"] == frame_id
    truth = LABELS[frame_id]["objects"]
    result = evaluate(truth, body["detections"])
    report["frames"][frame_id] = {
        "ok": result.ok,
        "required": sum(t["required"] for t in truth),
        "found": len(result.matches),
        "false_positives": len(result.false_positives),
        "timing": body["timing"],
        "detections": body["detections"],
    }
    problems = [f"missed {t['label']} at {t['box']}" for t in result.missed]
    problems += [
        f"false positive {d['label']} ({d['score']:.2f}) at {d['box']}" for d in result.false_positives
    ]
    assert result.ok, f"{frame_id}: " + "; ".join(problems)
