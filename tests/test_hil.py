"""Checks that only make sense on the real hardware (TARGET=hil): latency budget and agreement
of TensorRT on the GPU with the ONNX Runtime CPU reference from SIL."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from .conftest import DETECTOR_URL, LABELS, TARGET
from .matching import iou

pytestmark = [
    pytest.mark.hil,
    pytest.mark.skipif(TARGET != "hil", reason="hardware-only check (TARGET=hil)"),
]

# Budgets for YOLOX-S 640x640 on the Orin Nano Super (TensorRT FP16), measured 2026-12-05:
# inference p95 10.5 ms, total ~27 ms. Budgets leave ~2x headroom.
INFERENCE_BUDGET_MS = float(os.environ.get("INFERENCE_BUDGET_MS", "20"))
TOTAL_BUDGET_MS = float(os.environ.get("TOTAL_BUDGET_MS", "50"))
LATENCY_RUNS = int(os.environ.get("LATENCY_RUNS", "60"))
# Agreement: detections the CPU reference is confident about must appear on the GPU too.
# Measured FP16 vs CPU: min IoU 0.967, max score difference 0.0014.
CONFIDENT = 0.6
AGREE_IOU = 0.9
AGREE_SCORE_DIFF = 0.03


def test_latency_budget(http, report):
    frames = sorted(LABELS)
    for f in frames[:3]:  # warm-up
        http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": f})
    inference, total = [], []
    for i in range(LATENCY_RUNS):
        r = http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": frames[i % len(frames)]})
        assert r.status_code == 200
        inference.append(r.json()["timing"]["inference_ms"])
        total.append(r.json()["timing"]["total_ms"])
    perf = {}
    for name, values, budget in [
        ("inference", inference, INFERENCE_BUDGET_MS),
        ("total (pre + inference + post)", total, TOTAL_BUDGET_MS),
    ]:
        perf[name] = {
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "budget": budget,
        }
    report["performance"] = perf
    assert perf["inference"]["p95"] <= INFERENCE_BUDGET_MS, f"inference p95 {perf['inference']['p95']:.1f} ms"
    total_p95 = perf["total (pre + inference + post)"]["p95"]
    assert total_p95 <= TOTAL_BUDGET_MS, f"total p95 {total_p95:.1f} ms"


def test_agreement_with_cpu_reference(http, report):
    path = os.environ.get("REFERENCE_DETECTIONS")
    if not path or not Path(path).exists():
        pytest.skip("no SIL reference (set REFERENCE_DETECTIONS to reports/sil/detections.json)")
    reference = json.loads(Path(path).read_text())["frames"]
    matched = n_ref = extra = 0
    ious, score_diffs, problems = [], [], []
    for frame_id in sorted(reference):
        gpu = http.post(DETECTOR_URL + "/detect/camera", json={"frame_id": frame_id}).json()["detections"]
        used = set()
        for ref in (d for d in reference[frame_id]["detections"] if d["score"] >= CONFIDENT):
            n_ref += 1
            cands = [
                (iou(_b(ref), _b(g)), j)
                for j, g in enumerate(gpu)
                if j not in used and g["label"] == ref["label"]
            ]
            best_iou, j = max(cands, default=(0.0, None))
            if j is None or best_iou < AGREE_IOU:
                problems.append(f"{frame_id}: {ref['label']} ({ref['score']:.2f}) not reproduced on GPU")
                continue
            used.add(j)
            matched += 1
            ious.append(best_iou)
            score_diffs.append(abs(gpu[j]["score"] - ref["score"]))
        extra += sum(1 for j, g in enumerate(gpu) if j not in used and g["score"] >= CONFIDENT)
    report["agreement"] = {
        "reference": n_ref,
        "matched": matched,
        "min_iou": min(ious, default=1.0),
        "max_score_diff": max(score_diffs, default=0.0),
        "extra": extra,
    }
    assert not problems, "; ".join(problems)
    assert max(score_diffs, default=0.0) <= AGREE_SCORE_DIFF


def _b(d):
    b = d["box"]
    return (b["x1"], b["y1"], b["x2"], b["y2"])
