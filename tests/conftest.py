"""SIL/HIL suite configuration. The same tests run against any deployment:

TARGET        sil | hil              (hil enables latency and agreement checks)
CAMERA_URL    default http://localhost:8001
DETECTOR_URL  default http://localhost:8002
REPORT_DIR    default reports/<target>
REFERENCE_DETECTIONS  SIL detections JSON to compare against (agreement test, hil)
"""

import json
import os
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = os.environ.get("TARGET", "sil")
CAMERA_URL = os.environ.get("CAMERA_URL", "http://localhost:8001").rstrip("/")
DETECTOR_URL = os.environ.get("DETECTOR_URL", "http://localhost:8002").rstrip("/")
REPORT_DIR = Path(os.environ.get("REPORT_DIR", ROOT / "reports" / TARGET))
LABELS = json.loads((ROOT / "testdata" / "labels.json").read_text())
READY_TIMEOUT_S = float(os.environ.get("READY_TIMEOUT_S", "300"))  # TensorRT engine build


def wait_ready(client: httpx.Client, url: str) -> None:
    deadline, last = time.time() + READY_TIMEOUT_S, "no response"
    while time.time() < deadline:
        try:
            r = client.get(url + "/health")
            if r.status_code == 200:
                return
            last = r.text
        except httpx.HTTPError as e:
            last = str(e)
        time.sleep(2)
    pytest.exit(f"{url} not ready after {READY_TIMEOUT_S:.0f} s: {last}", returncode=3)


@pytest.fixture(scope="session")
def http():
    with httpx.Client(timeout=30) as client:
        wait_ready(client, CAMERA_URL)
        wait_ready(client, DETECTOR_URL)
        yield client


@pytest.fixture(scope="session")
def report():
    """Collects per-frame results; written as JSON + Markdown summary at session end."""
    data = {"target": TARGET, "frames": {}, "performance": {}, "agreement": {}}
    yield data
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "detections.json").write_text(json.dumps(data, indent=1) + "\n")
    (REPORT_DIR / "summary.md").write_text(render_summary(data))


def render_summary(data: dict) -> str:
    lines = [f"## {data['target'].upper()} results", ""]
    info = data.get("info", {})
    if info:
        lines += [
            f"Backend **{info['backend']}** ({info['precision']}), model `{info['model']['name']}`, "
            + ", ".join(f"{k} {v}" for k, v in info.get("versions", {}).items()),
            "",
        ]
    if data["frames"]:
        lines += [
            "| Frame | Required found | False positives | Inference ms | Total ms |",
            "|---|---|---|---|---|",
        ]
        for fid, f in sorted(data["frames"].items()):
            mark = "✅" if f["ok"] else "❌"
            lines.append(
                f"| {mark} `{fid}` | {f['found']}/{f['required']} | {f['false_positives']} "
                f"| {f['timing']['inference_ms']:.1f} | {f['timing']['total_ms']:.1f} |"
            )
        lines.append("")
    if data["performance"]:
        p = data["performance"]
        lines += ["### Performance", "", "| Metric | p50 | p95 | Budget |", "|---|---|---|---|"]
        for name, m in p.items():
            budget = f"{m['budget']} ms" if m.get("budget") else "–"
            lines.append(f"| {name} | {m['p50']:.1f} ms | {m['p95']:.1f} ms | {budget} |")
        lines.append("")
    if data["agreement"]:
        a = data["agreement"]
        lines += [
            "### Agreement with SIL (CPU reference)",
            "",
            f"Matched {a['matched']}/{a['reference']} reference detections, "
            f"min IoU {a['min_iou']:.3f}, max score difference {a['max_score_diff']:.3f}, "
            f"extra detections {a['extra']}.",
            "",
        ]
    return "\n".join(lines) + "\n"
