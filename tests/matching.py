"""How detections are judged against ground truth. Used by the test suite and by
tools/build_testset.py, so the test set is selected with exactly the rules it is tested with.

- Only road classes count; detections of other classes (handbag, bench, ...) are ignored.
- Required objects: ground-truth road objects covering at least REQUIRED_MIN_AREA of the image.
  Each must be found: a detection with the same label and IoU >= MATCH_IOU.
- False positive: a road-class detection that overlaps no ground-truth object of its label
  (any size, so small unrequired objects may be detected) with IoU >= FP_IOU.
"""

from dataclasses import dataclass, field

ROAD_CLASSES = frozenset(
    {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"}
)
REQUIRED_MIN_AREA = 0.01
MATCH_IOU = 0.5
FP_IOU = 0.3

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


@dataclass
class Result:
    missed: list[dict] = field(default_factory=list)  # required ground truth not found
    false_positives: list[dict] = field(default_factory=list)
    matches: list[tuple[dict, dict, float]] = field(default_factory=list)  # (truth, detection, iou)

    @property
    def ok(self) -> bool:
        return not self.missed and not self.false_positives


def evaluate(truth: list[dict], detections: list[dict]) -> Result:
    """truth: [{label, box, required}], detections: [{label, score, box}] (normalized boxes)."""
    dets = sorted((d for d in detections if d["label"] in ROAD_CLASSES), key=lambda d: -d["score"])
    result = Result()
    used: set[int] = set()
    for t in (t for t in truth if t["required"]):
        best, best_iou = None, MATCH_IOU
        for i, d in enumerate(dets):
            if i in used or d["label"] != t["label"]:
                continue
            v = iou(_box(t), _box(d))
            if v >= best_iou:
                best, best_iou = i, v
        if best is None:
            result.missed.append(t)
        else:
            used.add(best)
            result.matches.append((t, dets[best], best_iou))
    for i, d in enumerate(dets):
        if i in used:
            continue
        if not any(t["label"] == d["label"] and iou(_box(t), _box(d)) >= FP_IOU for t in truth):
            result.false_positives.append(d)
    return result


def _box(obj: dict) -> Box:
    b = obj["box"]
    return (b["x1"], b["y1"], b["x2"], b["y2"]) if isinstance(b, dict) else tuple(b)
