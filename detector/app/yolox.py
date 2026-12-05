"""YOLOX pre- and post-processing (numpy only, shared by every backend).

The model is the official YOLOX ONNX export (Apache-2.0): input `images` [1, 3, S, S] as BGR
float 0..255 without normalization, output [1, N, 85] = raw box offsets (4), objectness and
80 class scores (sigmoid already applied), one row per anchor point on strides 8/16/32.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)  # fmt: skip
STRIDES = (8, 16, 32)
PAD_VALUE = 114


@dataclass
class Detection:
    class_id: int
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, normalized 0..1

    @property
    def label(self) -> str:
        return COCO_CLASSES[self.class_id]


def preprocess(image: Image.Image, size: int) -> tuple[np.ndarray, float]:
    """Letterbox to size x size (top-left aligned, gray padding); returns tensor and scale."""
    image = image.convert("RGB")
    ratio = min(size / image.width, size / image.height)
    w, h = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
    resized = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.float32)
    canvas[:h, :w] = resized[:, :, ::-1]  # RGB -> BGR
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), ratio


def _grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = size // s
        ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([xs, ys], axis=-1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; boxes as x1, y1, x2, y2."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def postprocess(
    output: np.ndarray,
    ratio: float,
    image_size: tuple[int, int],
    input_size: int,
    min_score: float,
    iou_threshold: float = 0.45,
) -> list[Detection]:
    """Decode raw model output into detections in normalized image coordinates."""
    pred = output.reshape(-1, 5 + len(COCO_CLASSES)).astype(np.float32)
    grids, strides = _grids(input_size)
    xy = (pred[:, :2] + grids) * strides
    wh = np.exp(pred[:, 2:4]) * strides
    class_ids = pred[:, 5:].argmax(1)
    scores = pred[:, 4] * pred[np.arange(len(pred)), 5 + class_ids]
    mask = scores >= min_score
    if not mask.any():
        return []
    xy, wh, scores, class_ids = xy[mask], wh[mask], scores[mask], class_ids[mask]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1) / ratio
    width, height = image_size
    boxes = np.clip(boxes / np.array([width, height, width, height], dtype=np.float32), 0, 1)
    # Class-aware NMS: offset boxes per class so different classes never suppress each other.
    keep = nms(boxes + class_ids[:, None] * 2.0, scores, iou_threshold)
    return [
        Detection(int(class_ids[i]), float(scores[i]), tuple(float(v) for v in boxes[i]))
        for i in sorted(keep, key=lambda i: -scores[i])
    ]
