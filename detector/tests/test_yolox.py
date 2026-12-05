import numpy as np
from detector_app.yolox import COCO_CLASSES, STRIDES, nms, postprocess, preprocess
from PIL import Image

SIZE = 640
N = sum((SIZE // s) ** 2 for s in STRIDES)


def raw_output() -> np.ndarray:
    """Model output with nothing detected (all scores 0)."""
    out = np.zeros((1, N, 5 + len(COCO_CLASSES)), dtype=np.float32)
    out[..., 2:4] = np.log(1.0)  # w = h = one stride
    return out


def test_preprocess_letterbox_shape_bgr_and_padding():
    image = Image.new("RGB", (1280, 640), (255, 0, 0))  # pure red, 2:1
    tensor, ratio = preprocess(image, SIZE)
    assert tensor.shape == (1, 3, SIZE, SIZE) and tensor.dtype == np.float32
    assert ratio == 0.5
    # Content in the top half: BGR order, so red lands in channel 2.
    assert tensor[0, 2, 10, 10] == 255 and tensor[0, 0, 10, 10] == 0
    # Bottom half is padding.
    assert (tensor[0, :, SIZE - 1, :] == 114).all()


def test_postprocess_decodes_box_in_normalized_image_coordinates():
    out = raw_output()
    # Anchor (x=10, y=20) on the stride-8 grid: index y * 80 + x.
    i = 20 * (SIZE // 8) + 10
    out[0, i, 0:2] = 0.5  # center = (10.5, 20.5) * 8 = (84, 164) in model pixels
    out[0, i, 2:4] = np.log(4.0)  # w = h = 4 * 8 = 32
    out[0, i, 4] = 0.9
    out[0, i, 5 + COCO_CLASSES.index("car")] = 1.0
    # Image 1280x1280 -> ratio 0.5, so the box is twice as big in image pixels.
    dets = postprocess(out, 0.5, (1280, 1280), SIZE, min_score=0.5)
    assert len(dets) == 1
    d = dets[0]
    assert d.label == "car" and abs(d.score - 0.9) < 1e-6
    expected = np.array([84 - 16, 164 - 16, 84 + 16, 164 + 16]) / 0.5 / 1280
    np.testing.assert_allclose(d.box, expected, atol=1e-5)


def test_postprocess_threshold_filters_everything():
    assert postprocess(raw_output(), 1.0, (640, 640), SIZE, min_score=0.1) == []


def test_nms_suppresses_overlap_keeps_separate():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert nms(boxes, scores, 0.45) == [0, 2]
