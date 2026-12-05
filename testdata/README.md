# testdata

Labeled road-scene images replayed by the camera service in SIL and HIL.

- `images/road_NN.jpg`: 12 images from COCO val2017, CC BY licensed (see [ATTRIBUTION.md](ATTRIBUTION.md))
- `labels.json`: ground truth per frame id (= file name without `.jpg`), from the human-made COCO annotations

```json
"road_02": {
  "source": { "dataset": "COCO val2017", "coco_id": 252219, "flickr_url": "...", "license": "Attribution License", "license_url": "..." },
  "width": 640, "height": 428,
  "objects": [
    { "label": "person", "box": [0.012, 0.392, 0.199, 0.919], "required": true }
  ]
}
```

- `box`: normalized `[x1, y1, x2, y2]`, origin top left, same convention as the detector API.
- `required`: object covers at least 1% of the image and must be detected. Smaller objects are listed
  so detecting them does not count as a false positive.
- Only road classes are labeled: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign.

Judging rules: [`tests/matching.py`](../tests/matching.py).

## Rebuilding

The set is chosen so the baseline model (YOLOX-S) passes every image with margin: each required object
found at score ≥ 0.65, and no false positive even at score ≥ 0.35. A later failure therefore means the
system changed, not that an image was borderline.

```bash
make model                          # models/yolox_s.onnx
curl -LO http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip annotations/instances_val2017.json
uv run python tools/build_testset.py --annotations annotations/instances_val2017.json --model models/yolox_s.onnx
```
