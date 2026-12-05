"""Build testdata/: road-scene images from COCO val2017 with their human-made annotations.

Only images under the CC BY license, without crowd annotations and with 1-8 sizeable road
objects. The baseline model must pass each image with margin (every required object found with
score >= MIN_SCORE + SCORE_MARGIN, no false positive even at MIN_SCORE - SCORE_MARGIN), so the
set is a stable regression baseline: a later failure means the system changed, not that the
image was borderline.

  uv run python tools/build_testset.py --annotations instances_val2017.json --model yolox_s.onnx
"""

import argparse
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detector"))

from detector_app.backends import OnnxRuntimeCpu  # noqa: E402
from detector_app.yolox import postprocess, preprocess  # noqa: E402

from tests.matching import REQUIRED_MIN_AREA, ROAD_CLASSES, area, evaluate  # noqa: E402

CC_BY = 4
MIN_SCORE = 0.5
SCORE_MARGIN = 0.15
STREET = {"car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "stop sign"}


def candidates(coco: dict) -> list[tuple[dict, list[dict]]]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    out = []
    for img in coco["images"]:
        if img["license"] != CC_BY:
            continue
        objs = anns.get(img["id"], [])
        if any(a["iscrowd"] for a in objs):
            continue
        truth = []
        for a in objs:
            label = cats[a["category_id"]]
            if label not in ROAD_CLASSES:
                continue
            x, y, w, h = a["bbox"]
            box = [x / img["width"], y / img["height"], (x + w) / img["width"], (y + h) / img["height"]]
            box = [round(v, 4) for v in box]
            truth.append({"label": label, "box": box, "required": area(box) >= REQUIRED_MIN_AREA})
        required = [t for t in truth if t["required"]]
        if not 1 <= len(required) <= 8 or len(truth) > 12:
            continue
        if not any(t["label"] in STREET for t in required):
            continue
        out.append((img, truth))
    return out


def detect(backend, image: Image.Image, min_score: float) -> list[dict]:
    tensor, ratio = preprocess(image, backend.input_size)
    dets = postprocess(backend.infer(tensor), ratio, image.size, backend.input_size, min_score)
    return [{"label": d.label, "score": d.score, "box": list(d.box)} for d in dets]


def passes_with_margin(backend, image: Image.Image, truth: list[dict]) -> bool:
    strict = evaluate(truth, detect(backend, image, MIN_SCORE + SCORE_MARGIN))
    loose = evaluate(truth, detect(backend, image, MIN_SCORE - SCORE_MARGIN))
    return not strict.missed and not loose.false_positives


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True, help="COCO instances_val2017.json")
    ap.add_argument("--model", type=Path, required=True, help="YOLOX ONNX model")
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "testdata")
    a = ap.parse_args()

    coco = json.loads(a.annotations.read_text())
    licenses = {lic["id"]: lic for lic in coco["licenses"]}
    pool = candidates(coco)
    random.Random(a.seed).shuffle(pool)
    print(f"{len(pool)} candidate images", file=sys.stderr)

    backend = OnnxRuntimeCpu(a.model)
    images_dir = a.out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels, tried = {}, 0
    for img, truth in pool:
        if len(labels) == a.count:
            break
        tried += 1
        data = urllib.request.urlopen(img["coco_url"], timeout=30).read()
        image = Image.open(io.BytesIO(data))
        if not passes_with_margin(backend, image, truth):
            continue
        frame_id = f"road_{len(labels) + 1:02d}"
        (images_dir / f"{frame_id}.jpg").write_bytes(data)
        labels[frame_id] = {
            "source": {
                "dataset": "COCO val2017",
                "coco_id": img["id"],
                "flickr_url": img["flickr_url"],
                "license": licenses[img["license"]]["name"],
                "license_url": licenses[img["license"]]["url"],
            },
            "width": img["width"],
            "height": img["height"],
            "objects": truth,
        }
        n_req = sum(t["required"] for t in truth)
        print(f"{frame_id}: coco {img['id']}, {n_req} required / {len(truth)} objects", file=sys.stderr)
    print(f"selected {len(labels)} of {tried} tried", file=sys.stderr)

    (a.out / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    rows = "\n".join(
        f"| `{fid}.jpg` | [COCO {v['source']['coco_id']}]({v['source']['flickr_url']}) "
        f"| [{v['source']['license']}]({v['source']['license_url']}) |"
        for fid, v in labels.items()
    )
    (a.out / "ATTRIBUTION.md").write_text(
        "# Test image attribution\n\n"
        "Images from the [COCO 2017 validation set](https://cocodataset.org) (originally from Flickr),\n"
        "all under the Creative Commons Attribution license; boxes from the COCO annotations\n"
        "(CC BY 4.0, COCO Consortium). Files renamed, otherwise unmodified.\n\n"
        "| File | Source | License |\n|---|---|---|\n" + rows + "\n"
    )
    return 0 if len(labels) == a.count else 1


if __name__ == "__main__":
    sys.exit(main())
