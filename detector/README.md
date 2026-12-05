# detector

The **system under test**: object detection on camera frames.

API: [`contracts/detector.yaml`](../contracts/detector.yaml)

One ONNX model, two inference backends behind the same interface:

| Backend | Runs on | Used in |
|---|---|---|
| `onnxruntime-cpu` | Any x86-64 / ARM64 machine | Unit tests, SIL |
| `tensorrt` | Jetson GPU (engine built on the device from the ONNX file, FP16) | HIL, system test |

Native TensorRT is used on the Jetson because the prebuilt ONNX Runtime for JetPack 7 has no
TensorRT execution provider (building it from source takes hours), and native TensorRT is
2–4x faster than ONNX Runtime's CUDA provider on the Orin.

Configuration (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `DETECTOR_BACKEND` | `onnxruntime-cpu` | `onnxruntime-cpu` or `tensorrt` |
| `DETECTOR_MODEL` | `/models/detector.onnx` | ONNX model file |
| `DETECTOR_ENGINE_CACHE` | `/cache` | Where built TensorRT engines are kept between runs |
| `DETECTOR_MIN_SCORE` | `0.5` | Default score threshold |
| `CAMERA_URL` | `http://camera:8001` | Camera service, for `POST /detect/camera` |
