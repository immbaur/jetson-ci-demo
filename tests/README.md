# tests

One test suite for every stage. The target is chosen by environment variables, so SIL and HIL
run identical tests against different deployments.

| Variable | Meaning |
|---|---|
| `TARGET` | `sil` or `hil` (enables target-specific checks, e.g. latency budget on `hil`) |
| `CAMERA_URL` | Camera service under test |
| `DETECTOR_URL` | Detector service under test |

Planned groups:

| Group | Checks |
|---|---|
| Contract | Responses match `contracts/*.yaml` |
| Detection | Detections on each test image match `testdata/labels.json` within tolerance |
| Robustness | Bad input, camera unavailable, timeouts |
| Performance (`hil`) | Latency budget, throughput |
| Agreement (`hil`) | TensorRT detections match the ONNX Runtime CPU reference |
