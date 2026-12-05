# Demo storyline: why both SIL and HIL

Three changes that show what each stage catches. HIL only runs on `main`, so each scenario is pushed
to `main`, shown, then reverted (`git revert`).

## 1. Logic bug: SIL fails, the hardware is never touched

Swap two class names in `detector/detector_app/yolox.py` (e.g. `"car"` ↔ `"truck"`).

- Unit tests pass (they don't check the label table).
- **SIL fails**: every car in the test set is now reported as a truck, so required objects are
  "missed" and trucks show up as false positives.
- HIL never starts: the job needs SIL to pass.

Message: the cheap stage catches functional bugs in minutes, without occupying the hardware.

## 2. Too slow for the device: SIL passes, HIL fails

Switch the model to YOLOX-L in `detector/Dockerfile`: `yolox_l.onnx`, checksum
`7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411`.

- **SIL passes**: the bigger model still detects everything in the test set (verified on CPU,
  ~540 ms per frame on a laptop); SIL does not judge timing.
- **HIL fails** on the latency budget (expected, not yet measured): YOLOX-L needs about 5x the compute of
  YOLOX-S, so inference should land around 50 ms, far above the 20 ms budget. The first HIL run with a
  new model also builds a new TensorRT engine, which takes several minutes.

Message: only the real hardware shows whether a change fits the device. This is why HIL exists.

## 3. Clean change: everything green

Any harmless improvement, e.g. a refactoring in the post-processing.

- SIL and HIL pass; the HIL summary shows latency, CPU/GPU agreement and power on the real device.

## Things to point out during the demo

- The same test suite runs in both stages; only the deployment behind the URLs differs.
- HIL deploys the exact images that SIL tested (tagged with the commit SHA).
- The **Approve** button before HIL: access to shared test hardware is gated.
- Reports on the run summary page and as artifacts (JUnit XML, detections, telemetry, service logs).
