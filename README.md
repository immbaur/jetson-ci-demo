# jetson-ci-demo

[![CI](https://github.com/immbaur/jetson-ci-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/immbaur/jetson-ci-demo/actions/workflows/ci.yml)

CI/CD for an edge AI service on an NVIDIA Jetson Orin, with **software-in-the-loop (SIL)**
and **hardware-in-the-loop (HIL)** testing in GitHub Actions.

Every change to the object-detection service is tested twice with the same test suite:
first in a simulated environment on GitHub's runners, then on the real Jetson hardware.

## The system

| Service | Role | What it does |
|---|---|---|
| [`camera`](camera/) | Environment | Serves frames: `replay` mode cycles through labeled test images, `live` mode reads the USB camera |
| [`detector`](detector/) | System under test | YOLOX-S object detection: ONNX Runtime on CPU (SIL) or native TensorRT FP16 on the Jetson GPU (HIL) |

```
             test suite (pytest)
         ┌───────┴────────────────┐
         ▼                        ▼
   camera ──frames──▶ detector ──detections──▶ compared to ground-truth labels
   (replay / live)    (system under test)
```

APIs: [`contracts/`](contracts/) (OpenAPI). Test data: 12 CC BY road scenes from COCO with human
annotations, see [`testdata/`](testdata/).

## Pipeline

```
push / PR
  ├─ lint + unit tests                       GitHub-hosted runner
  ├─ build arm64 images → GHCR               GitHub-hosted ARM runner
  │    camera · detector-cpu · detector-tensorrt, tagged with the commit SHA
  ├─ SIL: camera (replay) + detector (CPU) → test suite → report
  └─ HIL (main only, after approval, one job at a time)   self-hosted runner on the Jetson
         same images → camera (replay) + detector (TensorRT GPU) → test suite
         + latency budget + agreement with the SIL detections + Jetson telemetry → report
```

| Level | Where | Camera | Detector | Checks |
|---|---|---|---|---|
| Unit | GitHub | – | Functions directly | Pre/post-processing, API handling |
| SIL | GitHub | Replay | ONNX Runtime CPU | Contract, detections vs labels, error cases |
| HIL | Jetson | Replay | TensorRT GPU | Same tests + latency budget + agreement with SIL |
| System | Jetson | Live | TensorRT GPU | Planned: end to end, FPS, stability |

Each run's summary page shows per-image results, latency percentiles, CPU/GPU agreement and Jetson
power/GPU load; full reports are attached as artifacts.

Measured on the Orin Nano Super: TensorRT FP16 inference **~10 ms** per frame (CPU in SIL: ~110 ms),
detections within IoU 0.967 and score ±0.002 of the CPU reference.

## Running it

```bash
make setup        # dev environment (uv, Python 3.12)
make lint         # ruff + OpenAPI validation
make unit         # unit tests of both services
make sil          # SIL in Docker (builds images locally)
make sil-local    # SIL without Docker
make hil          # HIL, on the Jetson
make help         # all targets
```

The pipeline logic lives in these targets and the scripts in [`deploy/`](deploy/); the workflow in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) only decides where and when they run, so the CI
system can be swapped.

### Hardware runner setup (one time)

```bash
deploy/jetson/install_runner.sh
```

Registers the Jetson as a self-hosted runner under a dedicated `ghrunner` user (Docker, no sudo),
installs it as a service and enables the HIL job (repository variable `HIL_ENABLED`). Safety: HIL runs
only for code on `main`, waits for approval in the `hardware` environment, and workflows from outside
contributors need approval, so no stranger's pull request can run code on the device.

## Roadmap

1. **GitHub Actions** (current): SIL on GitHub-hosted runners, HIL on a self-hosted runner on the Jetson, deployed with Docker Compose.
2. **Kubernetes**: k3s + Helm on the Jetson as the deployment target.
3. **Jenkins**: the same pipeline on a central Jenkins, defined as code.

## Hardware

NVIDIA Jetson Orin Nano Super (8 GB), JetPack 7.2.1, CUDA 13.2, TensorRT 10.16, USB camera.
