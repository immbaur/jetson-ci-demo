# jetson-ci-demo

CI/CD for an edge AI service on an NVIDIA Jetson Orin, with **software-in-the-loop (SIL)**
and **hardware-in-the-loop (HIL)** testing in GitHub Actions.

Every change to the object-detection service is tested twice with the same test suite:
first in a simulated environment on GitHub's runners, then on the real Jetson hardware.

> Status: work in progress. See the roadmap below.

## The system

| Service | Role | What it does |
|---|---|---|
| `camera` | Environment | Serves frames: `replay` mode cycles through labeled test images, `live` mode reads the USB camera |
| `detector` | System under test | Object detection on a frame: ONNX Runtime on CPU (SIL) or TensorRT on the Jetson GPU (HIL) |

```
             test suite (pytest)
         ┌───────┴────────────────┐
         ▼                        ▼
   camera ──frames──▶ detector ──detections──▶ compared to ground-truth labels
   (replay / live)    (system under test)
```

## Pipeline

```
push / PR
  ├─ lint + unit tests                 GitHub-hosted runner
  ├─ build ARM64 images → GHCR         GitHub-hosted runner
  ├─ SIL: camera (replay) + detector (CPU) → test suite
  └─ HIL: needs approval, one job at a time      self-hosted runner on the Jetson
          deploy same images → preflight → test suite
          + CPU/GPU agreement + latency budget + telemetry → report
```

| Level | Where | Camera | Detector | Checks |
|---|---|---|---|---|
| Unit | GitHub | – | Functions directly | Pre/post-processing, API handling |
| SIL | GitHub | Replay | ONNX Runtime CPU | Detections vs labels, API contract, error cases |
| HIL | Jetson | Replay | TensorRT GPU | Same tests + SIL/HIL agreement + latency |
| System | Jetson | Live | TensorRT GPU | End to end, FPS, stability |

## Roadmap

1. **GitHub Actions** (current): SIL on GitHub-hosted runners, HIL on a self-hosted runner on the Jetson, deployed with Docker Compose.
2. **Kubernetes**: k3s + Helm on the Jetson as the deployment target.
3. **Jenkins**: the same pipeline on a central Jenkins, defined as code.

The pipeline logic lives in scripts (`make sil`, `make hil`); CI configuration only decides where and when they run, so the CI system can be swapped.

## Hardware

NVIDIA Jetson Orin Nano Super (8 GB), JetPack 7.2, CUDA 13.2, TensorRT 10, USB camera.
