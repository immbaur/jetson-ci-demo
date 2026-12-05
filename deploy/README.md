# deploy

How the services are started in each stage.

| File (planned) | Stage | Runs on |
|---|---|---|
| `sil.yml` | SIL: camera in `replay`, detector on `onnxruntime-cpu` | GitHub-hosted runner, or locally |
| `hil.yml` | HIL: camera in `replay`, detector on `tensorrt` with GPU access | Jetson (self-hosted runner) |
| `system.yml` | System test: camera in `live`, detector on `tensorrt` | Jetson |

All stages use the same images from GHCR, tagged with the commit SHA.
