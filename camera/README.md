# camera

The **environment** in SIL and HIL: serves camera frames to the detector and the tests.

API: [`contracts/camera.yaml`](../contracts/camera.yaml)

| Mode | Source | Used in |
|---|---|---|
| `replay` | Labeled test images from `testdata/images/`, in a fixed order | SIL, HIL |
| `live` | USB camera (`/dev/video0`) on the Jetson | System test |

Configuration (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA_MODE` | `replay` | `replay` or `live` |
| `CAMERA_REPLAY_DIR` | `/data/images` | Image folder for `replay` |
| `CAMERA_DEVICE` | `0` | Video device number for `live` |
| `CAMERA_SIZE` | `1280x720` | Capture resolution for `live` |

The same image is used in every stage; only the configuration changes.
