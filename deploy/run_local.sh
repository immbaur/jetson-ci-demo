#!/usr/bin/env bash
# SIL without Docker: both services as local processes from the dev venv, then the suite.
# Handy on a laptop without Docker; CI uses deploy/run_suite.sh with containers.
set -euo pipefail
cd "$(dirname "$0")/.."
report_dir=${REPORT_DIR:-reports/sil}
mkdir -p "$report_dir"

CAMERA_MODE=replay CAMERA_REPLAY_DIR=testdata/images \
  uv run uvicorn --app-dir camera camera_app.main:app --port 8001 >"$report_dir/camera.log" 2>&1 &
camera=$!
DETECTOR_BACKEND=onnxruntime-cpu DETECTOR_MODEL=models/yolox_s.onnx CAMERA_URL=http://localhost:8001 \
  uv run uvicorn --app-dir detector detector_app.main:app --port 8002 >"$report_dir/detector.log" 2>&1 &
detector=$!
trap 'kill $camera $detector 2>/dev/null || true' EXIT

TARGET=sil REPORT_DIR=$report_dir uv run pytest tests -p no:cacheprovider --junitxml="$report_dir/junit.xml" "$@"
