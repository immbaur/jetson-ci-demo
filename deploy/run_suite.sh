#!/usr/bin/env bash
# Start a deployment, run the SIL/HIL suite against it, always tear it down.
#   deploy/run_suite.sh <sil|hil> [extra pytest args]
# Env: IMAGE_TAG (default local = build images here), REPORT_DIR, REFERENCE_DETECTIONS
set -euo pipefail
target=${1:?usage: run_suite.sh <sil|hil> [pytest args]}
shift
cd "$(dirname "$0")/.."
compose=(docker compose -f "deploy/${target}.yml")
report_dir=${REPORT_DIR:-reports/${target}}
mkdir -p "$report_dir"
telemetry_pid=

cleanup() {
  [[ -n "$telemetry_pid" ]] && kill "$telemetry_pid" 2>/dev/null || true
  "${compose[@]}" logs --no-color >"$report_dir/services.log" 2>&1 || true
  "${compose[@]}" down --remove-orphans >/dev/null 2>&1 || true
  if [[ -s "$report_dir/tegrastats.log" && -f "$report_dir/summary.md" ]]; then
    python3 tools/tegrastats_summary.py "$report_dir/tegrastats.log" >>"$report_dir/summary.md" || true
  fi
}
trap cleanup EXIT

if [[ "$target" == "hil" ]]; then
  mkdir -p "${ENGINE_CACHE:-$HOME/.cache/jetson-ci-demo/engines}"
fi

if [[ "${IMAGE_TAG:-local}" == "local" ]]; then
  "${compose[@]}" up -d --build --wait --wait-timeout 900
else
  "${compose[@]}" pull --quiet
  "${compose[@]}" up -d --wait --wait-timeout 900
fi

# Jetson telemetry (power, GPU load, temperatures) while the suite runs.
if [[ "$target" == "hil" ]] && command -v tegrastats >/dev/null; then
  tegrastats --interval 500 >"$report_dir/tegrastats.log" 2>&1 &
  telemetry_pid=$!
fi

TARGET=$target REPORT_DIR=$report_dir uv run pytest tests -p no:cacheprovider \
  --junitxml="$report_dir/junit.xml" "$@"
