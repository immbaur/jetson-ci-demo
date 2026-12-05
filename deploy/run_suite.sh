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

cleanup() {
  "${compose[@]}" logs --no-color >"$report_dir/services.log" 2>&1 || true
  "${compose[@]}" down --remove-orphans >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [[ "${IMAGE_TAG:-local}" == "local" ]]; then
  "${compose[@]}" up -d --build --wait --wait-timeout 600
else
  "${compose[@]}" pull --quiet
  "${compose[@]}" up -d --wait --wait-timeout 600
fi

TARGET=$target REPORT_DIR=$report_dir uv run pytest tests -p no:cacheprovider \
  --junitxml="$report_dir/junit.xml" "$@"
