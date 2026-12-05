# All pipeline logic lives here; CI configuration only decides where and when targets run.
.DEFAULT_GOAL := help
UV ?= uv

# YOLOX-S, official ONNX export (Apache-2.0), pinned by hash
MODEL_URL    := https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
MODEL_SHA256 := c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063
MODEL        := models/yolox_s.onnx

.PHONY: help
help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Create the dev environment (.venv, Python 3.12)
	$(UV) sync --python 3.12

.PHONY: model
model: $(MODEL) ## Download the detection model (hash-checked)

$(MODEL):
	mkdir -p $(dir $@)
	curl -fsSL -o $@.tmp $(MODEL_URL)
	echo "$(MODEL_SHA256)  $@.tmp" | shasum -a 256 -c -
	mv $@.tmp $@

.PHONY: lint
lint: ## Ruff lint + format check, OpenAPI spec validation
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run python tools/validate_contracts.py

.PHONY: unit
unit: ## Unit tests of both services (no services running)
	$(UV) run pytest

.PHONY: sil
sil: ## SIL: camera (replay) + detector (CPU) in Docker, then the test suite
	deploy/run_suite.sh sil

.PHONY: sil-local
sil-local: model ## SIL without Docker: services as local processes
	deploy/run_local.sh

.PHONY: hil
hil: ## HIL (on the Jetson): camera (replay) + detector (TensorRT on GPU), then the test suite
	deploy/run_suite.sh hil

.PHONY: format
format: ## Auto-format the code
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
