# All pipeline logic lives here; CI configuration only decides where and when targets run.
.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help
help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Create the dev environment (.venv, Python 3.12)
	$(UV) sync --python 3.12

.PHONY: lint
lint: ## Ruff lint + format check, OpenAPI spec validation
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run python tools/validate_contracts.py

.PHONY: format
format: ## Auto-format the code
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
