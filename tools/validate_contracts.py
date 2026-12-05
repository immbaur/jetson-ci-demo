"""Validate every OpenAPI spec in contracts/ (structure, $refs, schema keywords)."""

import sys
from pathlib import Path

import yaml
from openapi_spec_validator import validate

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


def main() -> int:
    specs = sorted(CONTRACTS.glob("*.yaml"))
    if not specs:
        print("no specs found in contracts/", file=sys.stderr)
        return 1
    failed = 0
    for path in specs:
        try:
            validate(yaml.safe_load(path.read_text()))
            print(f"ok      {path.name}")
        except Exception as e:  # report every spec, not just the first failure
            failed += 1
            print(f"FAILED  {path.name}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
