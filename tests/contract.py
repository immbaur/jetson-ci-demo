"""Validate JSON responses against the schemas in contracts/*.yaml."""

from functools import cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


@cache
def _registry(service: str) -> Registry:
    spec = yaml.safe_load((CONTRACTS / f"{service}.yaml").read_text())
    return Registry().with_resource(f"urn:{service}", Resource(contents=spec, specification=DRAFT202012))


def validate(service: str, schema: str, instance) -> None:
    """Raise jsonschema.ValidationError if instance does not match components/schemas/<schema>."""
    ref = {"$ref": f"urn:{service}#/components/schemas/{schema}"}
    Draft202012Validator(ref, registry=_registry(service)).validate(instance)
