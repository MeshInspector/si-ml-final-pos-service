"""
Multi-model registry for the api-lambda.

The registry is published as an SSM Parameter by the ml-tooth-positioning terraform
stack (see ADR-001). On Lambda cold start we read the parameter via boto3, parse the
JSON list, and cache it as the module-level REGISTRY constant for the rest of the
container's lifetime. Adding/removing model variants on the ml-tooth-positioning side
does NOT require redeploying api-lambda — the next cold start picks up the change.

Each registry entry tells the api-lambda:
  - which `model_id` (variant key) the client may request,
  - which Lambda function name to invoke for that variant,
  - human-friendly name/description for the GET /v1/predictions/final-position/models endpoint,
  - whether the variant is the default (used when client doesn't supply model_id),
  - whether the variant is deprecated (still callable; flagged in the listing).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    name: str
    description: str
    deprecated: bool
    default: bool
    lambda_function_name: str


class RegistryError(Exception):
    """Configuration-level error reading/parsing MODEL_REGISTRY_PARAM (server fault, not client)."""


class UnknownModelError(ValueError):
    """Client requested a model_id that is not in the registry (client fault, 400)."""


def _fetch_ssm_param(name: str) -> str:
    """Read an SSM Parameter String value. Raises RegistryError on any failure."""
    try:
        client = boto3.client("ssm")
        resp = client.get_parameter(Name=name)
    except (ClientError, BotoCoreError) as exc:
        raise RegistryError(f"SSM GetParameter('{name}') failed: {exc}") from exc
    return str(resp["Parameter"]["Value"])


def _parse_registry_json(raw: str, source: str) -> list[ModelInfo]:
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{source} is not valid JSON: {exc.msg}") from exc
    if not isinstance(items, list) or not items:
        raise RegistryError(f"{source} must be a non-empty JSON array of objects.")
    registry: list[ModelInfo] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise RegistryError(f"{source}[{idx}] is not an object.")
        try:
            registry.append(
                ModelInfo(
                    model_id=str(item["model_id"]),
                    name=str(item.get("name", item["model_id"])),
                    description=str(item.get("description", "")),
                    deprecated=bool(item.get("deprecated", False)),
                    default=bool(item.get("default", False)),
                    lambda_function_name=str(item["lambda_function_name"]),
                )
            )
        except KeyError as exc:
            raise RegistryError(f"{source}[{idx}] is missing required field: {exc}") from exc
    if not any(m.default for m in registry):
        raise RegistryError(f"{source} has no entry with default=true.")
    return registry


def load_registry(env_var: str = "MODEL_REGISTRY_PARAM") -> list[ModelInfo]:
    """Fetch and parse the registry from the SSM Parameter named by `${env_var}`."""
    param_name = os.environ.get(env_var, "").strip()
    if not param_name:
        raise RegistryError(
            f"{env_var} env var is empty. Terraform should populate it with the SSM "
            "Parameter path /services/<ml-worker-service>/MODELS_REGISTRY."
        )
    raw = _fetch_ssm_param(param_name)
    return _parse_registry_json(raw, source=f"SSM:{param_name}")


def resolve_model(registry: list[ModelInfo], model_id: str | None) -> ModelInfo:
    """Pick a ModelInfo for the request. If model_id is None/empty → default.
    If model_id is provided but not in registry → UnknownModelError (maps to HTTP 400)."""
    if model_id and model_id.strip():
        normalized = model_id.strip()
        match = next((m for m in registry if m.model_id == normalized), None)
        if match is None:
            available = ", ".join(m.model_id for m in registry)
            raise UnknownModelError(
                f"Unknown model_id '{normalized}'. Available: {available}"
            )
        return match
    default = next((m for m in registry if m.default), None)
    if default is None:
        raise RegistryError("Registry has no default model.")
    return default


def public_view(registry: list[ModelInfo]) -> list[dict[str, Any]]:
    """Strip internal fields (lambda_function_name) for the GET /models response."""
    return [
        {
            "model_id": m.model_id,
            "name": m.name,
            "description": m.description,
            "deprecated": m.deprecated,
            "default": m.default,
        }
        for m in registry
    ]


# Module-level cache, loaded on cold start.
# In tests the REGISTRY attribute is patched directly via monkeypatch.
try:
    REGISTRY: list[ModelInfo] = load_registry()
except Exception as _exc:  # noqa: BLE001 — defensive: bare boto3 errors at import shouldn't crash module load
    logging.getLogger(__name__).warning(
        "model_registry: import-time load failed (%s: %s); REGISTRY=[] until next cold start.",
        type(_exc).__name__,
        _exc,
    )
    REGISTRY = []
