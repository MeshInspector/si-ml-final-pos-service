import json
from unittest.mock import MagicMock, patch

import pytest

from app import model_registry as mr
from app.model_registry import (
    ModelInfo,
    RegistryError,
    UnknownModelError,
    load_registry,
    public_view,
    resolve_model,
)


_REGISTRY = [
    ModelInfo(
        model_id="pnnext_v2_aws",
        name="PNPP v2",
        description="legacy",
        deprecated=True,
        default=False,
        lambda_function_name="ml-tooth-positioning-test-pnnext_v2_aws-lambda",
    ),
    ModelInfo(
        model_id="pnnext_v8_v1_aws",
        name="PNPP v8.1",
        description="default",
        deprecated=False,
        default=True,
        lambda_function_name="ml-tooth-positioning-test-pnnext_v8_v1_aws-lambda",
    ),
]


# ---------- resolve_model ----------


def test_resolve_model_returns_explicit_match() -> None:
    m = resolve_model(_REGISTRY, "pnnext_v2_aws")
    assert m.model_id == "pnnext_v2_aws"
    assert m.lambda_function_name == "ml-tooth-positioning-test-pnnext_v2_aws-lambda"


def test_resolve_model_returns_default_when_id_missing() -> None:
    m = resolve_model(_REGISTRY, None)
    assert m.model_id == "pnnext_v8_v1_aws"
    assert m.default is True


def test_resolve_model_returns_default_when_id_blank() -> None:
    m = resolve_model(_REGISTRY, "   ")
    assert m.model_id == "pnnext_v8_v1_aws"


def test_resolve_model_strips_whitespace() -> None:
    m = resolve_model(_REGISTRY, "  pnnext_v2_aws  ")
    assert m.model_id == "pnnext_v2_aws"


def test_resolve_model_raises_on_unknown() -> None:
    with pytest.raises(UnknownModelError) as excinfo:
        resolve_model(_REGISTRY, "pnnext_v999")
    assert "pnnext_v999" in str(excinfo.value)
    assert "pnnext_v2_aws" in str(excinfo.value)
    assert "pnnext_v8_v1_aws" in str(excinfo.value)


# ---------- public_view ----------


def test_public_view_strips_internal_fields() -> None:
    view = public_view(_REGISTRY)
    assert len(view) == 2
    for entry in view:
        assert set(entry.keys()) == {"model_id", "name", "description", "deprecated", "default"}
        assert "lambda_function_name" not in entry
        assert "lambda_function_arn" not in entry


# ---------- load_registry (SSM-backed) ----------


def _mock_ssm_returning(value: str):
    """Build a boto3.client('ssm') mock whose get_parameter returns the given value."""
    client = MagicMock()
    client.get_parameter.return_value = {"Parameter": {"Value": value}}
    return client


def test_load_registry_fetches_from_ssm(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_REGISTRY_PARAM", "/services/ml-tooth-positioning/MODELS_REGISTRY")
    payload = json.dumps([
        {
            "model_id": "v1",
            "name": "V1",
            "description": "",
            "deprecated": False,
            "default": True,
            "lambda_function_name": "fn-v1",
        }
    ])
    fake_ssm = _mock_ssm_returning(payload)
    with patch.object(mr.boto3, "client", return_value=fake_ssm):
        registry = load_registry()
    assert len(registry) == 1
    assert registry[0].model_id == "v1"
    fake_ssm.get_parameter.assert_called_once_with(
        Name="/services/ml-tooth-positioning/MODELS_REGISTRY"
    )


def test_load_registry_raises_on_empty_env(monkeypatch) -> None:
    monkeypatch.delenv("MODEL_REGISTRY_PARAM", raising=False)
    with pytest.raises(RegistryError) as excinfo:
        load_registry()
    assert "MODEL_REGISTRY_PARAM" in str(excinfo.value)


def test_load_registry_raises_on_invalid_json(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_REGISTRY_PARAM", "/some/path")
    fake_ssm = _mock_ssm_returning("not-json")
    with patch.object(mr.boto3, "client", return_value=fake_ssm):
        with pytest.raises(RegistryError) as excinfo:
            load_registry()
    assert "JSON" in str(excinfo.value)


def test_load_registry_raises_on_no_default(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_REGISTRY_PARAM", "/some/path")
    payload = json.dumps([
        {
            "model_id": "v1",
            "name": "V1",
            "description": "",
            "deprecated": False,
            "default": False,
            "lambda_function_name": "fn-v1",
        }
    ])
    fake_ssm = _mock_ssm_returning(payload)
    with patch.object(mr.boto3, "client", return_value=fake_ssm):
        with pytest.raises(RegistryError) as excinfo:
            load_registry()
    assert "default" in str(excinfo.value)


def test_load_registry_raises_on_missing_required_field(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_REGISTRY_PARAM", "/some/path")
    payload = json.dumps([{"model_id": "v1"}])  # missing lambda_function_name
    fake_ssm = _mock_ssm_returning(payload)
    with patch.object(mr.boto3, "client", return_value=fake_ssm):
        with pytest.raises(RegistryError):
            load_registry()


def test_load_registry_raises_on_ssm_failure(monkeypatch) -> None:
    """Network/IAM failure during SSM GetParameter should surface as RegistryError."""
    from botocore.exceptions import ClientError

    monkeypatch.setenv("MODEL_REGISTRY_PARAM", "/some/path")
    fake_ssm = MagicMock()
    fake_ssm.get_parameter.side_effect = ClientError(
        {"Error": {"Code": "ParameterNotFound", "Message": "not found"}}, "GetParameter"
    )
    with patch.object(mr.boto3, "client", return_value=fake_ssm):
        with pytest.raises(RegistryError) as excinfo:
            load_registry()
    assert "GetParameter" in str(excinfo.value)
