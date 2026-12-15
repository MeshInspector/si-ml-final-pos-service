import base64
import io
import json
import zipfile
from unittest.mock import patch

from botocore.exceptions import ClientError

from app import handler
from app.model_registry import ModelInfo


# ---------- Fixtures / helpers ----------


def _xyz_lines(count: int = 1024) -> str:
    return "\n".join(["0.1 0.2 0.3"] * count)


def _valid_zip_bytes() -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "bases.json",
            json.dumps(
                {
                    "1": {
                        "buccal": {"x": 0.1, "y": 0.2, "z": 0.3},
                        "occlusal": {"x": 1.0, "y": 1.0, "z": 1.0},
                        "origin": {"x": 2.0, "y": 2.0, "z": 2.0},
                    }
                }
            ),
        )
        archive.writestr("Crown_01.xyz", _xyz_lines())
    return data.getvalue()


def _json_event(
    zip_bytes: bytes | None = None,
    *,
    idempotency_key: str | None = "test-idemp-1",
    case_id: str | None = "case-001",
    model_id: str | None = None,
    locked_teeth=None,
    raw_body: str | None = None,
    content_type: str = "application/json",
    method: str = "POST",
) -> dict:
    if raw_body is not None:
        body = raw_body
    else:
        payload: dict = {}
        if zip_bytes is not None:
            payload["zip_bytes_b64"] = base64.b64encode(zip_bytes).decode("ascii")
        if idempotency_key is not None:
            payload["idempotency_key"] = idempotency_key
        if case_id is not None:
            payload["case_id"] = case_id
        if model_id is not None:
            payload["model_id"] = model_id
        if locked_teeth is not None:
            payload["locked_teeth"] = locked_teeth
        body = json.dumps(payload)
    return {
        "requestContext": {"http": {"method": method}, "requestId": "apigw-auto-id"},
        "headers": {"content-type": content_type},
        "body": body,
        "isBase64Encoded": False,
    }


def _set_env(monkeypatch) -> None:
    monkeypatch.setenv("INPUT_S3_BUCKET", "test-bucket")
    monkeypatch.setenv("DDB_TABLE_NAME", "test-ddb")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "2097152")
    monkeypatch.setenv("USE_MOCK_INFERENCE", "true")


# Fake multi-model registry — patched into handler.model_registry.REGISTRY by _set_registry().
# pnnext_v8_v1_aws is marked default (server picks it when client omits model_id).
_FAKE_REGISTRY = [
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


def _set_registry(monkeypatch, registry=None):
    monkeypatch.setattr(handler.model_registry, "REGISTRY", registry if registry is not None else _FAKE_REGISTRY)


def _mock_no_existing():
    """Default: no prior DDB record."""
    return patch.object(handler.ddb, "get_by_idempotency_key", return_value=None)


# ---------- Happy path / orchestration ----------


def test_handler_success(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip") as put_zip,
        patch.object(handler.ddb, "put_received") as put_received,
        patch.object(handler.result_store, "mark_processing") as mark_processing,
        patch.object(handler.result_store, "mark_completed") as mark_completed,
    ):
        response = handler.handler(_json_event(zip_bytes), None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["status"] == "COMPLETED"
    assert body["idempotency_key"] == "test-idemp-1"
    assert body["case_id"] == "case-001"
    assert body["prediction_id"].startswith("pred-")
    # Default model echoed in response when client omits model_id.
    assert body["model_id"] == "pnnext_v8_v1_aws"
    put_zip.assert_called_once()
    put_received.assert_called_once()
    mark_processing.assert_called_once()
    mark_completed.assert_called_once()
    assert mark_completed.call_args.kwargs["prediction_id"].startswith("pred-")


def test_handler_uses_real_inference_when_mock_disabled(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    monkeypatch.setenv("USE_MOCK_INFERENCE", "false")
    zip_bytes = _valid_zip_bytes()
    fake_result = {
        "model_id": "pnnext_v8_v1_aws",
        "adapter": "pnnext_v8_v1_aws",
        "output_rotation_mode": "matrix",
        "teeth": {"01": {"Name": "MeshLib Transform", "UniformScale": True, "XF": {"A": {"rowX": {"x": 1, "y": 0, "z": 0}, "rowY": {"x": 0, "y": 1, "z": 0}, "rowZ": {"x": 0, "y": 0, "z": 1}}, "b": {"x": 0, "y": 0, "z": 0}}}},
    }
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed") as mark_completed,
        patch("app.handler.RealInferenceService.run_inference", return_value=fake_result),
    ):
        response = handler.handler(_json_event(zip_bytes), None)

    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    result = body["result"]
    assert result["adapter"] == "pnnext_v8_v1_aws"
    assert "teeth" in result
    assert body["case_id"] == "case-001"
    assert body["model_id"] == "pnnext_v8_v1_aws"
    mark_completed.assert_called_once()


def test_handler_passes_raw_zip_bytes_to_inference(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    monkeypatch.setenv("USE_MOCK_INFERENCE", "false")
    zip_bytes = _valid_zip_bytes()
    fake_result = {"model_id": "pnnext_v8_v1_aws", "adapter": "pnnext_v8_v1_aws", "output_rotation_mode": "matrix", "teeth": {}}

    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
        patch("app.handler.RealInferenceService.run_inference", return_value=fake_result) as run_inference,
    ):
        response = handler.handler(_json_event(zip_bytes), None)

    assert response["statusCode"] == 200
    assert run_inference.call_count == 1
    assert run_inference.call_args.kwargs["request_body"] == zip_bytes


def test_handler_passes_locked_teeth_to_inference(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    monkeypatch.setenv("USE_MOCK_INFERENCE", "false")
    zip_bytes = _valid_zip_bytes()
    fake_result = {"model_id": "pnnext_v8_v1_aws", "adapter": "pnnext_v8_v1_aws", "output_rotation_mode": "matrix", "teeth": {}}

    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
        patch("app.handler.RealInferenceService.run_inference", return_value=fake_result) as run_inference,
    ):
        response = handler.handler(_json_event(zip_bytes, locked_teeth=["4", "18"]), None)

    assert response["statusCode"] == 200
    assert run_inference.call_count == 1
    assert run_inference.call_args.kwargs["locked_teeth"] == ["4", "18"]
    assert run_inference.call_args.kwargs["locked_teeth_was_provided"] is True


# ---------- Model selection ----------


def test_handler_routes_to_specific_model_when_model_id_provided(monkeypatch) -> None:
    """Client-supplied model_id picks that variant's Lambda function name."""
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    monkeypatch.setenv("USE_MOCK_INFERENCE", "false")
    zip_bytes = _valid_zip_bytes()

    captured: dict = {}

    def fake_init(self, *, model_version, worker_lambda_name):  # mimic RealInferenceService.__init__
        captured["worker_lambda_name"] = worker_lambda_name
        captured["model_version"] = model_version
        self.model_version = model_version
        self.worker_lambda_name = worker_lambda_name
        self._lambda_client = None

    fake_result = {"model_id": "pnnext_v2_aws", "adapter": "pnnext_v2_aws", "output_rotation_mode": "matrix", "teeth": {}}
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
        patch.object(handler.RealInferenceService, "__init__", fake_init),
        patch.object(handler.RealInferenceService, "run_inference", return_value=fake_result),
    ):
        response = handler.handler(_json_event(zip_bytes, model_id="pnnext_v2_aws"), None)

    assert response["statusCode"] == 200
    assert captured["worker_lambda_name"] == "ml-tooth-positioning-test-pnnext_v2_aws-lambda"
    assert captured["model_version"] == "pnnext_v2_aws"
    body = json.loads(response["body"])
    assert body["model_id"] == "pnnext_v2_aws"


def test_handler_falls_back_to_default_when_model_id_missing(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    monkeypatch.setenv("USE_MOCK_INFERENCE", "false")
    zip_bytes = _valid_zip_bytes()

    captured: dict = {}

    def fake_init(self, *, model_version, worker_lambda_name):
        captured["worker_lambda_name"] = worker_lambda_name
        self.model_version = model_version
        self.worker_lambda_name = worker_lambda_name
        self._lambda_client = None

    fake_result = {"model_id": "pnnext_v8_v1_aws", "adapter": "pnnext_v8_v1_aws", "output_rotation_mode": "matrix", "teeth": {}}
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
        patch.object(handler.RealInferenceService, "__init__", fake_init),
        patch.object(handler.RealInferenceService, "run_inference", return_value=fake_result),
    ):
        response = handler.handler(_json_event(zip_bytes), None)

    assert response["statusCode"] == 200
    # Default in _FAKE_REGISTRY is pnnext_v8_v1_aws
    assert captured["worker_lambda_name"] == "ml-tooth-positioning-test-pnnext_v8_v1_aws-lambda"


def test_handler_rejects_unknown_model_id(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.ddb, "put_rejected") as put_rejected,
    ):
        response = handler.handler(_json_event(zip_bytes, model_id="pnnext_v999"), None)
    assert response["statusCode"] == 400
    body = json.loads(response["body"])
    assert body["error"]["code"] == "invalid_model_id"
    assert "pnnext_v999" in body["error"]["message"]
    put_rejected.assert_called_once()


def test_handler_rejects_model_id_with_invalid_chars(monkeypatch) -> None:
    """Pydantic regex catches bad chars before model_registry sees the value."""
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(
            _json_event(raw_body=json.dumps({"zip_bytes_b64": "abc", "model_id": "has spaces"})),
            None,
        )
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_schema"


def test_get_models_endpoint(monkeypatch) -> None:
    """GET /v1/predictions/final-position/models returns the public registry view (no Lambda name/arn leakage)."""
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    event = {
        "requestContext": {"http": {"method": "GET", "path": "/v1/predictions/final-position/models"}},
        "headers": {},
    }
    response = handler.handler(event, None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert "models" in body
    ids = [m["model_id"] for m in body["models"]]
    assert ids == ["pnnext_v2_aws", "pnnext_v8_v1_aws"]
    # No leakage of internal fields
    for m in body["models"]:
        assert "lambda_function_name" not in m
        assert "lambda_function_arn" not in m
    # Default flag preserved
    defaults = [m for m in body["models"] if m["default"]]
    assert len(defaults) == 1
    assert defaults[0]["model_id"] == "pnnext_v8_v1_aws"
    # Deprecated flag preserved
    deprecated = [m for m in body["models"] if m["deprecated"]]
    assert len(deprecated) == 1
    assert deprecated[0]["model_id"] == "pnnext_v2_aws"


# ---------- Error / edge cases ----------


def test_handler_rejects_non_json_content_type(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(_json_event(_valid_zip_bytes(), content_type="application/zip"), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_content_type"


def test_handler_rejects_non_json_body(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(_json_event(raw_body="not-a-json"), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_json"


def test_handler_rejects_missing_zip_bytes_b64(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(_json_event(raw_body=json.dumps({"case_id": "c1"})), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_schema"


def test_handler_rejects_too_long_idempotency_key(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    too_long = "a" * 256
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(
            _json_event(raw_body=json.dumps({"zip_bytes_b64": "abc", "idempotency_key": too_long})),
            None,
        )
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_schema"


def test_handler_rejects_idempotency_key_with_invalid_chars(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(
            _json_event(raw_body=json.dumps({"zip_bytes_b64": "abc", "idempotency_key": "has spaces and / slash"})),
            None,
        )
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_schema"


def test_handler_accepts_sha256_hex_idempotency_key(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    sha256_hex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
    ):
        response = handler.handler(_json_event(zip_bytes, idempotency_key=sha256_hex), None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["idempotency_key"] == sha256_hex


def test_handler_accepts_base64_urlsafe_idempotency_key(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    urlsafe_b64 = "47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU"
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
    ):
        response = handler.handler(_json_event(zip_bytes, idempotency_key=urlsafe_b64), None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["idempotency_key"] == urlsafe_b64


def test_handler_rejects_standard_base64_idempotency_key(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    standard_b64 = "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(
            _json_event(raw_body=json.dumps({"zip_bytes_b64": "abc", "idempotency_key": standard_b64})),
            None,
        )
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_schema"


def test_handler_accepts_exactly_255_chars_idempotency_key(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    max_len_key = "a" * 255
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
    ):
        response = handler.handler(_json_event(zip_bytes, idempotency_key=max_len_key), None)
    assert response["statusCode"] == 200


def test_handler_rejects_invalid_base64(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with (
        _mock_no_existing(),
        patch.object(handler.ddb, "put_rejected") as put_rejected,
    ):
        response = handler.handler(_json_event(raw_body=json.dumps({"zip_bytes_b64": "@@@not-valid@@@"})), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "invalid_body_base64"


def test_handler_rejects_empty_body(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler(_json_event(raw_body=""), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "empty_body"


def test_handler_rejects_non_post_unknown_path(monkeypatch) -> None:
    """GET on a non-/models path is method_not_allowed."""
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with patch.object(handler.ddb, "put_rejected") as put_rejected:
        response = handler.handler({"requestContext": {"http": {"method": "GET", "path": "/v1/some/other"}}, "headers": {}}, None)
    assert response["statusCode"] == 405
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["code"] == "method_not_allowed"


def test_handler_rejects_bad_zip(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    with (
        _mock_no_existing(),
        patch.object(handler.ddb, "put_rejected") as put_rejected,
    ):
        response = handler.handler(_json_event(b"not-a-zip"), None)
    assert response["statusCode"] == 400
    put_rejected.assert_called_once()
    assert put_rejected.call_args.kwargs["idempotency_key"] == "test-idemp-1"


def test_handler_generates_server_side_uuid_when_body_missing_idempotency_key(monkeypatch) -> None:
    """When client doesn't supply idempotency_key, server MUST generate a fresh UUID."""
    import uuid as _uuid
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    zip_bytes = _valid_zip_bytes()
    with (
        _mock_no_existing(),
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received"),
        patch.object(handler.result_store, "mark_processing"),
        patch.object(handler.result_store, "mark_completed"),
    ):
        response = handler.handler(_json_event(zip_bytes, idempotency_key=None), None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    key = body["idempotency_key"]
    assert key != "apigw-auto-id"
    _uuid.UUID(key)


# ---------- Idempotent replay ----------


def test_handler_replays_completed_result(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    existing = {
        "idempotency_key": "test-idemp-1",
        "status": "COMPLETED",
        "prediction_id": "pred-original-abc",
        "status_code": 200,
        "metadata": {"case_id": "case-001", "model_id": "pnnext_v8_v1_aws"},
        "result_inline": {
            "model_id": "pnnext_v8_v1_aws",
            "adapter": "pnnext_v8_v1_aws",
            "output_rotation_mode": "matrix",
            "teeth": {},
        },
    }
    with (
        patch.object(handler.ddb, "get_by_idempotency_key", return_value=existing) as get_item,
        patch.object(handler.storage, "upload_input_zip") as put_zip,
        patch.object(handler.ddb, "put_received") as put_received,
        patch.object(handler.result_store, "mark_completed") as mark_completed,
    ):
        response = handler.handler(_json_event(_valid_zip_bytes()), None)

    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["status"] == "COMPLETED"
    assert body["idempotency_key"] == "test-idemp-1"
    assert body["prediction_id"] == "pred-original-abc"
    assert body["case_id"] == "case-001"
    assert body["model_id"] == "pnnext_v8_v1_aws"
    get_item.assert_called_once()
    put_zip.assert_not_called()
    put_received.assert_not_called()
    mark_completed.assert_not_called()


def test_handler_returns_202_when_processing(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    existing = {"idempotency_key": "test-idemp-1", "status": "PROCESSING", "metadata": {"case_id": "c1", "model_id": "pnnext_v8_v1_aws"}}
    with patch.object(handler.ddb, "get_by_idempotency_key", return_value=existing):
        response = handler.handler(_json_event(_valid_zip_bytes()), None)
    assert response["statusCode"] == 202
    body = json.loads(response["body"])
    assert body["status"] == "PROCESSING"
    assert body["idempotency_key"] == "test-idemp-1"
    assert body["case_id"] == "c1"
    assert body["model_id"] == "pnnext_v8_v1_aws"


def test_handler_replays_rejected_with_original_error(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    existing = {
        "idempotency_key": "test-idemp-1",
        "status": "REJECTED",
        "status_code": 400,
        "error_code": "xyz_wrong_point_count",
        "error_message": "expected 1024 points, got 500",
    }
    with patch.object(handler.ddb, "get_by_idempotency_key", return_value=existing):
        response = handler.handler(_json_event(_valid_zip_bytes()), None)
    assert response["statusCode"] == 400
    body = json.loads(response["body"])
    assert body["status"] == "FAILED"
    assert body["error"]["code"] == "xyz_wrong_point_count"


def test_handler_replays_failed_with_500(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    existing = {
        "idempotency_key": "test-idemp-1",
        "status": "FAILED",
        "status_code": 500,
        "error_code": "internal_error",
        "error_message": "boom",
    }
    with patch.object(handler.ddb, "get_by_idempotency_key", return_value=existing):
        response = handler.handler(_json_event(_valid_zip_bytes()), None)
    assert response["statusCode"] == 500
    body = json.loads(response["body"])
    assert body["error"]["code"] == "internal_error"


def test_handler_race_returns_replayed_result_on_put_received_ccfe(monkeypatch) -> None:
    _set_env(monkeypatch)
    _set_registry(monkeypatch)
    completed = {
        "idempotency_key": "test-idemp-1",
        "status": "COMPLETED",
        "prediction_id": "pred-racer-xyz",
        "status_code": 200,
        "metadata": {"case_id": "case-001", "model_id": "pnnext_v8_v1_aws"},
        "result_inline": {"model_id": "pnnext_v8_v1_aws", "adapter": "pnnext_v8_v1_aws", "output_rotation_mode": "matrix", "teeth": {}},
    }
    ccfe = ClientError({"Error": {"Code": "ConditionalCheckFailedException", "Message": "x"}}, "PutItem")
    with (
        patch.object(handler.ddb, "get_by_idempotency_key", side_effect=[None, completed]) as get_item,
        patch.object(handler.storage, "upload_input_zip"),
        patch.object(handler.ddb, "put_received", side_effect=ccfe),
    ):
        response = handler.handler(_json_event(_valid_zip_bytes()), None)

    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["prediction_id"] == "pred-racer-xyz"
    assert get_item.call_count == 2


# ---------- Low-level DDB helpers ----------


def test_put_rejected_writes_rejected_status(monkeypatch) -> None:
    from app import ddb

    class _FakeTable:
        def __init__(self) -> None:
            self.item = None

        def put_item(self, Item):
            self.item = Item

    class _FakeResource:
        def __init__(self, table: _FakeTable) -> None:
            self._table = table

        def Table(self, _name: str):
            return self._table

    table = _FakeTable()
    monkeypatch.setattr("boto3.resource", lambda _service: _FakeResource(table))
    ddb.put_rejected(
        table_name="tbl",
        idempotency_key="r1",
        code="bad_request",
        message="bad",
        metadata={"case_id": "c1"},
        status_code=400,
    )
    assert table.item["status"] == "REJECTED"
    assert table.item["status_code"] == 400
    assert table.item["idempotency_key"] == "r1"


def test_update_status_requires_existing_item(monkeypatch) -> None:
    from app import ddb

    class _FakeTable:
        def __init__(self) -> None:
            self.kwargs = None

        def update_item(self, **kwargs):
            self.kwargs = kwargs

    class _FakeResource:
        def __init__(self, table: _FakeTable) -> None:
            self._table = table

        def Table(self, _name: str):
            return self._table

    table = _FakeTable()
    monkeypatch.setattr("boto3.resource", lambda _service: _FakeResource(table))
    ddb.update_status(table_name="tbl", idempotency_key="r1", status="PROCESSING")
    assert table.kwargs["ConditionExpression"] == "attribute_exists(idempotency_key)"
