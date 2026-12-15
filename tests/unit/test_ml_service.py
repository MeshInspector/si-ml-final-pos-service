import base64
import io
import json
from unittest.mock import patch

import pytest

from app.ml_service import RealInferenceService


_OK_WORKER_PAYLOAD = {
    "model_id": "m1",
    "adapter": "pnnext_v2_aws",
    "output_rotation_mode": "matrix",
    "teeth": {
        "01": {
            "Name": "MeshLib Transform",
            "UniformScale": True,
            "XF": {
                "A": {
                    "rowX": {"x": 1.0, "y": 0.0, "z": 0.0},
                    "rowY": {"x": 0.0, "y": 1.0, "z": 0.0},
                    "rowZ": {"x": 0.0, "y": 0.0, "z": 1.0},
                },
                "b": {"x": 0.0, "y": 0.0, "z": 0.0},
            },
        }
    },
}


def test_real_inference_service_invokes_worker_lambda_with_zip_payload() -> None:
    class _FakeLambdaClient:
        def __init__(self) -> None:
            self.kwargs = None

        def invoke(self, **kwargs):
            self.kwargs = kwargs
            return {"Payload": io.BytesIO(json.dumps(_OK_WORKER_PAYLOAD).encode("utf-8"))}

    fake_client = _FakeLambdaClient()
    with patch("app.ml_service.boto3.client", return_value=fake_client):
        svc = RealInferenceService(model_version="v1", worker_lambda_name="ml-worker")
        result = svc.run_inference(metadata={"case_id": "case-1"}, request_body=b"zip-bytes")

    assert result["model_id"] == "m1"
    assert result["adapter"] == "pnnext_v2_aws"
    assert "teeth" in result
    # enrichment moved to envelope — worker payload is returned as-is
    assert "case_id" not in result
    assert "prediction_id" not in result
    sent_payload = json.loads(fake_client.kwargs["Payload"].decode("utf-8"))
    assert sent_payload["zip_bytes_b64"] == base64.b64encode(b"zip-bytes").decode("ascii")
    assert sent_payload["model_version"] == "v1"
    assert sent_payload["metadata"] == {"case_id": "case-1"}


def test_real_inference_service_forwards_locked_teeth_when_provided() -> None:
    class _FakeLambdaClient:
        def __init__(self) -> None:
            self.kwargs = None

        def invoke(self, **kwargs):
            self.kwargs = kwargs
            return {"Payload": io.BytesIO(json.dumps(_OK_WORKER_PAYLOAD).encode("utf-8"))}

    fake_client = _FakeLambdaClient()
    with patch("app.ml_service.boto3.client", return_value=fake_client):
        svc = RealInferenceService(model_version="v1", worker_lambda_name="ml-worker")
        svc.run_inference(
            metadata={"case_id": "case-1"},
            request_body=b"zip-bytes",
            locked_teeth=["4", "18"],
            locked_teeth_was_provided=True,
        )

    sent_payload = json.loads(fake_client.kwargs["Payload"].decode("utf-8"))
    assert sent_payload["locked_teeth"] == ["4", "18"]


def test_real_inference_service_raises_on_worker_function_error() -> None:
    class _FakeLambdaClient:
        def invoke(self, **kwargs):
            _ = kwargs
            return {
                "FunctionError": "Unhandled",
                "Payload": io.BytesIO(json.dumps({"errorMessage": "boom"}).encode("utf-8")),
            }

    with patch("app.ml_service.boto3.client", return_value=_FakeLambdaClient()):
        svc = RealInferenceService(model_version="v1", worker_lambda_name="ml-worker")
        with pytest.raises(RuntimeError):
            svc.run_inference(metadata=None, request_body=b"zip-bytes")


def test_real_inference_service_raises_on_worker_error_payload() -> None:
    class _FakeLambdaClient:
        def invoke(self, **kwargs):
            _ = kwargs
            return {
                "Payload": io.BytesIO(
                    json.dumps({"error": {"type": "ClientInputError", "message": "bad input"}}).encode("utf-8")
                )
            }

    with patch("app.ml_service.boto3.client", return_value=_FakeLambdaClient()):
        svc = RealInferenceService(model_version="v1", worker_lambda_name="ml-worker")
        with pytest.raises(RuntimeError, match="ClientInputError"):
            svc.run_inference(metadata=None, request_body=b"zip-bytes")


def test_real_inference_service_raises_on_missing_teeth_field() -> None:
    class _FakeLambdaClient:
        def invoke(self, **kwargs):
            _ = kwargs
            return {"Payload": io.BytesIO(json.dumps({"model_id": "m1"}).encode("utf-8"))}

    with patch("app.ml_service.boto3.client", return_value=_FakeLambdaClient()):
        svc = RealInferenceService(model_version="v1", worker_lambda_name="ml-worker")
        with pytest.raises(RuntimeError, match="teeth"):
            svc.run_inference(metadata=None, request_body=b"zip-bytes")
