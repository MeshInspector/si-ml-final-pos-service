import json
import base64
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol

import boto3


logger = logging.getLogger(__name__)


class InferenceService(Protocol):
    def run_inference(
        self,
        metadata: dict[str, Any] | None,
        request_body: bytes | None,
        locked_teeth: list[int | str] | None = None,
        locked_teeth_was_provided: bool = False,
    ) -> dict[str, Any]:
        ...


class MockInferenceService:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version
        response_path = Path(__file__).resolve().parent.parent / "default-response.json"
        self._default_response = json.loads(response_path.read_text(encoding="utf-8"))

    def run_inference(
        self,
        metadata: dict[str, Any] | None,
        request_body: bytes | None,
        locked_teeth: list[int | str] | None = None,
        locked_teeth_was_provided: bool = False,
    ) -> dict[str, Any]:
        _ = request_body
        _ = metadata
        _ = locked_teeth
        _ = locked_teeth_was_provided
        return deepcopy(self._default_response)


class RealInferenceService:
    def __init__(self, model_version: str, worker_lambda_name: str) -> None:
        self.model_version = model_version
        self.worker_lambda_name = worker_lambda_name
        self._lambda_client = None

    def run_inference(
        self,
        metadata: dict[str, Any] | None,
        request_body: bytes | None,
        locked_teeth: list[int | str] | None = None,
        locked_teeth_was_provided: bool = False,
    ) -> dict[str, Any]:
        if request_body is None:
            raise ValueError("request_body is required")

        invoke_payload: dict[str, Any] = {
            "zip_bytes_b64": base64.b64encode(request_body).decode("ascii"),
            # variant key (e.g. "pnnext_v8_v1_aws"). Echoed so we can sanity-check
            # the worker's response against what we asked for — see drift check below.
            "model_version": self.model_version,
            "metadata": metadata or {},
        }
        if locked_teeth_was_provided:
            invoke_payload["locked_teeth"] = locked_teeth
        lambda_client = self._lambda_client or boto3.client("lambda")
        self._lambda_client = lambda_client
        response = lambda_client.invoke(
            FunctionName=self.worker_lambda_name,
            InvocationType="RequestResponse",
            Payload=json.dumps(invoke_payload, separators=(",", ":")).encode("utf-8"),
        )
        raw_payload = response["Payload"].read()
        payload = json.loads(raw_payload.decode("utf-8") or "{}")
        if response.get("FunctionError"):
            raise RuntimeError(f"ML worker lambda failed: {payload}")
        if not isinstance(payload, dict):
            raise RuntimeError("ML worker lambda returned non-object payload")
        err = payload.get("error")
        if isinstance(err, dict):
            raise RuntimeError(
                f"ML worker error: {err.get('type', 'UnknownError')}: {err.get('message', '')}"
            )
        if "teeth" not in payload:
            raise RuntimeError(
                f"ML worker lambda returned unexpected payload shape (no 'teeth' field): keys={list(payload.keys())}"
            )
        # Drift check: worker's reported variant should match the Lambda we invoked.
        # Mismatch means the wrong image is deployed to that variant's ECR repo
        # (e.g. wrong `model_variant` input in build-and-push workflow).
        returned_id = payload.get("adapter") or payload.get("model_id")
        if returned_id and returned_id != self.model_version:
            logger.warning(
                "ml_worker model drift: invoked Lambda %s for variant=%s but worker returned variant=%s",
                self.worker_lambda_name,
                self.model_version,
                returned_id,
            )
        return payload
