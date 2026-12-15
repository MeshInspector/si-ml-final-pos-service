from __future__ import annotations

import base64
import binascii
import json
import logging
import traceback
import uuid
from datetime import datetime, timezone
from typing import Any

from botocore.exceptions import ClientError
from pydantic import ValidationError

from app import ddb, model_registry, result_store, storage
from app.config import load_settings
from app.logging_utils import log_event, monotonic_ms
from app.ml_service import InferenceService, MockInferenceService, RealInferenceService
from app.model_registry import RegistryError, UnknownModelError
from app.response_builder import error_body, lambda_response, success_body
from app.schemas import PredictRequest
from app.zip_integrity import sha256_hex
from app.zip_validation import ZipValidationError, validate_input_zip
from shared.utils import utc_now_iso


def _headers(event: dict[str, Any]) -> dict[str, str]:
    raw = event.get("headers") or {}
    return {str(k).lower(): str(v) for k, v in raw.items()}


def _http_method(event: dict[str, Any]) -> str:
    return ((event.get("requestContext", {}).get("http", {}) or {}).get("method") or event.get("httpMethod") or "").upper()


def _input_key(idempotency_key: str) -> str:
    y, m, d = utc_now_iso()[:10].split("-")
    return f"predict-inputs/{y}/{m}/{d}/{idempotency_key}.zip"


def _raw_body_text(event: dict[str, Any]) -> str | None:
    body = event.get("body")
    if body is None:
        return None
    if isinstance(body, (bytes, bytearray)):
        return bytes(body).decode("utf-8", errors="replace")
    if event.get("isBase64Encoded") and isinstance(body, str):
        try:
            return base64.b64decode(body, validate=True).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            return None
    return body if isinstance(body, str) else None


def _replay_response(item: dict[str, Any]) -> dict[str, Any]:
    """Build the HTTP response for an already-existing DDB record (idempotent replay)."""
    idempotency_key = str(item["idempotency_key"])
    status = item.get("status")
    metadata_dict = item.get("metadata") if isinstance(item.get("metadata"), dict) else None
    case_id = metadata_dict.get("case_id") if metadata_dict else None
    stored_model_id = metadata_dict.get("model_id") if metadata_dict else None

    if status == "COMPLETED":
        result = item.get("result_inline") or {}
        prediction_id = item.get("prediction_id")
        return lambda_response(
            200,
            success_body(
                idempotency_key=idempotency_key,
                result=result,
                case_id=case_id,
                prediction_id=str(prediction_id) if prediction_id else None,
                model_id=str(stored_model_id) if stored_model_id else None,
            ),
            idempotency_key,
        )
    if status in ("RECEIVED", "PROCESSING"):
        body = {"idempotency_key": idempotency_key, "status": "PROCESSING"}
        if case_id:
            body["case_id"] = case_id
        if stored_model_id:
            body["model_id"] = stored_model_id
        return lambda_response(202, body, idempotency_key)
    # REJECTED / FAILED
    status_code = int(item.get("status_code") or (400 if status == "REJECTED" else 500))
    code = str(item.get("error_code") or ("rejected" if status == "REJECTED" else "internal_error"))
    message = str(item.get("error_message") or "")
    return lambda_response(status_code, error_body(idempotency_key, code, message), idempotency_key)


def _list_models_response() -> dict[str, Any]:
    """Handler for GET /v1/predictions/final-position/models. Reads the module-level
    REGISTRY (loaded at cold start from the SSM Parameter named by MODEL_REGISTRY_PARAM)."""
    registry = model_registry.REGISTRY
    body = {"models": model_registry.public_view(registry)}
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }


def _is_list_models_request(event: dict[str, Any]) -> bool:
    method = _http_method(event)
    if method != "GET":
        return False
    path = (event.get("requestContext", {}).get("http") or {}).get("path") or event.get("rawPath") or ""
    return path.rstrip("/").endswith("/v1/predictions/final-position/models")


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    settings = load_settings()

    # GET /v1/predictions/final-position/models — model catalog
    if _is_list_models_request(event):
        return _list_models_response()

    # Tentative idempotency_key for logging/DDB rejections before body is parsed.
    idempotency_key = str(uuid.uuid4())
    metadata: dict[str, Any] | None = None

    t0 = monotonic_ms()
    try:
        if _http_method(event) != "POST":
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="method_not_allowed",
                message="Only POST is supported",
                metadata=metadata,
                status_code=405,
            )
            return lambda_response(405, error_body(idempotency_key, "method_not_allowed", "Only POST is supported"), idempotency_key)

        headers = _headers(event)
        ct = headers.get("content-type", "").lower()
        if not (ct == "application/json" or ct.startswith("application/json;")):
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="invalid_content_type",
                message="Content-Type must be application/json",
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(
                400,
                error_body(idempotency_key, "invalid_content_type", "Content-Type must be application/json"),
                idempotency_key,
            )

        body_text = _raw_body_text(event)
        if not body_text:
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="empty_body",
                message="Empty body",
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(400, error_body(idempotency_key, "empty_body", "Empty body"), idempotency_key)

        try:
            payload = json.loads(body_text)
            locked_teeth_was_provided = isinstance(payload, dict) and "locked_teeth" in payload
        except json.JSONDecodeError as exc:
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="invalid_body_json",
                message=f"Body must be valid JSON: {exc.msg}",
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(
                400,
                error_body(idempotency_key, "invalid_body_json", f"Body must be valid JSON: {exc.msg}"),
                idempotency_key,
            )

        try:
            req = PredictRequest.model_validate(payload)
        except ValidationError as exc:
            message = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
                for err in exc.errors()[:5]
            )
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="invalid_body_schema",
                message=message,
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(
                400,
                error_body(idempotency_key, "invalid_body_schema", message),
                idempotency_key,
            )

        # Client-provided idempotency_key takes precedence over the tentative server-generated UUID.
        if req.idempotency_key and req.idempotency_key.strip():
            idempotency_key = req.idempotency_key.strip()

        # Resolve which model variant to invoke. None / empty → default from registry.
        # Unknown model_id → 400 invalid_model_id (client fault).
        try:
            selected_model = model_registry.resolve_model(model_registry.REGISTRY, req.model_id)
        except UnknownModelError as exc:
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="invalid_model_id",
                message=str(exc),
                metadata=({"case_id": req.case_id.strip()} if req.case_id and req.case_id.strip() else None),
                status_code=400,
            )
            return lambda_response(
                400,
                error_body(idempotency_key, "invalid_model_id", str(exc)),
                idempotency_key,
            )
        except RegistryError as exc:
            # Server misconfiguration — registry env var missing/malformed.
            return lambda_response(
                500,
                error_body(idempotency_key, "registry_unavailable", str(exc)),
                idempotency_key,
            )

        metadata = {"model_id": selected_model.model_id}
        if req.case_id and req.case_id.strip():
            metadata["case_id"] = req.case_id.strip()
        request_start_log: dict[str, Any] = {
            "request_keys": sorted(str(key) for key in payload.keys()) if isinstance(payload, dict) else [],
        }
        if locked_teeth_was_provided:
            request_start_log["locked_teeth"] = req.locked_teeth
        if "case_id" in metadata:
            request_start_log["case_id"] = metadata["case_id"]
        log_event(stage="request_start", idempotency_key=idempotency_key, **request_start_log)

        # Idempotent replay: if this idempotency_key already has a DDB record, return the stored outcome.
        existing = ddb.get_by_idempotency_key(settings.ddb_table_name, idempotency_key)
        if existing is not None:
            log_event(stage="idempotent_replay", idempotency_key=idempotency_key, replayed_status=str(existing.get("status")))
            return _replay_response(existing)

        try:
            zip_bytes = base64.b64decode(req.zip_bytes_b64, validate=True)
        except (binascii.Error, ValueError):
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="invalid_body_base64",
                message="zip_bytes_b64 must be valid base64",
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(
                400,
                error_body(idempotency_key, "invalid_body_base64", "zip_bytes_b64 must be valid base64"),
                idempotency_key,
            )

        if not zip_bytes:
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code="empty_zip",
                message="Decoded zip_bytes_b64 is empty",
                metadata=metadata,
                status_code=400,
            )
            return lambda_response(400, error_body(idempotency_key, "empty_zip", "Decoded zip_bytes_b64 is empty"), idempotency_key)

        validation = validate_input_zip(zip_bytes, settings.max_upload_bytes)
        zip_sha256 = sha256_hex(zip_bytes)
        s3_key = _input_key(idempotency_key)

        storage.upload_input_zip(bucket=settings.input_s3_bucket, key=s3_key, body=zip_bytes)
        try:
            ddb.put_received(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                input_s3_bucket=settings.input_s3_bucket,
                input_s3_key=s3_key,
                zip_sha256=zip_sha256,
                xyz_count=validation.xyz_count,
                metadata=metadata,
            )
        except ClientError as exc:
            # Race: a concurrent retry won the put_received. Re-read DDB and return the actual state.
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                racer = ddb.get_by_idempotency_key(settings.ddb_table_name, idempotency_key)
                if racer is not None:
                    log_event(stage="idempotent_replay_after_race", idempotency_key=idempotency_key, replayed_status=str(racer.get("status")))
                    return _replay_response(racer)
            raise

        result_store.mark_processing(settings.ddb_table_name, idempotency_key)

        inference: InferenceService
        if settings.use_mock_inference:
            inference = MockInferenceService(model_version=selected_model.model_id)
        else:
            inference = RealInferenceService(
                model_version=selected_model.model_id,
                worker_lambda_name=selected_model.lambda_function_name,
            )
        result = inference.run_inference(
            metadata=metadata,
            request_body=zip_bytes,
            locked_teeth=req.locked_teeth,
            locked_teeth_was_provided=locked_teeth_was_provided,
        )

        case_id = (metadata or {}).get("case_id")
        # prediction_id should be provided by the ml-tooth-positioning worker (its artifact ID).
        # Until the worker returns one, fall back to a UTC timestamp.
        prediction_id = result.get("prediction_id") or f"pred-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"

        result_store.mark_completed(settings.ddb_table_name, idempotency_key, result, prediction_id=prediction_id)
        body = success_body(
            idempotency_key=idempotency_key,
            result=result,
            case_id=case_id,
            prediction_id=prediction_id,
            model_id=selected_model.model_id,
        )
        return lambda_response(200, body, idempotency_key)

    except ZipValidationError as exc:
        try:
            ddb.put_rejected(
                table_name=settings.ddb_table_name,
                idempotency_key=idempotency_key,
                code=exc.code,
                message=exc.message,
                metadata=metadata,
                status_code=exc.status_code,
            )
        except Exception:
            pass
        return lambda_response(exc.status_code, error_body(idempotency_key, exc.code, exc.message), idempotency_key)
    except ClientError as exc:
        logging.getLogger("lambda").exception(
            json.dumps({
                "stage": "ddb_error",
                "idempotency_key": idempotency_key,
                "case_id": (metadata or {}).get("case_id"),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "aws_error_code": exc.response.get("Error", {}).get("Code", "unknown"),
            })
        )
        try:
            result_store.mark_failed(settings.ddb_table_name, idempotency_key, "ddb_error", "Failed to persist request status")
        except Exception:
            pass
        return lambda_response(500, error_body(idempotency_key, "ddb_error", "Failed to persist request status"), idempotency_key)
    except Exception as exc:
        logging.getLogger("lambda").exception(
            json.dumps({
                "stage": "internal_error",
                "idempotency_key": idempotency_key,
                "case_id": (metadata or {}).get("case_id"),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc().splitlines()[-5:],
            })
        )
        try:
            result_store.mark_failed(settings.ddb_table_name, idempotency_key, "internal_error", f"Internal processing error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
        return lambda_response(500, error_body(idempotency_key, "internal_error", "Internal processing error"), idempotency_key)
    finally:
        log_event(stage="request_finished", idempotency_key=idempotency_key, latency_ms=monotonic_ms() - t0)
