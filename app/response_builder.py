import json
from typing import Any

from app.schemas import ErrorBody, FailedResponse, SuccessResponse


def success_body(
    idempotency_key: str,
    result: dict[str, Any],
    *,
    case_id: str | None = None,
    prediction_id: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    return SuccessResponse(
        idempotency_key=idempotency_key,
        result=result,
        case_id=case_id,
        prediction_id=prediction_id,
        model_id=model_id,
    ).model_dump(mode="json", exclude_none=True)


def error_body(idempotency_key: str, code: str, message: str) -> dict[str, Any]:
    return FailedResponse(idempotency_key=idempotency_key, error=ErrorBody(code=code, message=message)).model_dump(mode="json")


def lambda_response(status_code: int, body: dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if idempotency_key:
        headers["X-Idempotency-Key"] = idempotency_key
    return {"statusCode": status_code, "headers": headers, "body": json.dumps(body, ensure_ascii=False)}
