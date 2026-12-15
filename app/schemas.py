from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    zip_bytes_b64: str = Field(min_length=1)
    # Idempotency key is used as the DynamoDB partition key (hard limit 2048 bytes).
    # We cap at 255 to match the Stripe / IETF idempotency-key draft and keep S3 keys clean.
    # Charset is restricted to URL-safe identifier chars (covers UUIDv4, ULID, nanoid, snowflake).
    idempotency_key: str | None = Field(
        default=None,
        max_length=255,
        pattern=r"^[A-Za-z0-9_\-]+$",
    )
    case_id: str | None = None
    # Model variant selector. If absent, server picks the default from MODEL_REGISTRY.
    # Must match a `variant` listed in ml-tooth-positioning/models.yaml. Same charset
    # rules as idempotency_key for safety in logs/IAM/CloudWatch.
    model_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-]+$",
    )
    locked_teeth: list[int | str] | None = None


class ErrorBody(BaseModel):
    code: str
    message: str


class FailedResponse(BaseModel):
    idempotency_key: str
    status: str = "FAILED"
    error: ErrorBody


class SuccessResponse(BaseModel):
    idempotency_key: str
    status: str = "COMPLETED"
    case_id: str | None = None
    prediction_id: str | None = None
    # Echo of which model variant produced the result. Lets the client verify they got
    # the model they asked for (or which default the server picked).
    model_id: str | None = None
    result: dict[str, Any]
