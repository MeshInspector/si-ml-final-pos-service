import json
import logging
from decimal import Decimal
from typing import Any

import boto3
from botocore.exceptions import ClientError

from shared.utils import utc_now_iso


def _table(table_name: str):
    return boto3.resource("dynamodb").Table(table_name)


def _to_ddb_safe(obj: Any) -> Any:
    """
    DynamoDB (via boto3 Resource API) rejects Python `float` — it requires `Decimal`.
    We roundtrip through JSON with parse_float=Decimal to convert recursively without
    precision loss for reasonable ML output magnitudes. Non-float values pass through.
    """
    return json.loads(json.dumps(obj), parse_float=Decimal)


def _from_ddb(obj: Any) -> Any:
    """Convert Decimals (returned by DynamoDB) back to float for downstream JSON serialization."""
    if isinstance(obj, list):
        return [_from_ddb(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _from_ddb(v) for k, v in obj.items()}
    if isinstance(obj, Decimal):
        return float(obj)
    return obj


def get_by_idempotency_key(table_name: str, idempotency_key: str) -> dict[str, Any] | None:
    try:
        resp = _table(table_name).get_item(Key={"idempotency_key": idempotency_key}, ConsistentRead=True)
    except ClientError as exc:
        logging.getLogger("lambda").error(
            json.dumps(
                {
                    "stage": "ddb_get_by_idempotency_key_failed",
                    "idempotency_key": idempotency_key,
                    "table_name": table_name,
                    "ddb_error_code": exc.response.get("Error", {}).get("Code", "unknown"),
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        raise
    item = resp.get("Item")
    if not isinstance(item, dict):
        return None
    # Convert Decimal (returned by DynamoDB for all numbers) back to float/int for consumers.
    return _from_ddb(item)


def put_rejected(
    *,
    table_name: str,
    idempotency_key: str,
    code: str,
    message: str,
    metadata: dict[str, Any] | None,
    status_code: int = 400,
) -> None:
    now = utc_now_iso()
    item: dict[str, Any] = {
        "idempotency_key": idempotency_key,
        "status": "REJECTED",
        "created_at": now,
        "updated_at": now,
        "error_code": code,
        "error_message": message,
        "status_code": status_code,
    }
    if metadata:
        item["metadata"] = metadata
    item = _to_ddb_safe(item)
    try:
        _table(table_name).put_item(Item=item)
    except ClientError as exc:
        logging.getLogger("lambda").error(
            json.dumps(
                {
                    "stage": "ddb_put_rejected_failed",
                    "idempotency_key": idempotency_key,
                    "table_name": table_name,
                    "ddb_error_code": exc.response.get("Error", {}).get("Code", "unknown"),
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        raise


def put_received(
    *,
    table_name: str,
    idempotency_key: str,
    input_s3_bucket: str,
    input_s3_key: str,
    zip_sha256: str,
    xyz_count: int,
    metadata: dict[str, Any] | None,
) -> None:
    now = utc_now_iso()
    item: dict[str, Any] = {
        "idempotency_key": idempotency_key,
        "status": "RECEIVED",
        "created_at": now,
        "updated_at": now,
        "input_s3_bucket": input_s3_bucket,
        "input_s3_key": input_s3_key,
        "zip_sha256": zip_sha256,
        "xyz_count": xyz_count,
    }
    if metadata:
        item["metadata"] = metadata
    item = _to_ddb_safe(item)
    try:
        _table(table_name).put_item(Item=item, ConditionExpression="attribute_not_exists(idempotency_key)")
    except ClientError as exc:
        logging.getLogger("lambda").error(
            json.dumps(
                {
                    "stage": "ddb_put_received_failed",
                    "idempotency_key": idempotency_key,
                    "table_name": table_name,
                    "ddb_error_code": exc.response.get("Error", {}).get("Code", "unknown"),
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        raise


def update_status(
    *, table_name: str, idempotency_key: str, status: str, extra: dict[str, Any] | None = None
) -> None:
    extra = _to_ddb_safe(extra or {})
    update_expr = ["#status = :status", "updated_at = :updated_at"]
    names = {"#status": "status"}
    values: dict[str, Any] = {":status": status, ":updated_at": utc_now_iso()}
    for idx, (key, value) in enumerate(extra.items()):
        nk = f"#k{idx}"
        vk = f":v{idx}"
        update_expr.append(f"{nk} = {vk}")
        names[nk] = key
        values[vk] = value
    try:
        _table(table_name).update_item(
            Key={"idempotency_key": idempotency_key},
            UpdateExpression="SET " + ", ".join(update_expr),
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
            ConditionExpression="attribute_exists(idempotency_key)",
        )
    except ClientError as exc:
        logging.getLogger("lambda").error(
            json.dumps(
                {
                    "stage": "ddb_update_status_failed",
                    "idempotency_key": idempotency_key,
                    "table_name": table_name,
                    "status": status,
                    "ddb_error_code": exc.response.get("Error", {}).get("Code", "unknown"),
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        raise
