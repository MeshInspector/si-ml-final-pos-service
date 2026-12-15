from typing import Any

from app import ddb


def mark_processing(table_name: str, idempotency_key: str) -> None:
    ddb.update_status(table_name=table_name, idempotency_key=idempotency_key, status="PROCESSING")


def mark_completed(
    table_name: str,
    idempotency_key: str,
    result: dict[str, Any],
    *,
    prediction_id: str,
) -> None:
    ddb.update_status(
        table_name=table_name,
        idempotency_key=idempotency_key,
        status="COMPLETED",
        extra={
            "result_inline": result,
            "prediction_id": prediction_id,
            "status_code": 200,
        },
    )


def mark_failed(
    table_name: str,
    idempotency_key: str,
    code: str,
    message: str,
    *,
    status_code: int = 500,
) -> None:
    ddb.update_status(
        table_name=table_name,
        idempotency_key=idempotency_key,
        status="FAILED",
        extra={"error_code": code, "error_message": message, "status_code": status_code},
    )
