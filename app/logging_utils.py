import json
import logging
import os
import time
from typing import Any


def _configure_logging() -> None:
    """
    Configure logging for AWS Lambda.

    On Lambda Python runtime, `logging.basicConfig()` is a no-op because the runtime
    pre-installs a handler on the root logger before user code runs, and basicConfig
    silently skips when handlers already exist. Default level is WARNING on older
    runtimes, INFO on 3.12+ — we set explicitly for determinism.

    Called once at module import time (cold start) — NOT per invocation.
    """
    level = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        handler.setLevel(level)


_configure_logging()

_record_factory = logging.getLogRecordFactory()


def _add_log_fields(*args, **kwargs):
    record = _record_factory(*args, **kwargs)
    record.__dict__["service.name"] = os.environ.get("SERVICE_NAME")
    record.environment = os.environ.get("ENVIRONMENT")
    return record


logging.setLogRecordFactory(_add_log_fields)


def monotonic_ms() -> int:
    return int(time.monotonic() * 1000)


def log_event(stage: str, idempotency_key: str, **fields: Any) -> None:
    payload = {"stage": stage, "idempotency_key": idempotency_key, **fields}
    logging.getLogger("lambda").info(json.dumps(payload, ensure_ascii=True, separators=(",", ":")))
