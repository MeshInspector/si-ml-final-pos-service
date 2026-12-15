from datetime import datetime, timezone

MAX_TEETH = 32


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_tooth_id(value: str) -> str:
    number = int(value)
    if number < 1 or number > MAX_TEETH:
        raise ValueError(f"tooth id out of range: {value}")
    return f"{number:02d}"
