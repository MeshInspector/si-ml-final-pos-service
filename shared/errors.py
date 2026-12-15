"""Validation errors raised by shared ZIP ingress logic (no FastAPI dependency)."""


class ZipValidationError(Exception):
    """Invalid ZIP or contract violation at ingress."""

    def __init__(self, message: str, status_code: int = 400, code: str = "bad_request") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
