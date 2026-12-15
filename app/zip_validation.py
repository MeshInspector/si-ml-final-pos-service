from dataclasses import dataclass

from shared.errors import ZipValidationError
from shared.models import ParsedZipInput
from shared.zip_validation import validate_zip_payload


@dataclass(frozen=True)
class ValidationResult:
    parsed: ParsedZipInput
    xyz_count: int


def validate_input_zip(zip_bytes: bytes, max_upload_bytes: int) -> ValidationResult:
    parsed = validate_zip_payload(zip_bytes, max_upload_bytes)
    return ValidationResult(parsed=parsed, xyz_count=len(parsed.tooth_ids))


__all__ = ["ValidationResult", "ZipValidationError", "validate_input_zip"]
