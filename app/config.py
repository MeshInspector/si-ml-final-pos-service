import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    aws_region: str
    input_s3_bucket: str
    ddb_table_name: str
    max_upload_bytes: int
    use_mock_inference: bool
    debug: bool


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    return Settings(
        aws_region=os.environ.get("AWS_REGION", "us-east-1"),
        input_s3_bucket=os.environ["INPUT_S3_BUCKET"],
        ddb_table_name=os.environ["DDB_TABLE_NAME"],
        max_upload_bytes=int(os.environ.get("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024))),
        use_mock_inference=_as_bool(os.environ.get("USE_MOCK_INFERENCE", "false")),
        debug=_as_bool(os.environ.get("DEBUG", "false")),
    )
