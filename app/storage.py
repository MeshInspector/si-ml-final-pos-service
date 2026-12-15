import boto3


def upload_input_zip(*, bucket: str, key: str, body: bytes) -> None:
    boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/zip")
