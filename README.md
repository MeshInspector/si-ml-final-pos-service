# ml-final-pos-service

Public-facing AWS Lambda that accepts an input ZIP with tooth crowns' point clouds and returns per-tooth final-position transforms. Orchestrates the internal `ml-tooth-positioning` Lambda for inference.

**→ See [API.md](API.md) for the full client-facing API reference (request/response schemas, error codes, idempotency, examples).**

## Architecture

```
Client
  │ POST /v1/predictions/final-position   { zip_bytes_b64, idempotency_key?, case_id? }
  ▼
Shared API Gateway (HTTP API, Lambda authorizer)
  │ AWS_PROXY integration
  ▼
predict Lambda (this repo)  ──────────────────────────┐
  │                                                    │
  ├─ validate JSON envelope + ZIP structure            │
  ├─ idempotent replay via DynamoDB consistent read    │
  ├─ store ZIP in S3                                   │
  ├─ write state to DynamoDB (REJECTED / RECEIVED /    │
  │     PROCESSING / COMPLETED / FAILED)               │
  │                                                    │
  │ boto3 Lambda sync invoke                           │
  │ payload: { zip_bytes_b64, model_version, metadata }│
  ▼                                                    │
ml-tooth-positioning Lambda (separate repo)  ←─────────┘
  returns { model_id, adapter, output_rotation_mode, teeth: {...} }
```

The internal ML Lambda has no API Gateway exposure — it is invoked only via IAM (`lambda:InvokeFunction` granted to the predict Lambda's role on the ML Lambda's ARN).

## Repository layout

```
app/                    # predict Lambda handler
├── handler.py              # HTTP entrypoint, body parsing, orchestration
├── schemas.py              # Pydantic models (PredictRequest, SuccessResponse, FailedResponse)
├── ml_service.py           # ml-tooth-positioning invocation (Real / Mock)
├── zip_validation.py       # ZIP content validation
├── ddb.py                  # DynamoDB read/write helpers
├── result_store.py         # thin wrappers for state transitions
├── response_builder.py     # envelope → API Gateway response
├── storage.py              # S3 input upload
├── config.py               # env-driven settings
├── logging_utils.py        # structured JSON logging
└── zip_integrity.py        # sha256 helper
shared/
└── models.py / utils.py    # cross-module data models and helpers
tests/unit/                 # pytest suite (41 tests)
default-response.json       # mock inference response (matches ml-tooth-positioning contract)
Dockerfile                  # Python 3.14 AWS Lambda runtime image (Amazon Linux 2023)
```

## Predict Lambda environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `INPUT_S3_BUCKET` | yes | — | S3 bucket for input ZIPs. |
| `DDB_TABLE_NAME` | yes | — | DynamoDB table (PK `idempotency_key`) for request state. |
| `ML_WORKER_LAMBDA_NAME` | yes (when `USE_MOCK_INFERENCE=false`) | — | Function name of ml-tooth-positioning Lambda (from its remote_state). |
| `MODEL_VERSION` | no | `mock-v1` | String passed to the ML worker in `metadata`. |
| `MAX_UPLOAD_BYTES` | no | `2097152` (2 MB) | Max decoded ZIP size. |
| `USE_MOCK_INFERENCE` | no | `false` | If `true`, returns `default-response.json` instead of invoking the ML worker. |
| `AWS_REGION` | no | `us-east-1` | — |
| `LOG_LEVEL` | no | `INFO` | — |
| `DEBUG` | no | `false` | — |

## Local testing

```bash
python -m venv .venv
.venv/Scripts/activate              # Windows
# source .venv/bin/activate           # Linux/macOS
pip install -r requirements-dev.txt
pytest -q
```

Unit tests mock all AWS calls (`boto3.client`, `boto3.resource`), so no AWS credentials are needed.

## Mock inference for local / dev runs

Setting `USE_MOCK_INFERENCE=true` makes the predict Lambda skip the ML worker invocation and return the static [`default-response.json`](default-response.json) — useful for integration-testing clients without deploying the full ML pipeline. The mock preserves the exact same response schema as the real ML worker.

# License

The source code in this repository is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`). The full text is in [LICENSE](LICENSE).
