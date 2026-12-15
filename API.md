# ml-final-pos-service — API Reference

Predict tooth final-position transforms from an input ZIP archive with tooth crowns' point clouds.

## Base URL

```
https://<api-gateway-host>
```

The shared API Gateway host is environment-specific (`dev` / `qa` / `prod`) and provisioned in the `api-gateway-infrastructure` terraform stack.

## Authentication

All requests must include a JWT in the `Authorization` header:

```
Authorization: Bearer <JWT>
```

The JWT is validated by the shared Lambda authorizer attached to the API Gateway route. Requests with missing or invalid tokens are rejected by the gateway with `401 Unauthorized` (response produced by the gateway, not this service).

## Content types

| Direction | Content-Type |
|---|---|
| Request | `application/json` |
| Response | `application/json` |

All request and response bodies are UTF-8 encoded JSON. Binary data (the ZIP archive) is embedded as base64 inside the JSON request body.

---

# Endpoints

## `POST /v1/predictions/final-position`

Submit an input ZIP for final-position inference.

### Request headers

| Header | Required | Description |
|---|---|---|
| `Content-Type` | yes | Must be `application/json`. |
| `Authorization` | yes | `Bearer <JWT>`. |

### Request body

```json
{
  "zip_bytes_b64": "<base64-encoded ZIP>",
  "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
  "case_id": "case-42",
  "locked_teeth": ["4", "18"]
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `zip_bytes_b64` | string | **yes** | Base64-encoded ZIP archive. See [ZIP content contract](#zip-content-contract). Decoded size must be ≤ 2 MB. |
| `idempotency_key` | string | no | Stable, client-chosen identifier for idempotent retries. Recommended: UUIDv4 generated once per business operation, reused on every retry. **Constraints:** 1–255 characters, only `A-Z`, `a-z`, `0-9`, `_`, `-` (covers UUIDv4, ULID, nanoid, snowflake). If absent, the server uses the API Gateway auto-generated request id, falling back to a server UUIDv4 — in which case retries are treated as independent requests (no dedupe). See [Idempotency](#idempotency). |
| `case_id` | string | no | Client-side business identifier (e.g. patient case id). Echoed back in the response envelope and stored in DynamoDB for correlation. |
| `model_id` | string | no | Selects which ML model variant runs the inference. **Constraints:** 1–64 characters, only `A-Z`, `a-z`, `0-9`, `_`, `-`. Must match one of the `model_id` values returned by `GET /v1/predictions/final-position/models`. If omitted, the server picks the variant currently flagged as `default` in the catalog. Unknown values → 400 `invalid_model_id`. |
| `locked_teeth` | array \| null | no | Tooth labels that must stay fixed in the final position. Values may be integers or integer strings and are forwarded to the selected ML model. Missing, `null`, and `[]` all mean no locked teeth. |

### ZIP content contract

The archive must contain:

- **`bases.json`** (required) — a JSON object mapping universal tooth ids (`"01"`..`"32"`) to per-tooth direction vectors and origin. Each entry must include `buccal`, `occlusal`, and `origin` fields (each a `{x, y, z}` vector). Example:
  ```json
  {
    "01": {
      "buccal":   {"x": -0.87, "y": -0.13, "z":  0.47},
      "occlusal": {"x":  0.09, "y": -0.99, "z": -0.09},
      "origin":   {"x":  0.00, "y":  0.00, "z":  0.00}
    },
    "02": { "...": "..." }
  }
  ```

- **One or more `Crown_<tooth_id>.xyz` files** (flat at archive root, no folders) — ASCII point clouds, one point per line as `x y z` (floats). Each file must contain **exactly 1024 points**. Example: `Crown_01.xyz`, `Crown_02.xyz`, …, `Crown_32.xyz`. Each tooth id declared in `bases.json` must have a matching file.

The ZIP must be **flat** — no nested folders. Other file types are rejected.

### Response — `200 OK` (success)

```json
{
  "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
  "status": "COMPLETED",
  "case_id": "case-42",
  "prediction_id": "pred-20260422183045",
  "model_id": "pnnext_v8_v1_aws",
  "result": {
    "model_id": "pnnext_v8_v1_aws",
    "adapter": "pnnext_v8_v1_aws",
    "output_rotation_mode": "matrix",
    "teeth": {
      "01": {
        "Name": "MeshLib Transform",
        "UniformScale": true,
        "XF": {
          "A": {
            "rowX": {"x": 0.9938, "y": 0.0530, "z": -0.0977},
            "rowY": {"x": -0.0510, "y": 0.9984, "z": 0.0229},
            "rowZ": {"x": 0.0988, "y": -0.0177, "z": 0.9949}
          },
          "b": {"x": -2.1037, "y": -0.7039, "z": 2.2330}
        }
      }
    }
  }
}
```

**Envelope fields:**

| Field | Type | Notes |
|---|---|---|
| `idempotency_key` | string | Echoes the request's `idempotency_key` (or the server-generated one if not supplied). Also surfaced in the `X-Idempotency-Key` response header. |
| `status` | string | Always `"COMPLETED"` for 200. |
| `case_id` | string \| absent | Present if supplied in the request. |
| `prediction_id` | string \| absent | Artifact id. Format: `pred-<UTC YYYYMMDDHHMMSS>` (fallback); may be overridden by the ML worker in the future. |
| `model_id` | string | The model variant that actually ran. Equals the request's `model_id` if supplied, otherwise the server-selected default. Use this to verify which model produced the result. |
| `result` | object | See below. |

**`result` fields** (passthrough from the `ml-tooth-positioning` Lambda — this service does not transform them):

| Field | Type | Description |
|---|---|---|
| `model_id` | string | Inference model identifier. |
| `adapter` | string | Adapter name (constant: `"pnnext_v2_aws"`). |
| `output_rotation_mode` | string | Rotation representation. Currently constant: `"matrix"` — 3×3 rotation matrix `A` + translation `b`. May be extended to `"quat"` (quaternion) in a future version — clients should branch on this field instead of assuming a single mode. |
| `teeth` | object | Map of universal tooth id (`"01"`..`"32"`) to a transform object. Each transform is serialized as `MR::AffineXf3f`: <ul><li>`Name` — constant `"MeshLib Transform"`.</li><li>`UniformScale` — constant `true`. Indicates rotation+translation (no shear/skew), so `A` can be inverted via transpose and used unchanged for normals.</li><li>`XF.A` — 3×3 rotation matrix as three row vectors `rowX` / `rowY` / `rowZ`.</li><li>`XF.b` — translation vector (mm).</li></ul> |

### Response — `202 Accepted` (in-flight replay)

Returned when a retry hits an `idempotency_key` whose original request is still being processed.

```json
{
  "idempotency_key": "550e8400-...",
  "status": "PROCESSING",
  "case_id": "case-42"
}
```

The client should retry after a short backoff. Once the original request completes, subsequent retries with the same `idempotency_key` will return the `COMPLETED` (200) response.

### Response — `4xx` / `5xx` (error)

```json
{
  "idempotency_key": "550e8400-...",
  "status": "FAILED",
  "error": {
    "code": "xyz_wrong_point_count",
    "message": "Crown_01.xyz: expected 1024 points, got 500"
  }
}
```

| Field | Type | Description |
|---|---|---|
| `idempotency_key` | string | Echoes the request's `idempotency_key` (or server-generated). |
| `status` | string | Always `"FAILED"` for errors. |
| `error.code` | string | Stable machine-readable error code. See table below. |
| `error.message` | string | Human-readable detail. May include specifics (filename, line, field path). |

### Error codes

| HTTP | `error.code` | Meaning |
|---|---|---|
| 400 | `empty_body` | Request body is empty. |
| 400 | `invalid_body_json` | Body is not valid JSON. |
| 400 | `invalid_body_schema` | JSON does not match the required envelope (e.g. `zip_bytes_b64` missing). `error.message` lists offending paths. |
| 400 | `invalid_body_base64` | `zip_bytes_b64` is not valid base64. |
| 400 | `empty_zip` | Decoded `zip_bytes_b64` is empty. |
| 400 | `invalid_content_type` | Content-Type must be `application/json`. |
| 400 | `missing_bases_json` | ZIP does not contain `bases.json` at the root. |
| 400 | `invalid_bases_json` | `bases.json` is malformed or missing required fields. |
| 400 | `missing_xyz` | ZIP contains no `.xyz` files. |
| 400 | `xyz_wrong_point_count` | Some `.xyz` file does not have exactly 1024 points. |
| 400 | `invalid_xyz` | `.xyz` file has malformed lines. |
| 400 | `zip_too_large` | Decoded ZIP exceeds `MAX_UPLOAD_BYTES` (2 MB). |
| 400 | `invalid_zip` | Bytes do not form a valid ZIP archive. |
| 400 | `invalid_model_id` | `model_id` does not match any variant in the registry. `error.message` lists available ids. |
| 405 | `method_not_allowed` | Only `POST` is supported on this route. |
| 500 | `registry_unavailable` | Server misconfiguration — model registry env var missing/malformed. |
| 500 | `ddb_error` | DynamoDB write failed unexpectedly. |
| 500 | `internal_error` | Unhandled exception. |

The exact set of ZIP-validation codes is defined in [`app/zip_validation.py`](app/zip_validation.py).

### Response headers

All responses include:

| Header | Value |
|---|---|
| `Content-Type` | `application/json` |
| `X-Idempotency-Key` | Echoes the effective `idempotency_key` (same as in the body). Useful for correlation when the body can't be parsed (e.g. transport errors). |

---

## `GET /v1/predictions/final-position/models`

List the model variants currently deployed and routable from this api-lambda. Use this to populate a model-selector UI on the client and to discover the canonical `model_id` strings to send in `POST /v1/predictions/final-position`.

### Request

```
GET /v1/predictions/final-position/models
Authorization: Bearer <JWT>
```

No body, no query params.

### Response — `200 OK`

```json
{
  "models": [
    {
      "model_id": "pnnext_v2_aws",
      "name": "PNPP v2",
      "description": "Original PointNeXt + Transformer decoder, 33 blocks, depth 4. Kept for rollback.",
      "deprecated": true,
      "default": false
    },
    {
      "model_id": "pnnext_v8_v1_aws",
      "name": "PNPP v8.1",
      "description": "Spatial-bias self-attention, social-six-aware, augmented training set.",
      "deprecated": false,
      "default": true
    }
  ]
}
```

| Field | Type | Notes |
|---|---|---|
| `models[].model_id` | string | The string clients send as `model_id` in the POST body. Stable; treat as opaque (do not parse). |
| `models[].name` | string | Human-readable label for UI. |
| `models[].description` | string | Free-form description (training set, architecture notes). |
| `models[].deprecated` | bool | Variant is still callable but flagged as soon-to-be-removed; clients should display a warning. |
| `models[].default` | bool | Exactly one entry has `true` — this is what the server picks when `POST` omits `model_id`. |

Internal Lambda function names and ARNs are **not** exposed.

### Errors

The list is read from an SSM Parameter (path `/services/ml-tooth-positioning/MODELS_REGISTRY`) on Lambda cold start. If SSM is unreachable or the parameter is malformed (server misconfiguration), the endpoint may return an empty `models` array — see CloudWatch logs for `RegistryError`.

### Propagation latency

The model catalog is owned by the `ml-tooth-positioning` stack. When a new variant is deployed there, the SSM Parameter is updated immediately, but `api-lambda`'s warm Lambda containers still hold their previously-cached registry until they are recycled. New cold-start invocations pick up the change instantly; existing warm containers may take up to **~15 minutes** to see the new registry. No `api-lambda` redeploy is required for variant additions or removals.

---

# Idempotency

The endpoint is fully idempotent when the client provides a stable `idempotency_key`. Before any side effect (S3 write, ML invocation, DynamoDB mutation), the handler performs a consistent read on the DynamoDB record keyed by `idempotency_key`. If a record exists, the stored outcome is replayed:

| Prior state | Response on retry |
|---|---|
| `COMPLETED` | `200 OK` with the original `result`, `prediction_id`, `case_id`. ML worker is **not** re-invoked. |
| `RECEIVED` / `PROCESSING` | `202 Accepted` with `{"status": "PROCESSING"}`. Retry after backoff. |
| `FAILED` | Original `5xx` response with the stored `error.code` / `error.message`. |
| `REJECTED` | Original `4xx` response with the stored error. |

**Race handling:** if two retries arrive concurrently, one wins the conditional `put_item` on `idempotency_key`; the loser re-reads DynamoDB and returns the winner's outcome. No `409` is ever emitted.

**Without `idempotency_key`:** each retry receives a fresh server-generated id and is treated as an independent request. The ML worker is invoked once per retry, producing duplicate predictions in DynamoDB. Always send a stable client-chosen `idempotency_key` if you plan to retry.

---

# Limits

| Limit | Value | Source |
|---|---|---|
| Raw ZIP size (after base64 decode) | **2 MB** | `MAX_UPLOAD_BYTES` env var on predict Lambda. |
| Request body total (JSON + base64) | ~6 MB | AWS Lambda sync invocation payload limit (effective with the 2 MB raw limit above). |
| HTTP request body | 10 MB | AWS API Gateway HTTP API limit (not the bottleneck). |
| Request processing time | 60 s | Predict Lambda `timeout`. |
| ML worker processing time | 120 s | ml-tooth-positioning Lambda `timeout`. |
| Points per `.xyz` file | Exactly 1024 | Strict — no more, no less. |
| Tooth id notation | Universal (`01`..`32`) | Other notations (FDI) are not accepted. |

---

# Request lifecycle (server-side state machine)

The lifecycle is persisted in DynamoDB on the `idempotency_key` record and can be observed by direct DDB access for debugging.

| State | Entered when | DDB fields written |
|---|---|---|
| `REJECTED` | Ingress validation failed before the ZIP was accepted. | `error_code`, `error_message`, `status_code` |
| `RECEIVED` | ZIP validated and stored in S3 at `predict-inputs/YYYY/MM/DD/{idempotency_key}.zip`. | `input_s3_bucket`, `input_s3_key`, `zip_sha256`, `xyz_count`, `metadata` |
| `PROCESSING` | ML worker invocation in flight. | `updated_at` |
| `COMPLETED` | Inference succeeded. | `result_inline`, `prediction_id`, `status_code=200` |
| `FAILED` | Error after processing started (DDB failure, ML worker error, unhandled exception). | `error_code`, `error_message`, `status_code` |

---

# Examples

## curl (raw)

```bash
curl -X POST "https://<api-gw-host>/v1/predictions/final-position" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $JWT" \
  -d "{\"zip_bytes_b64\":\"$(base64 -w0 case.zip)\",\"idempotency_key\":\"$(uuidgen)\",\"case_id\":\"case-42\",\"locked_teeth\":[\"4\",\"18\"]}"
```

## Python

```python
import base64, json, uuid, requests

with open("case.zip", "rb") as f:
    zip_b64 = base64.b64encode(f.read()).decode("ascii")

payload = {
    "zip_bytes_b64": zip_b64,
    "idempotency_key": str(uuid.uuid4()),   # stable per business op — reuse on retries
    "case_id": "case-42",
    "locked_teeth": ["4", "18"],
}
r = requests.post(
    "https://<api-gw-host>/v1/predictions/final-position",
    json=payload,
    headers={"Authorization": f"Bearer {jwt}"},
    timeout=65,
)
r.raise_for_status()
data = r.json()
teeth = data["result"]["teeth"]
```

## C++ (MeshLib `MR::WebRequest`)

```cpp
#include <MRMesh/MRWebRequest.h>
#include <json/json.h>

std::string readFileToBase64( const std::string& path );  // user utility

Json::Value body;
body["zip_bytes_b64"]   = readFileToBase64( "case.zip" );
body["idempotency_key"] = generateUuidV4();                 // stable per business op
body["case_id"]         = "case-42";

Json::StreamWriterBuilder writerBuilder;
writerBuilder["indentation"] = "";

MR::WebRequest req( AI_FINAL_POS_PREDICT_URL );
req.setAsync( false );
req.setMethod( MR::WebRequest::Method::Post );
req.setHeaders( {
    { "Content-Type",  "application/json" },
    { "Authorization", "Bearer " + jwt },
} );
req.setBody( Json::writeString( writerBuilder, body ) );
req.setTimeout( 65000 );

Json::Value resp;
req.send( [&resp]( const Json::Value& r ) { resp = r; } );

if ( resp["status"].asString() == "COMPLETED" ) {
    const auto& teeth = resp["result"]["teeth"];
    // apply teeth["01"]["XF"]["A"] / ["b"] to geometry
} else if ( resp["status"].asString() == "PROCESSING" ) {
    // retry after backoff with the same idempotency_key
} else {
    // FAILED — inspect resp["error"]["code"] / ["message"]
}
```

---

# Versioning and changelog

The public route is versioned via the `/v1/` path prefix. Breaking changes will ship under `/v2/` and run alongside `/v1/` during a deprecation window.

Current version: **v1** (initial release).
