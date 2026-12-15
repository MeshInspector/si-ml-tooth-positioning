# pnnext_v15_v1_aws

AWS Lambda deployment of the PNPP v15 locked-teeth production candidate. The adapter follows the flat-ZIP request/response contract used by `pnnext_v9_v1_aws`, with optional `locked_teeth` support and structured production logs.

## Model

- Architecture: PointNeXt encoder + scheduled global/cross-jaw Transformer decoder.
- Release ID: `pnnext_v15_v1_aws`.
- Bundled checkpoint: `model_assets/checkpoints/checkpoint.pt`.
- Bundled config snapshot: `model_assets/config/config_snapshot.json`.
- Adapter: `pnnext_v15_v1_aws`.
- Runtime: CPU-only (`torch.device("cpu")`).

The model is configured with `hard_lock_outputs=true`; the adapter also applies a final hard override before export. This is intentional defense-in-depth for production safety.

## Changes vs `pnnext_v14_v2_aws`

- Runtime preloads at Lambda cold start and emits `model_loaded` once.
- Request logs include `request_id`, request-start payload metadata, locked-teeth resolution, stage timings, and archive/preprocessing diagnostics.
- Locked teeth parsing is strict: integer labels or integer strings only.

## API Contract

### Request

```json
{
  "zip_bytes_b64": "<base64-encoded zip archive>",
  "locked_teeth": ["18", "19", "030"],
  "case_id": "optional",
  "metadata": {"case_id": "optional"}
}
```

Required:

- `zip_bytes_b64`: base64-encoded ZIP archive bytes.

Optional:

- `locked_teeth`: `null` or an array of tooth labels. Missing, `null`, and `[]` all mean no locked teeth.
- `case_id`: optional caller-provided case id, logged only on `request_start`.
- `metadata`: optional caller metadata, logged only on `request_start`.
- Any other fields are accepted for backward compatibility and ignored.

`locked_teeth` accepts integers or integer strings. Examples that all lock tooth 30: `30`, `"30"`, `"030"`. Valid labels are `1..32`. Invalid labels return `ClientInputError`. Requested locked teeth that are not present in the uploaded ZIP are ignored and logged as `absent`.

Response tooth keys remain adapter-formatted tooth-label strings: labels below 10 are zero-padded (`"03"`), while labels such as 30 remain `"30"`.

### Archive contents

The ZIP must be flat, with no nested folders, and contain:

- One or more `*.xyz` files. Each file is one tooth point cloud, one `x y z` point per line. The tooth ID is parsed from the first integer substring in the filename, so `01.xyz`, `tooth_01.xyz`, and `upper_01_v3.xyz` all map to tooth `01`.
- `bases.json`: per-tooth occlusal and buccal direction vectors. This is required for the current checkpoint; missing `bases.json` returns `ClientInputError`.

Example `bases.json`:

```json
{
  "04": {
    "buccal": {"x": -0.8745, "y": -0.1255, "z": 0.4685},
    "occlusal": {"x": 0.0942, "y": -0.9915, "z": -0.0899}
  },
  "05": {"...": "..."}
}
```

Other root-level files inside the ZIP are ignored and counted in logs. Nested paths are rejected.

### Success response

```json
{
  "model_id": "pnnext_v15_v1_aws",
  "adapter": "pnnext_v15_v1_aws",
  "output_rotation_mode": "matrix",
  "teeth": {
    "18": {
      "Name": "MeshLib Transform",
      "UniformScale": true,
      "XF": {
        "A": {
          "rowX": {"x": 1.0, "y": 0.0, "z": 0.0},
          "rowY": {"x": 0.0, "y": 1.0, "z": 0.0},
          "rowZ": {"x": 0.0, "y": 0.0, "z": 1.0}
        },
        "b": {"x": 0.0, "y": 0.0, "z": 0.0}
      }
    }
  }
}
```

- `XF.A`: rotation matrix, row-major.
- `XF.b`: translation vector in world mm.
- Only teeth present in input are returned.
- If a present tooth is listed in `locked_teeth`, its returned `XF` is exactly identity.

### Error response

```json
{
  "error": {
    "type": "ClientInputError",
    "message": "archive must contain bases.json (required by current model)."
  }
}
```

## Production Logs

Logs are JSON payloads written through the Lambda logger. Every request-scoped
event includes `request_id`, taken from `context.aws_request_id`; local/manual
invocations fall back to a generated UUID. Caller-provided request fields are
logged only in `request_start`.

Cold starts additionally emit a model preload event:

```json
{"event":"model_loaded","device":"cpu","elapsed_ms":1840}
```

Typical successful request with caller metadata and `locked_teeth`:

```json
{"event":"request_start","request_id":"...","request_keys":["case_id","locked_teeth","metadata","zip_bytes_b64"],"case_id":"demo-case-001","metadata":{"model_id":"pnnext_v15_v1_aws","case_id":"demo-case-001"},"locked_teeth_requested":[4,18],"zip_bytes_b64_len":1234567}
{"event":"archive_extracted","request_id":"...","xyz_files_count":28,"bases_json_present":true,"ignored_files_count":1}
{"event":"case_preprocessed","request_id":"...","teeth_count":28,"bases_entries_found":28,"bases_missing_count":0,"bases_invalid_count":0}
{"event":"locked_teeth_resolved","request_id":"...","requested":[4,18],"applied":[4,18],"absent":[],"invalid":[],"status":"applied"}
{"event":"inference_start","request_id":"...","locked_teeth_count":2}
{"event":"request_done","request_id":"...","elapsed_ms_total":1290,"teeth_count":28,"locked_teeth_count":2,"stages":{"input_prep_ms":78,"preprocessing_ms":234,"model_forward_ms":875,"postprocessing_ms":121}}
```

Successful request without optional caller fields:

```json
{"event":"request_start","request_id":"...","request_keys":["zip_bytes_b64"],"zip_bytes_b64_len":1234567}
{"event":"archive_extracted","request_id":"...","xyz_files_count":28,"bases_json_present":true,"ignored_files_count":1}
{"event":"case_preprocessed","request_id":"...","teeth_count":28,"bases_entries_found":28,"bases_missing_count":0,"bases_invalid_count":0}
{"event":"inference_start","request_id":"...","locked_teeth_count":0}
{"event":"request_done","request_id":"...","elapsed_ms_total":1290,"teeth_count":28,"locked_teeth_count":0,"stages":{"input_prep_ms":78,"preprocessing_ms":234,"model_forward_ms":875,"postprocessing_ms":121}}
```

Sparse logging rules:

- `zip_bytes_b64` is never logged; only `zip_bytes_b64_len` is emitted.
- `case_id`, `metadata`, and `locked_teeth_requested` appear only in `request_start`, and only when the corresponding request key exists.
- `metadata.case_id` stays inside `metadata`; it is not promoted to a top-level log `case_id`.
- `locked_teeth_resolved` is emitted only when the request contains the `locked_teeth` key. If the key is present as `[]` or `null`, the event is emitted with `status:"none"`.

`locked_teeth_resolved.status` values:

- `none`: requested empty.
- `applied`: all requested teeth present.
- `partial`: some requested teeth present, some absent.
- `absent`: requested non-empty, none present.

Client errors are logged without raw payloads or `zip_bytes_b64`:

```json
{"event":"client_input_error","request_id":"...","field":"locked_teeth","reason":"invalid_tooth_label","message":"..."}
{"event":"client_input_error","request_id":"...","field":"bases.json","reason":"missing_required_file","message":"..."}
{"event":"client_input_error","request_id":"...","field":"body","reason":"JSONDecodeError","message":"..."}
```

Unexpected server errors are logged with stack traces by the Lambda logger:

```json
{"event":"server_error","request_id":"...","type":"RuntimeError","message":"..."}
```

## Build Docker image

```bash
cd aws/pnnext_v15_v1_aws
docker build -t pnnext_v15_v1_aws .
```

Base image: `public.ecr.aws/lambda/python:3.10`.

## Run locally without Docker

```python
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path("aws").resolve()))
from pnnext_v15_v1_aws.service import RequestLogContext, run_inference_request

buf = io.BytesIO()
case_dir = Path("<path-to-flat-case-folder>")
with zipfile.ZipFile(buf, "w") as zf:
    for f in case_dir.glob("*.xyz"):
        zf.write(f, f.name)
    zf.write(case_dir / "bases.json", "bases.json")

payload = {
    "zip_bytes_b64": base64.b64encode(buf.getvalue()).decode(),
    "locked_teeth": ["18", "19", "030"],
    "case_id": "local-case",
    "metadata": {"case_id": "local-case"},
}
result = run_inference_request(
    payload,
    log_context=RequestLogContext(request_id="local"),
)
print(json.dumps(result, indent=2))
```

## Project layout

```text
pnnext_v15_v1_aws/
  __init__.py
  _defaults.py
  lambda_handler.py
  service.py
  schemas.py
  runtime/
    __init__.py
    geometry.py
    model_loader.py
    preprocessing.py
    raw_io.py
    sampling.py
  modeling/
    __init__.py
    model.py
    pointnext.py
  model_assets/
    checkpoints/
      checkpoint.pt
    config/
      config_snapshot.json
  Dockerfile
  requirements.txt
  README.md
```
