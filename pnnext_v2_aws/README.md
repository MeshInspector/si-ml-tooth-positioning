# pnnext_v2_aws

AWS Lambda deployment of a PointNeXt-based neural network that predicts the **final orthodontic positions of teeth** from a scanned dental arch.

Given a set of per-tooth point clouds (the current state of a patient's jaw), the model predicts a rigid transform `(R, t)` for each tooth — where it should end up after orthodontic treatment. Both jaws (upper + lower) are processed in a single inference call.

---

## Model

- **Architecture:** PointNeXt encoder + Transformer decoder with two regression heads
  - **Rotation head** → quaternion per tooth (standardized to unit length, `w ≥ 0`)
  - **Translation head** → center delta per tooth (in normalized space)
- **Training:** L2 loss on rotation + translation + pointwise reconstruction loss
- **Inputs per tooth:** 1024 points (pre-sampled with FPS during dataset preparation)
- **Supported tooth labels:** Universal (ADA) notation (`01`..`32`) — the model was trained with `tooth_ids_order = [1, 2, ..., 32]` (see `model_assets/config/config_snapshot.json`). Output keys in `teeth` are the input labels zero-padded to 2 digits. Do **not** send FDI (`11`..`48`) — those would be interpreted as universal ids (e.g. `11` = universal left upper lateral incisor, not FDI upper right central incisor).
- **Runtime:** CPU-only (`torch.device("cpu")`). Inference latency is ~400–800 ms per case on Lambda with 3008 MB memory.

The model and adapter identifiers are centralized in [`_defaults.py`](_defaults.py). To update an existing variant, replace the checkpoint and matching config under `model_assets/`. The variant keeps its model ID.

---

## Data contract

The Lambda is invoked **directly via `boto3.client('lambda').invoke()`** — not through API Gateway. The `Payload` bytes ARE the event (no HTTP wrapper, no base64 body, no `statusCode`).

### Request

```json
{
  "zip_bytes_b64": "<base64-encoded zip archive>",
  "model_version": "<optional, echoed by caller>",
  "metadata": { "case_id": "...", "...": "..." }
}
```

**Required:**
- `zip_bytes_b64` — base64 string of a ZIP archive (see "Archive contents" below).

**Optional (passed through for logging / caller-side correlation):**
- `model_version` — caller may pass this for its own bookkeeping.
- `metadata` — arbitrary object. Currently logged on entry so it's visible in CloudWatch alongside the request ID.

Any other top-level keys are silently ignored (`additionalProperties: true` in the request schema).

### Archive contents

The ZIP **must be flat** (no nested folders) and contain:

- **One or more `*.xyz` files** — ASCII point clouds, one line per point (`x y z` floats). The tooth ID is parsed from the filename: the first integer substring is used as the universal (ADA) tooth label. So `01.xyz`, `tooth_01.xyz`, `upper_01_v3.xyz` all map to tooth `01`.
- **`bases.json`** — per-tooth occlusal and buccal direction vectors. **Required** for the current model checkpoint (validation in [`service.py`](service.py) fails early if missing).

Example `bases.json`:

```json
{
  "04": {
    "buccal":   {"x": -0.8745, "y": -0.1255, "z":  0.4685},
    "occlusal": {"x":  0.0942, "y": -0.9915, "z": -0.0899}
  },
  "05": { "...": "..." }
}
```

Other files inside the ZIP (not `*.xyz` and not `bases.json`) are ignored.

### Response (on success)

Payload is returned directly — no `body` wrapping:

```json
{
  "model_id": "pnnext_v2_aws",
  "adapter": "pnnext_v2_inference",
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
    },
    "...": "..."
  }
}
```

**Per-tooth transform semantics:**
- `XF.A` is the rotation matrix `R` in world coordinates (row-major, MeshLib convention: `p_new = A * p + b`).
- `XF.b` is the translation vector in world mm.
- Apply as: `final_point = A @ input_point + b`.

Only teeth present in the input (and recognized by their universal label) appear in the output — missing teeth are simply absent from the `teeth` dict.

### Response (on error)

Same shape as success but without `teeth`:

```json
{
  "error": {
    "type": "ClientInputError",
    "message": "archive must contain bases.json (required by current model)."
  }
}
```

- `ClientInputError` — bad request (missing/invalid archive, wrong schema, etc.) → log level WARNING.
- `JSONDecodeError` — malformed JSON in the event.
- Any other `Exception` → log level ERROR, stack trace captured in CloudWatch.

---

## Building the Docker image

The package is fully self-contained — weights and config are bundled in [`model_assets/`](model_assets/).

```bash
cd <path-to>/pnnext_v2_aws
docker build -t pnnext_v2_aws .
```

The image is based on `public.ecr.aws/lambda/python:3.10` and uses CPU-only PyTorch (`torch==2.6.0` from PyPI + the pytorch/whl/cpu extra index). Expect ~2–3 GB image size.

> **Note:** pinned to `torch==2.6.0` because the AWS Lambda `public.ecr.aws/lambda/python:3.10` base image does not support newer torch releases (e.g. `2.8.0`) — the image builds fine but fails at import/runtime on unsupported versions. Bumping torch requires bumping the Python base image too.

---

## Running without Docker

The Python package can be imported directly — no Docker required. Weights are resolved automatically from the bundled [`model_assets/`](model_assets/) directory.

```python
import base64, io, json, sys, zipfile
from pathlib import Path

# add parent of pnnext_v2_aws/ to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pnnext_v2_aws.service import run_inference_request

buf = io.BytesIO()
case_dir = Path("<path-to-case-folder>")
with zipfile.ZipFile(buf, "w") as zf:
    for f in case_dir.glob("*.xyz"):
        zf.write(f, f.name)
    bases = case_dir / "bases.json"
    if bases.exists():
        zf.write(bases, bases.name)

payload = {"zip_bytes_b64": base64.b64encode(buf.getvalue()).decode()}
result = run_inference_request(payload)
print(json.dumps(result, indent=2))
```

Dependencies: `torch==2.6.0`, `numpy==2.2.6`, `jsonschema==4.25.1` — see [`requirements.txt`](requirements.txt).

---

## Project layout

```
pnnext_v2_aws/
├── __init__.py              — re-exports `handler`
├── _defaults.py             — MODEL_ID, ADAPTER (single source of truth)
├── lambda_handler.py        — Lambda entry point (parses event, maps errors to response shape)
├── service.py               — core pipeline: decode → extract → preprocess → model → postprocess
├── schemas.py               — JSONSchema for request and response validation
├── runtime/
│   ├── geometry.py          — rotation / translation helpers
│   ├── model_loader.py      — loads PyTorch checkpoint and snapshot config
│   ├── preprocessing.py     — FPS sampling, normalization, batching
│   ├── raw_io.py            — reads *.xyz files and bases.json into tensors
│   └── sampling.py          — Farthest Point Sampling utilities
├── modeling/
│   ├── model.py             — ToothTransformer decoder + regression heads
│   └── pointnext.py         — PointNeXt encoder
├── model_assets/
│   ├── checkpoints/
│   │   └── checkpoint.pt    — trained weights
│   └── config/
│       └── config_snapshot.json  — preprocessing + model architecture config captured at training time
├── Dockerfile               — AWS Lambda Python 3.10 base image
├── requirements.txt         — pinned runtime dependencies
├── .gitignore
└── README.md                — this file
```

---
