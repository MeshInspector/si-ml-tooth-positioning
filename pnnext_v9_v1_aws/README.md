# pnnext_v9_v1_aws

AWS Lambda deployment of a PointNeXt-based `pnnext_v9` model that predicts final tooth rigid transforms from per-tooth point clouds.

This package keeps the same public request/response contract as `pnnext_v8_v1_aws`; clients can switch adapters without changing payload shape.

## Model

- Architecture: PointNeXt encoder + tooth Transformer decoder with rotation/translation heads.
- Rotation output: quaternion per tooth (normalized), exported as rotation matrix in the API response.
- Translation output: center delta in normalized space, converted to world-mm transform output.
- Runtime: CPU-only (`torch.device("cpu")`).
- Release ID: `pnnext_v9_v1_aws`.
- Bundled checkpoint: `model_assets/checkpoints/checkpoint.pt`.
- Bundled config snapshot: `model_assets/config/config_snapshot.json`.
- Adapter: `pnnext_v9_v1_aws`.

What changed vs `pnnext_v8_v1_aws`:

- The bundled model is `pnnext_v9_v1_aws`, trained with target-pose strong augmentation.
- The package uses `pnnext_v9/modeling`, because the v9 snapshot contains graph-related model config keys that are not accepted by the older v8 AWS model class.
- This production run has `tooth_graph_integration_mode=none`; the graph config keys are present for snapshot compatibility, not because graph inference is active.
- `torch.load(..., weights_only=False)` is used for the trusted bundled checkpoint to avoid PyTorch 2.6+ Lambda loading issues.
- The API contract is unchanged.

Model identity fields returned in response are configured in [`_defaults.py`](_defaults.py):

- `MODEL_ID`
- `ADAPTER`

To update an existing variant, replace the checkpoint and matching config under `model_assets/`. The variant keeps its model ID.

## API Contract

The Lambda contract is intentionally kept compatible with `pnnext_v8_v1_aws` and the earlier `pnnext_v2_aws` adapter style.

### Request

```json
{
  "zip_bytes_b64": "<base64-encoded zip archive>",
  "model_version": "<optional, caller metadata>",
  "metadata": {"case_id": "..."}
}
```

Required:

- `zip_bytes_b64`: base64-encoded ZIP archive bytes.

Optional passthrough fields:

- `model_version`
- `metadata`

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

### Success response

```json
{
  "model_id": "pnnext_v9_v1_aws",
  "adapter": "pnnext_v9_v1_aws",
  "output_rotation_mode": "matrix",
  "teeth": {
    "01": {
      "Name": "MeshLib Transform",
      "UniformScale": true,
      "XF": {
        "A": {
          "rowX": {"x": 0.0, "y": 0.0, "z": 0.0},
          "rowY": {"x": 0.0, "y": 0.0, "z": 0.0},
          "rowZ": {"x": 0.0, "y": 0.0, "z": 0.0}
        },
        "b": {"x": 0.0, "y": 0.0, "z": 0.0}
      }
    }
  }
}
```

- `XF.A`: rotation matrix (row-major).
- `XF.b`: translation vector in world mm.
- Only teeth present in input are returned.

### Error response

```json
{
  "error": {
    "type": "ClientInputError",
    "message": "archive must contain bases.json (required by current model)."
  }
}
```

## Build Docker image

```bash
cd aws/pnnext_v9_v1_aws
docker build -t pnnext_v9_v1_aws .
```

Base image: `public.ecr.aws/lambda/python:3.10`.

## Run locally (without Docker)

```python
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

# Add parent directory of pnnext_v9_v1_aws/ into sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pnnext_v9_v1_aws.service import run_inference_request

buf = io.BytesIO()
case_dir = Path("<path-to-case-folder>")
with zipfile.ZipFile(buf, "w") as zf:
    for f in case_dir.glob("*.xyz"):
        zf.write(f, f.name)
    zf.write(case_dir / "bases.json", "bases.json")

payload = {"zip_bytes_b64": base64.b64encode(buf.getvalue()).decode()}
result = run_inference_request(payload)
print(json.dumps(result, indent=2))
```
## Project layout

```text
pnnext_v9_v1_aws/
├── __init__.py
├── _defaults.py
├── lambda_handler.py
├── service.py
├── schemas.py
├── runtime/
├── modeling/
├── model_assets/
│   ├── checkpoints/checkpoint.pt
│   └── config/config_snapshot.json
├── Dockerfile
├── requirements.txt
└── README.md
```
