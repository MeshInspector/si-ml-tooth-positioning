# Tooth Final Position ML Releases

Independent AWS Lambda container releases for predicting per-tooth rotations and
translations. Each variant contains its own inference code, weights, config,
dependencies and Dockerfile. Models run on CPU and reuse loaded weights on warm calls.

```text
SI → ml-final-pos-service → selected model Lambda
```

The API handles authentication, validation and idempotency; this repository owns
the model workers and their infrastructure. Workers are invoked through AWS IAM,
with no public function URL.

## Models

Details, checkpoints and request/response examples live in the variant READMEs:
[v2](pnnext_v2_aws/README.md), [v8.1](pnnext_v8_v1_aws/README.md),
[v9.1](pnnext_v9_v1_aws/README.md), [v15.1](pnnext_v15_v1_aws/README.md),
[v15.2](pnnext_v15_v2_aws/README.md).

## Input and coordinate frame

Workers receive a base64 ZIP of per-tooth point clouds and, for current models,
`bases.json` with anatomical directions. They return per-tooth transforms in the
same coordinate frame (`XF.A`: rotation, `XF.b`: translation in millimetres).
See each variant's README for its exact contract and `locked_teeth` support.

The expected ML frame uses this coordinate convention: **up / global
occlusal = +Y, facial / front = +Z**. SI's default frame is **+Z / −Y**.
Before prediction, the client transforms crown points and anatomical bases into
the ML frame, including each jaw's placement.

For current v15 models, SI deterministically samples 1,024 points
per crown and sends them in ML-frame millimetres. Do not center individual
clouds or divide coordinates by 80 before upload: the worker performs its
own centering and scaling.

Buccal and occlusal direction vectors are rotated into the ML frame without
translation. The global occlusal axis must not be confused with per-tooth
directions: these point approximately toward −Y for upper teeth and +Y for
lower teeth, with individual anatomical inclinations.

## Model registry (`models.yaml`)

[`models.yaml`](models.yaml) declares available variants and the default:

```yaml
default: pnnext_v15_v2_aws
models:
  - variant: pnnext_v15_v2_aws
    name: "PNPP v15.2"
    description: "Tooth positioning with mirror augmentation during training."
    deprecated: false
```

`variant` must match the directory name and is the public API's `model_id`.
The worker returns that same ID by default. Set `MODEL_ID` to override the value in worker responses.
`default` selects the model when the client omits `model_id`; `deprecated: true`
flags an older model but keeps it callable. Keep existing entries when adding one.

Terraform publishes this catalogue and internal Lambda names to
`/services/ml-tooth-positioning/MODELS_REGISTRY` in each environment. The API
exposes the catalogue at `GET /v1/predictions/final-position/models`.

# License

The source code in this repository is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`). The full text is in [LICENSE](LICENSE).
