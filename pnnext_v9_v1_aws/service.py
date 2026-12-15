from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from ._defaults import ADAPTER, MODEL_ID
from .runtime.geometry import (
    compute_xf_b_world,
    denormalize_centers,
    quaternion_standardize,
    quaternion_to_matrix,
)
from .runtime.model_loader import (
    build_dataset_cfg,
    build_model,
    build_preprocess_cfg,
    load_snapshot,
)
from .runtime.preprocessing import PreprocessConfig, reconstruct_final_centers_world
from .runtime.raw_io import RawCaseRecord, RawDatasetConfig, build_case_tensors
from .schemas import (
    ClientInputError,
    validate_case_json_payload,
    validate_request_payload,
)

logger = logging.getLogger(__name__)

_MODULE_ROOT = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _MODULE_ROOT.parent

# Asset paths inside the Lambda image are fixed. The default MODEL_ID names
# the variant in responses. The checkpoint SHA-256 identifies the exact weights.
_LAMBDA_CHECKPOINT_PATH = Path("/var/task/model_assets/checkpoints/checkpoint.pt")
_LAMBDA_SNAPSHOT_PATH = Path("/var/task/model_assets/config/config_snapshot.json")

_LOCAL_CHECKPOINT_PATH = _MODULE_ROOT / "model_assets" / "checkpoints" / "checkpoint.pt"
_LOCAL_SNAPSHOT_PATH = _MODULE_ROOT / "model_assets" / "config" / "config_snapshot.json"


@dataclass(frozen=True)
class LambdaRuntime:
    model: torch.nn.Module
    preprocess_cfg: PreprocessConfig
    dataset_cfg_template: RawDatasetConfig
    device: torch.device
    model_id: str
    adapter: str


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_CACHE: LambdaRuntime | None = None
_TMP_ROOT = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())


def _resolve_existing_path(
    env_var: str,
    *,
    lambda_default: Path,
    local_default: Path,
) -> Path:
    env_value = os.getenv(env_var, "").strip()
    candidates = []
    if env_value:
        candidates.append(Path(env_value))
    candidates.extend([lambda_default, local_default])
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"None of candidate paths exist for {env_var}: "
        + ", ".join(str(p) for p in candidates)
    )


def _build_runtime() -> LambdaRuntime:
    model_id = str(os.getenv("MODEL_ID", MODEL_ID)).strip() or MODEL_ID
    adapter = str(os.getenv("MODEL_ADAPTER", ADAPTER)).strip() or ADAPTER
    checkpoint_path = _resolve_existing_path(
        "MODEL_CHECKPOINT_PATH",
        lambda_default=_LAMBDA_CHECKPOINT_PATH,
        local_default=_LOCAL_CHECKPOINT_PATH,
    )
    snapshot_path = _resolve_existing_path(
        "MODEL_CONFIG_SNAPSHOT_PATH",
        lambda_default=_LAMBDA_SNAPSHOT_PATH,
        local_default=_LOCAL_SNAPSHOT_PATH,
    )

    snapshot_cfg = load_snapshot(snapshot_path)
    preprocess_cfg = build_preprocess_cfg(snapshot_cfg)
    preprocess_cfg = PreprocessConfig(
        **{
            **preprocess_cfg.__dict__,
            "use_fps": False,
            "random_start_fps": False,
        }
    )

    dataset_cfg = build_dataset_cfg(snapshot_cfg, data_root_override="/tmp")
    dataset_cfg = RawDatasetConfig(
        **{
            **dataset_cfg.__dict__,
            "xyz_location_mode": "case_root",
            "tooth_directions_location_mode": "case_root",
            "tooth_directions_filename": "bases.json",
        }
    )

    device = torch.device("cpu")
    model = build_model(
        snapshot_cfg=snapshot_cfg,
        checkpoint_path=checkpoint_path,
        device=device,
        pointnext_fps_mode="deterministic",
    )
    return LambdaRuntime(
        model=model,
        preprocess_cfg=preprocess_cfg,
        dataset_cfg_template=dataset_cfg,
        device=device,
        model_id=model_id,
        adapter=adapter,
    )


def get_runtime() -> LambdaRuntime:
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is not None:
        return _RUNTIME_CACHE
    with _RUNTIME_LOCK:
        if _RUNTIME_CACHE is None:
            _RUNTIME_CACHE = _build_runtime()
        return _RUNTIME_CACHE


def _decode_archive_bytes(archive_b64: str) -> bytes:
    try:
        return base64.b64decode(archive_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ClientInputError(f"archive_b64 is not valid base64: {exc}") from exc


def _extract_archive_to_case_dir(archive_bytes: bytes, case_dir: Path) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if not infos:
                raise ClientInputError("archive zip is empty.")

            xyz_count = 0
            for info in infos:
                raw_name = str(info.filename).replace("\\", "/")
                parts = [p for p in raw_name.split("/") if p]
                if len(parts) != 1:
                    raise ClientInputError(
                        f"zip entry must be in root, got: {info.filename}"
                    )
                file_name = parts[0]
                lower_name = file_name.lower()
                if not (lower_name.endswith(".xyz") or lower_name == "bases.json"):
                    continue
                out_path = case_dir / file_name
                out_path.write_bytes(zf.read(info))
                if lower_name.endswith(".xyz"):
                    xyz_count += 1

            if xyz_count == 0:
                raise ClientInputError("archive must contain at least one *.xyz file.")
            if not (case_dir / "bases.json").exists():
                raise ClientInputError(
                    "archive must contain bases.json"
                    " (required by current model)."
                )
    except zipfile.BadZipFile as exc:
        raise ClientInputError(
            f"zip_bytes_b64 does not decode to a valid zip: {exc}"
        ) from exc


def _build_case_record(case_dir: Path) -> RawCaseRecord:
    directions_path = case_dir / "bases.json"
    return RawCaseRecord(
        case_id="",
        case_dir=case_dir,
        xyz_dir=case_dir,
        directions_path=directions_path if directions_path.exists() else None,
    )


def _batchify_case_tensors(case_tensors: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in case_tensors.items():
        out[key] = value.unsqueeze(0) if torch.is_tensor(value) else value
    return out


def _format_tooth_key(tooth_id: int) -> str:
    value = int(tooth_id)
    if value < 0:
        raise RuntimeError(f"Tooth id must be non-negative, got {value}")
    if value < 100:
        return f"{value:02d}"
    return str(value)


def _format_vec3(v: list[float]) -> dict[str, float]:
    return {"x": v[0], "y": v[1], "z": v[2]}


def _build_case_json_payload(
    *,
    model_id: str,
    adapter: str,
    xf_b_world_i: torch.Tensor,
    rot_mat_i: torch.Tensor,
    tooth_mask_i: torch.Tensor,
    tooth_label_ids_i: torch.Tensor,
) -> dict[str, Any]:
    teeth: dict[str, dict[str, Any]] = {}
    total = int(tooth_mask_i.shape[0])
    for slot in range(total):
        if not bool(tooth_mask_i[slot]):
            continue
        tooth_key = _format_tooth_key(int(tooth_label_ids_i[slot].item()))
        rot = rot_mat_i[slot].detach().cpu().tolist()
        b = xf_b_world_i[slot].detach().cpu().tolist()
        teeth[tooth_key] = {
            "Name": "MeshLib Transform",
            "UniformScale": True,
            "XF": {
                "A": {
                    "rowX": _format_vec3(rot[0]),
                    "rowY": _format_vec3(rot[1]),
                    "rowZ": _format_vec3(rot[2]),
                },
                "b": _format_vec3(b),
            },
        }

    return {
        "model_id": model_id,
        "adapter": adapter,
        "output_rotation_mode": "matrix",
        "teeth": teeth,
    }


def run_inference_request(request_payload: Mapping[str, Any]) -> dict[str, Any]:
    validate_request_payload(request_payload)
    zip_bytes_b64 = str(request_payload["zip_bytes_b64"])
    archive_bytes = _decode_archive_bytes(zip_bytes_b64)
    runtime = get_runtime()

    with tempfile.TemporaryDirectory(
        prefix="pnnext_lambda_", dir=str(_TMP_ROOT)
    ) as tmp_dir:
        case_dir = Path(tmp_dir) / "case"
        case_dir.mkdir(parents=True, exist_ok=True)
        _extract_archive_to_case_dir(archive_bytes, case_dir)
        logger.info(json.dumps({"event": "archive_extracted"}))

        rec = _build_case_record(case_dir=case_dir)
        dataset_cfg = RawDatasetConfig(
            **{
                **runtime.dataset_cfg_template.__dict__,
                "data_root": str(case_dir.parent),
            }
        )
        case_tensors = build_case_tensors(
            rec=rec,
            preprocess_cfg=runtime.preprocess_cfg,
            dataset_cfg=dataset_cfg,
        )
        batch = _batchify_case_tensors(case_tensors)

        logger.info(json.dumps({"event": "inference_start"}))
        t0 = time.monotonic()
        centers_world = (
            batch["centers"] * batch["normalization_scale_xyz"].unsqueeze(1)
            + batch["normalization_shift"].unsqueeze(1)
        )
        with torch.no_grad():
            out = runtime.model(
                sampled_centered_pcds=batch["sampled_centered_pcds"],
                centers=batch["centers"],
                tooth_mask=batch["tooth_mask"],
                centers_world=centers_world,
                tooth_ids=batch["tooth_ids"],
                jaw_ids=batch["jaw_ids"],
                occlusal_dirs=batch.get("occlusal_dirs"),
                buccal_dirs=batch.get("buccal_dirs"),
            )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(json.dumps({"event": "inference_done", "elapsed_ms": elapsed_ms}))

        pred_q = quaternion_standardize(out["rotations"])
        rot_mats = quaternion_to_matrix(pred_q)
        final_centers_world = reconstruct_final_centers_world(
            delta_centers=out["translations"],
            input_centers=batch["centers"],
            normalization_scale_xyz=batch["normalization_scale_xyz"],
            normalization_shift=batch["normalization_shift"],
        )

        tooth_mask_i = batch["tooth_mask"][0].detach().cpu().bool()
        tooth_label_ids_i = (
            batch["tooth_label_ids"][0].detach().cpu().to(dtype=torch.long)
        )
        input_centers_world_i = denormalize_centers(
            batch["centers"][0],
            batch["normalization_scale_xyz"][0],
            batch["normalization_shift"][0],
        )
        xf_b_world_i = compute_xf_b_world(
            final_centers_world[0],
            rot_mats[0],
            input_centers_world_i,
        )

        case_json = _build_case_json_payload(
            model_id=runtime.model_id,
            adapter=runtime.adapter,
            xf_b_world_i=xf_b_world_i,
            rot_mat_i=rot_mats[0],
            tooth_mask_i=tooth_mask_i,
            tooth_label_ids_i=tooth_label_ids_i,
        )
        validate_case_json_payload(case_json)
        return case_json
