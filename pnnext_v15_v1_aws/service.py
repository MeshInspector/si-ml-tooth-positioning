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
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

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


@dataclass(frozen=True)
class RequestLogContext:
    request_id: str


@dataclass(frozen=True)
class ArchiveDiagnostics:
    xyz_files_count: int
    bases_json_present: bool
    ignored_files_count: int


@dataclass(frozen=True)
class LockedResolution:
    mask: torch.Tensor | None
    requested: list[int]
    applied: list[int]
    absent: list[int]
    status: str


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_CACHE: LambdaRuntime | None = None
_TMP_ROOT = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())


def _log_event(ctx: RequestLogContext | None, payload: Mapping[str, Any]) -> None:
    event = dict(payload)
    if ctx is not None:
        event.setdefault("request_id", ctx.request_id)
    logger.info(json.dumps(event))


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
    expected_tooth_ids = list(range(1, 33))
    if list(preprocess_cfg.tooth_ids_order or []) != expected_tooth_ids:
        raise RuntimeError(
            "pnnext_v15_v1_aws expects anatomical tooth labels 1..32 from "
            "snapshot data_info.tooth_ids_order; got "
            f"{preprocess_cfg.tooth_ids_order!r}."
        )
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
        raise ClientInputError(f"zip_bytes_b64 is not valid base64: {exc}") from exc


def _extract_archive_to_case_dir(archive_bytes: bytes, case_dir: Path) -> ArchiveDiagnostics:
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if not infos:
                raise ClientInputError("archive zip is empty.")

            xyz_count = 0
            ignored_count = 0
            bases_json_present = False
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
                    ignored_count += 1
                    continue
                out_path = case_dir / file_name
                out_path.write_bytes(zf.read(info))
                if lower_name.endswith(".xyz"):
                    xyz_count += 1
                elif lower_name == "bases.json":
                    bases_json_present = True

            if xyz_count == 0:
                raise ClientInputError("archive must contain at least one *.xyz file.")
            if not (case_dir / "bases.json").exists():
                raise ClientInputError(
                    "archive must contain bases.json"
                    " (required by current model)."
                )
            return ArchiveDiagnostics(
                xyz_files_count=xyz_count,
                bases_json_present=bases_json_present,
                ignored_files_count=ignored_count,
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


def _normalize_locked_tooth_label(value: Any) -> int:
    if isinstance(value, bool):
        raise ClientInputError(f"locked_teeth values must be tooth labels, got {value!r}")
    if isinstance(value, int):
        label = int(value)
    elif isinstance(value, float):
        raise ClientInputError(
            f"locked_teeth values must be strings or integers, got {value!r}"
        )
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ClientInputError("locked_teeth values must not be empty strings.")
        if not text.isdigit():
            raise ClientInputError(
                f"locked_teeth values must be integer tooth labels, got {value!r}"
            )
        label = int(text)
    else:
        raise ClientInputError(
            f"locked_teeth values must be strings or integers, got {type(value)}"
        )
    if label < 1 or label > 32:
        raise ClientInputError(
            f"locked_teeth label out of supported range 1..32: {label}"
        )
    return label


def _parse_locked_teeth_payload(value: Any) -> set[int]:
    if value is None:
        return set()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ClientInputError("locked_teeth must be null or an array of tooth labels.")
    return {_normalize_locked_tooth_label(v) for v in value}


def _resolve_locked_teeth(
    *,
    batch: Mapping[str, Any],
    locked_labels: set[int],
    device: torch.device,
) -> LockedResolution:
    requested = sorted(locked_labels)
    if not locked_labels:
        return LockedResolution(
            mask=None,
            requested=[],
            applied=[],
            absent=[],
            status="none",
        )
    tooth_label_ids = batch.get("tooth_label_ids")
    if not torch.is_tensor(tooth_label_ids):
        raise ClientInputError(
            "locked_teeth requires tooth_label_ids in preprocessed case tensors."
        )
    tooth_mask = batch.get("tooth_mask")
    if not torch.is_tensor(tooth_mask):
        raise RuntimeError("Preprocessed case tensors are missing tooth_mask.")

    labels = tooth_label_ids.to(device=device, dtype=torch.long)
    present = tooth_mask.to(device=device, dtype=torch.bool)
    locked_tensor = torch.as_tensor(
        sorted(locked_labels), dtype=torch.long, device=device
    )
    mask = torch.isin(labels, locked_tensor) & present
    present_labels = {
        int(v)
        for v in labels[present].detach().cpu().tolist()
    }
    applied = sorted(label for label in locked_labels if label in present_labels)
    absent = sorted(label for label in locked_labels if label not in present_labels)
    if not applied:
        status = "absent"
    elif absent:
        status = "partial"
    else:
        status = "applied"
    if not bool(mask.any().item()):
        mask = None
    return LockedResolution(
        mask=mask,
        requested=requested,
        applied=applied,
        absent=absent,
        status=status,
    )


def _force_locked_outputs(
    out: dict[str, torch.Tensor], locked_mask: torch.Tensor | None
) -> None:
    if locked_mask is None or not bool(locked_mask.any().item()):
        return
    lock = locked_mask.unsqueeze(-1)
    identity_q = torch.zeros_like(out["rotations"])
    identity_q[..., 0] = 1.0
    out["rotations"] = torch.where(lock, identity_q, out["rotations"])
    out["translations"] = torch.where(
        lock, torch.zeros_like(out["translations"]), out["translations"]
    )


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


def run_inference_request(
    request_payload: Mapping[str, Any],
    *,
    log_context: RequestLogContext | None = None,
) -> dict[str, Any]:
    if log_context is None:
        log_context = RequestLogContext(request_id=str(uuid.uuid4()))
    total_t0 = time.monotonic()
    input_t0 = time.monotonic()
    validate_request_payload(request_payload)
    zip_bytes_b64 = str(request_payload["zip_bytes_b64"])
    locked_teeth_was_provided = "locked_teeth" in request_payload
    locked_labels = _parse_locked_teeth_payload(request_payload.get("locked_teeth"))
    archive_bytes = _decode_archive_bytes(zip_bytes_b64)
    runtime = get_runtime()

    with tempfile.TemporaryDirectory(
        prefix="pnnext_lambda_", dir=str(_TMP_ROOT)
    ) as tmp_dir:
        case_dir = Path(tmp_dir) / "case"
        case_dir.mkdir(parents=True, exist_ok=True)
        archive_diag = _extract_archive_to_case_dir(archive_bytes, case_dir)
        input_prep_ms = int((time.monotonic() - input_t0) * 1000)
        _log_event(
            log_context,
            {
                "event": "archive_extracted",
                "xyz_files_count": archive_diag.xyz_files_count,
                "bases_json_present": archive_diag.bases_json_present,
                "ignored_files_count": archive_diag.ignored_files_count,
            },
        )

        preprocessing_t0 = time.monotonic()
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
        tooth_count = int(batch["tooth_mask"].sum().item())
        bases_entries_found = int(batch.get("bases_entries_found", torch.tensor([[0]])).reshape(-1)[0].item())
        bases_missing_count = int(batch.get("bases_missing_count", torch.tensor([[0]])).reshape(-1)[0].item())
        bases_invalid_count = int(batch.get("bases_invalid_count", torch.tensor([[0]])).reshape(-1)[0].item())
        _log_event(
            log_context,
            {
                "event": "case_preprocessed",
                "teeth_count": tooth_count,
                "bases_entries_found": bases_entries_found,
                "bases_missing_count": bases_missing_count,
                "bases_invalid_count": bases_invalid_count,
            },
        )

        locked_resolution = _resolve_locked_teeth(
            batch=batch,
            locked_labels=locked_labels,
            device=runtime.device,
        )
        locked_mask = locked_resolution.mask
        if locked_teeth_was_provided:
            _log_event(
                log_context,
                {
                    "event": "locked_teeth_resolved",
                    "requested": locked_resolution.requested,
                    "applied": locked_resolution.applied,
                    "absent": locked_resolution.absent,
                    "invalid": [],
                    "status": locked_resolution.status,
                },
            )
        preprocessing_ms = int((time.monotonic() - preprocessing_t0) * 1000)

        _log_event(
            log_context,
            {
                "event": "inference_start",
                "locked_teeth_count": len(locked_resolution.applied),
            },
        )
        model_t0 = time.monotonic()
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
                locked_teeth_mask=locked_mask,
            )
            _force_locked_outputs(out, locked_mask)
        model_forward_ms = int((time.monotonic() - model_t0) * 1000)

        post_t0 = time.monotonic()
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
        postprocessing_ms = int((time.monotonic() - post_t0) * 1000)
        _log_event(
            log_context,
            {
                "event": "request_done",
                "elapsed_ms_total": int((time.monotonic() - total_t0) * 1000),
                "teeth_count": len(case_json.get("teeth", {})),
                "locked_teeth_count": len(locked_resolution.applied),
                "stages": {
                    "input_prep_ms": input_prep_ms,
                    "preprocessing_ms": preprocessing_ms,
                    "model_forward_ms": model_forward_ms,
                    "postprocessing_ms": postprocessing_ms,
                },
            },
        )
        return case_json


def _preload_runtime() -> None:
    t0 = time.monotonic()
    runtime = get_runtime()
    logger.info(
        json.dumps(
            {
                "event": "model_loaded",
                "device": str(runtime.device),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        )
    )


_preload_runtime()
