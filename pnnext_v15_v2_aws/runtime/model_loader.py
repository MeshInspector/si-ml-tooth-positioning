from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from ..modeling.model import PNPPToothTransformer
from ..modeling.pointnext import set_pointnext_fps_mode
from .raw_io import RawDatasetConfig
from .preprocessing import PreprocessConfig


@dataclass(frozen=True)
class ModelAssets:
    model_id: str
    checkpoint_path: Path
    config_snapshot_path: Path
    adapter: str
    module_dir: Optional[Path]


def _read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}, got {type(payload)}")
    return payload


def load_snapshot(snapshot_path: Path) -> Dict[str, Any]:
    payload = _read_json(snapshot_path)
    snap = payload.get("config_snapshot", payload)
    if not isinstance(snap, dict):
        raise ValueError(f"Snapshot root must be object: {snapshot_path}")
    return snap


def _resolve_path(value: str | None, base_dir: Path) -> Optional[Path]:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p


def resolve_model_assets(
    *,
    model_id: str,
    manifest_path: Path,
    checkpoint_path: Optional[str] = None,
    config_snapshot_path: Optional[str] = None,
) -> ModelAssets:
    manifest = _read_json(manifest_path)
    models_obj = manifest.get("models", {})
    if not isinstance(models_obj, dict):
        raise ValueError(f"manifest.models must be object: {manifest_path}")
    if model_id not in models_obj:
        known = ", ".join(sorted(models_obj.keys()))
        raise KeyError(
            f"model_id={model_id!r} not found in manifest {manifest_path}. Known: {known}"
        )
    entry = models_obj[model_id]
    if not isinstance(entry, Mapping):
        raise ValueError(f"Manifest entry for model_id={model_id!r} must be object")

    manifest_dir = manifest_path.parent
    adapter = str(entry.get("adapter", "pnnext_v15_v2_aws"))
    module_dir = _resolve_path(entry.get("module_dir"), manifest_dir)

    ckpt = _resolve_path(checkpoint_path, manifest_dir)
    if ckpt is None:
        ckpt = _resolve_path(entry.get("checkpoint_path"), manifest_dir)
    if ckpt is None:
        raise ValueError(
            f"Checkpoint path must be provided either in manifest or via override for model_id={model_id!r}"
        )
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    snap = _resolve_path(config_snapshot_path, manifest_dir)
    if snap is None:
        snap = _resolve_path(entry.get("config_snapshot_path"), manifest_dir)
    if snap is None:
        raise ValueError(
            f"config_snapshot_path must be provided either in manifest or override for model_id={model_id!r}"
        )
    if not snap.exists():
        raise FileNotFoundError(f"config_snapshot not found: {snap}")

    return ModelAssets(
        model_id=model_id,
        checkpoint_path=ckpt,
        config_snapshot_path=snap,
        adapter=adapter,
        module_dir=module_dir,
    )


def build_preprocess_cfg(snapshot_cfg: Mapping[str, Any]) -> PreprocessConfig:
    pre = dict(snapshot_cfg.get("preprocessing", {}) or {})
    data_info = dict(snapshot_cfg.get("data_info", {}) or {})
    if pre.get("tooth_ids_order", None) is None and data_info.get("tooth_ids_order"):
        pre["tooth_ids_order"] = list(data_info["tooth_ids_order"])
    return PreprocessConfig(**pre)


def _to_path_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def build_dataset_cfg(
    snapshot_cfg: Mapping[str, Any],
    *,
    data_root_override: Optional[str] = None,
) -> RawDatasetConfig:
    ds = dict(snapshot_cfg.get("dataset", {}) or {})
    data_root = (
        str(data_root_override).strip()
        if data_root_override
        else _to_path_str(ds.get("data_root"))
    )
    if not data_root:
        raise ValueError(
            "dataset.data_root is missing in snapshot and no override provided"
        )

    return RawDatasetConfig(
        data_root=data_root,
        xyz_dir_name=str(ds.get("xyz_dir_name", "xyz_obs")),
        xyz_location_mode=str(ds.get("xyz_location_mode", "auto")),
        use_tooth_directions=bool(ds.get("use_tooth_directions", False)),
        tooth_directions_dir_name=str(ds.get("tooth_directions_dir_name", "revisions")),
        tooth_directions_location_mode=str(
            ds.get("tooth_directions_location_mode", "subdir")
        ),
        tooth_directions_filename=str(
            ds.get("tooth_directions_filename", "tooth_directions.json")
        ),
        tooth_directions_required=bool(ds.get("tooth_directions_required", False)),
        tooth_direction_tooth_key_aliases=tuple(
            ds.get(
                "tooth_direction_tooth_key_aliases",
                ["tooth_id", "tooth", "id", "toothId", "name", "label"],
            )
        ),
        tooth_direction_occlusal_key_aliases=tuple(
            ds.get(
                "tooth_direction_occlusal_key_aliases",
                [
                    "occlusal",
                    "occlusal_dir",
                    "occlusal_direction",
                    "occlusalVector",
                    "occlusal_vector",
                ],
            )
        ),
        tooth_direction_buccal_key_aliases=tuple(
            ds.get(
                "tooth_direction_buccal_key_aliases",
                [
                    "buccal",
                    "buccal_dir",
                    "buccal_direction",
                    "buccalVector",
                    "buccal_vector",
                ],
            )
        ),
        recursive_case_search=bool(ds.get("recursive_case_search", True)),
    )


def build_model(
    *,
    snapshot_cfg: Mapping[str, Any],
    checkpoint_path: Path,
    device: torch.device,
    pointnext_fps_mode: str = "deterministic",
) -> PNPPToothTransformer:
    model_cfg = dict(snapshot_cfg.get("model", {}) or {})
    if not model_cfg:
        raise ValueError("Snapshot model section is empty.")

    sig = inspect.signature(PNPPToothTransformer.__init__)
    valid = {name for name in sig.parameters.keys() if name != "self"}
    kwargs = {k: v for k, v in model_cfg.items() if k in valid}

    # Tuple normalization for fields serialized as JSON arrays.
    for tuple_key in (
        "decoder_block_schedule",
        "rot_head_hidden_dims",
        "trans_head_hidden_dims",
        "pointnext_stage_dims",
        "pointnext_blocks_per_stage",
    ):
        if tuple_key in kwargs and kwargs[tuple_key] is not None:
            kwargs[tuple_key] = tuple(kwargs[tuple_key])

    model = PNPPToothTransformer(**kwargs).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(payload, Mapping):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)
    model.eval()

    set_pointnext_fps_mode(pointnext_fps_mode)
    return model
