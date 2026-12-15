from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .preprocessing import PreprocessConfig, preprocess_case, sanitize_tooth_directions


@dataclass(frozen=True)
class RawDatasetConfig:
    data_root: str
    xyz_dir_name: str = "xyz_obs"
    xyz_location_mode: str = "auto"  # subdir|case_root|auto
    use_tooth_directions: bool = False
    tooth_directions_dir_name: str = "revisions"
    tooth_directions_location_mode: str = "subdir"  # subdir|case_root|auto
    tooth_directions_filename: str = "tooth_directions.json"
    tooth_directions_required: bool = False
    tooth_direction_tooth_key_aliases: Sequence[str] = (
        "tooth_id",
        "tooth",
        "id",
        "toothId",
        "name",
        "label",
    )
    tooth_direction_occlusal_key_aliases: Sequence[str] = (
        "occlusal",
        "occlusal_dir",
        "occlusal_direction",
        "occlusalVector",
        "occlusal_vector",
    )
    tooth_direction_buccal_key_aliases: Sequence[str] = (
        "buccal",
        "buccal_dir",
        "buccal_direction",
        "buccalVector",
        "buccal_vector",
    )
    recursive_case_search: bool = True


@dataclass(frozen=True)
class RawCaseRecord:
    case_id: str
    case_dir: Path
    xyz_dir: Path
    directions_path: Optional[Path]


@dataclass(frozen=True)
class DirectionDiagnostics:
    entries_found: int = 0
    found_labels: tuple[int, ...] = ()
    missing_labels: tuple[int, ...] = ()
    invalid_labels: tuple[int, ...] = ()


def _extract_int_token(value: str) -> Optional[int]:
    m = re.search(r"(\d+)", str(value))
    if m is None:
        return None
    return int(m.group(1))


def _normalize_case_id(case_id: str) -> str:
    return str(case_id).replace("\\", "/").strip().strip("/")


def _build_case_filter(case_ids: Optional[Sequence[str]]) -> Optional[set[str]]:
    if not case_ids:
        return None
    out = {_normalize_case_id(v) for v in case_ids}
    out.discard("")
    return out or None


def _case_id_matches_filter(case_id: str, case_filter: Optional[set[str]]) -> bool:
    if case_filter is None:
        return True
    cid = _normalize_case_id(case_id)
    if cid in case_filter:
        return True
    root_id = cid.split("/", 1)[0]
    if root_id in case_filter:
        return True
    for token in case_filter:
        if token.endswith("/*"):
            prefix = token[:-2]
            if cid == prefix or cid.startswith(prefix + "/"):
                return True
    return False


def _normalize_location_mode(location_mode: str) -> str:
    mode = str(location_mode).strip().lower()
    if mode not in {"subdir", "case_root", "auto"}:
        raise ValueError(
            f"Unsupported location_mode={location_mode!r}; use subdir|case_root|auto"
        )
    return mode


def resolve_xyz_path(
    case_dir: Path, location_mode: str, xyz_dir_name: str
) -> Optional[Path]:
    mode = _normalize_location_mode(location_mode)
    candidates: List[Path] = []
    if mode in {"subdir", "auto"}:
        candidates.append(case_dir / xyz_dir_name)
    if mode in {"case_root", "auto"}:
        candidates.append(case_dir)
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.xyz")):
            return cand
    return None


def resolve_directions_path(
    case_dir: Path,
    location_mode: str,
    tooth_directions_dir_name: str,
    tooth_directions_filename: str,
) -> Optional[Path]:
    mode = _normalize_location_mode(location_mode)
    candidates: List[Path] = []
    if mode in {"subdir", "auto"}:
        candidates.append(
            case_dir / tooth_directions_dir_name / tooth_directions_filename
        )
    if mode in {"case_root", "auto"}:
        candidates.append(case_dir / tooth_directions_filename)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _discover_candidate_case_dirs(
    data_root: Path,
    xyz_dir_name: str,
    xyz_location_mode: str,
    recursive_case_search: bool,
) -> List[Path]:
    mode = _normalize_location_mode(xyz_location_mode)
    case_dirs: set[Path] = set()

    if mode in {"subdir", "auto"}:
        if recursive_case_search:
            xyz_dirs = [p for p in data_root.rglob(xyz_dir_name) if p.is_dir()]
        else:
            xyz_dirs = [p for p in data_root.glob(f"*/{xyz_dir_name}") if p.is_dir()]
        case_dirs.update(p.parent for p in xyz_dirs)

    if mode in {"case_root", "auto"}:
        if recursive_case_search:
            for xyz_file in data_root.rglob("*.xyz"):
                parent = xyz_file.parent
                if mode == "auto" and parent.name == xyz_dir_name:
                    continue
                case_dirs.add(parent)
        else:
            for maybe_case in data_root.iterdir():
                if maybe_case.is_dir() and any(maybe_case.glob("*.xyz")):
                    case_dirs.add(maybe_case)
    return sorted(case_dirs)


def discover_raw_cases(
    dataset_cfg: RawDatasetConfig,
    case_ids: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
) -> List[RawCaseRecord]:
    data_root = Path(dataset_cfg.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")
    if not data_root.is_dir():
        raise ValueError(f"data_root must be directory: {data_root}")

    case_filter = _build_case_filter(case_ids)
    records: List[RawCaseRecord] = []
    missing_dirs: List[str] = []

    for case_dir in _discover_candidate_case_dirs(
        data_root=data_root,
        xyz_dir_name=dataset_cfg.xyz_dir_name,
        xyz_location_mode=dataset_cfg.xyz_location_mode,
        recursive_case_search=bool(dataset_cfg.recursive_case_search),
    ):
        rel_case_id = _normalize_case_id(str(case_dir.relative_to(data_root)))
        if not _case_id_matches_filter(rel_case_id, case_filter):
            continue
        xyz_dir = resolve_xyz_path(
            case_dir=case_dir,
            location_mode=dataset_cfg.xyz_location_mode,
            xyz_dir_name=dataset_cfg.xyz_dir_name,
        )
        if xyz_dir is None:
            continue
        direction_path = None
        if bool(dataset_cfg.use_tooth_directions):
            direction_path = resolve_directions_path(
                case_dir=case_dir,
                location_mode=dataset_cfg.tooth_directions_location_mode,
                tooth_directions_dir_name=dataset_cfg.tooth_directions_dir_name,
                tooth_directions_filename=dataset_cfg.tooth_directions_filename,
            )
            if direction_path is None and bool(dataset_cfg.tooth_directions_required):
                missing_dirs.append(rel_case_id)
        records.append(
            RawCaseRecord(
                case_id=rel_case_id,
                case_dir=case_dir,
                xyz_dir=xyz_dir,
                directions_path=direction_path,
            )
        )
        if max_cases is not None and len(records) >= int(max_cases):
            break

    if missing_dirs and bool(dataset_cfg.tooth_directions_required):
        preview = ", ".join(missing_dirs[:5])
        raise FileNotFoundError(
            "Direction JSON is required but missing for discovered cases. "
            f"filename={dataset_cfg.tooth_directions_filename}, examples=[{preview}]"
        )
    return records


def _load_xyz_cloud(path: Path) -> torch.Tensor:
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.size == 0:
        return torch.zeros((0, 3), dtype=torch.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    if arr.shape[-1] != 3:
        raise ValueError(
            f"Invalid XYZ shape in {path}: expected (*,3), got {arr.shape}"
        )
    return torch.from_numpy(arr.copy())


def load_xyz_teeth(xyz_dir: Path) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for xyz_path in sorted(xyz_dir.glob("*.xyz")):
        tooth_id = _extract_int_token(xyz_path.stem)
        if tooth_id is None:
            continue
        out[tooth_id] = _load_xyz_cloud(xyz_path)
    return out


def _find_alias_value(
    payload: Mapping[str, object], aliases: Sequence[str]
) -> object | None:
    for key in aliases:
        if key in payload:
            return payload[key]
    return None


def _parse_xyz_vector(value: object) -> Optional[torch.Tensor]:
    if isinstance(value, Mapping):
        try:
            return torch.tensor(
                [float(value["x"]), float(value["y"]), float(value["z"])],
                dtype=torch.float32,
            )
        except Exception:
            return None
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) >= 3
    ):
        try:
            return torch.tensor(
                [float(value[0]), float(value[1]), float(value[2])],
                dtype=torch.float32,
            )
        except Exception:
            return None
    return None


def _iter_direction_entries(
    payload: object,
) -> Iterable[tuple[Optional[str], Mapping[str, object]]]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, Mapping):
                yield None, item
        return
    if isinstance(payload, Mapping):
        for list_key in ("teeth", "items", "directions", "data", "entries"):
            nested = payload.get(list_key, None)
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, Mapping):
                        yield None, item
                return
        for key, value in payload.items():
            if isinstance(value, Mapping):
                yield str(key), value
        return


def load_tooth_directions(
    directions_path: Path,
    tooth_ids_order: Sequence[int],
    tooth_key_aliases: Sequence[str],
    occlusal_key_aliases: Sequence[str],
    buccal_key_aliases: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor, DirectionDiagnostics]:
    raw = json.loads(directions_path.read_text(encoding="utf-8"))
    tooth_to_slot = {int(tid): slot for slot, tid in enumerate(tooth_ids_order)}
    occlusal_dirs = torch.zeros((len(tooth_ids_order), 3), dtype=torch.float32)
    buccal_dirs = torch.zeros((len(tooth_ids_order), 3), dtype=torch.float32)
    found_labels: set[int] = set()
    invalid_labels: set[int] = set()

    for key_hint, entry in _iter_direction_entries(raw):
        tooth_id_obj = _find_alias_value(entry, tooth_key_aliases)
        tooth_id = (
            _extract_int_token(str(tooth_id_obj)) if tooth_id_obj is not None else None
        )
        if tooth_id is None and key_hint is not None:
            tooth_id = _extract_int_token(key_hint)
        if tooth_id is None:
            continue
        slot = tooth_to_slot.get(int(tooth_id), None)
        if slot is None:
            continue
        occ = _parse_xyz_vector(_find_alias_value(entry, occlusal_key_aliases))
        buc = _parse_xyz_vector(_find_alias_value(entry, buccal_key_aliases))
        found_labels.add(int(tooth_id))
        if occ is None or buc is None:
            invalid_labels.add(int(tooth_id))
        if occ is not None:
            occlusal_dirs[slot] = occ
        if buc is not None:
            buccal_dirs[slot] = buc
    diag = DirectionDiagnostics(
        entries_found=len(found_labels),
        found_labels=tuple(sorted(found_labels)),
        invalid_labels=tuple(sorted(invalid_labels)),
    )
    return occlusal_dirs, buccal_dirs, diag


def _resolve_case_direction_tensors(
    *,
    case_id: str,
    directions_path: Optional[Path],
    tooth_ids_order: Sequence[int],
    tooth_mask: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    preprocess_cfg: PreprocessConfig,
    dataset_cfg: RawDatasetConfig,
) -> tuple[torch.Tensor, torch.Tensor, DirectionDiagnostics]:
    num_teeth = len(tooth_ids_order)
    zeros_occ = torch.zeros((num_teeth, 3), dtype=torch.float32)
    zeros_buc = torch.zeros((num_teeth, 3), dtype=torch.float32)
    present_labels = tuple(
        int(tooth_ids_order[idx])
        for idx, present in enumerate(tooth_mask.to(dtype=torch.bool).tolist())
        if bool(present)
    )
    if not bool(dataset_cfg.use_tooth_directions):
        return zeros_occ, zeros_buc, DirectionDiagnostics()

    if directions_path is None or (not directions_path.exists()):
        if bool(dataset_cfg.tooth_directions_required):
            raise FileNotFoundError(
                f"Direction JSON is required but missing: case_id={case_id}, path={directions_path}"
            )
        print(
            "[inference][directions] "
            f"case={case_id} status=missing_file required=false -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, DirectionDiagnostics(missing_labels=present_labels)

    try:
        occ, buc, diag = load_tooth_directions(
            directions_path=directions_path,
            tooth_ids_order=tooth_ids_order,
            tooth_key_aliases=dataset_cfg.tooth_direction_tooth_key_aliases,
            occlusal_key_aliases=dataset_cfg.tooth_direction_occlusal_key_aliases,
            buccal_key_aliases=dataset_cfg.tooth_direction_buccal_key_aliases,
        )
    except Exception:
        if bool(dataset_cfg.tooth_directions_required):
            raise
        print(
            "[inference][directions] "
            f"case={case_id} status=parse_error required=false path={directions_path} -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, DirectionDiagnostics(missing_labels=present_labels)

    # Convert entry diagnostics from all labels to present labels only for logs.
    found_labels = set(int(v) for v in diag.found_labels)
    invalid_labels = set(int(v) for v in diag.invalid_labels)
    found_present = found_labels.intersection(set(present_labels))
    missing_labels = tuple(sorted(set(present_labels) - found_present))
    diag = DirectionDiagnostics(
        entries_found=len(found_present),
        found_labels=tuple(sorted(found_present)),
        missing_labels=missing_labels,
        invalid_labels=tuple(sorted(invalid_labels.intersection(set(present_labels)))),
    )

    try:
        occ, buc = sanitize_tooth_directions(
            occlusal_dirs=occ,
            buccal_dirs=buc,
            tooth_mask=tooth_mask,
            normalization_method=preprocess_cfg.normalization_method,
            anisotropic_policy=preprocess_cfg.direction_anisotropic_policy,
            normalization_scale_xyz=normalization_scale_xyz,
            orthonorm_mode=preprocess_cfg.direction_orthonorm_mode,
            unit_norm=preprocess_cfg.direction_unit_norm,
            eps_norm=preprocess_cfg.direction_eps_norm,
            eps_orth=preprocess_cfg.direction_eps_orth,
            on_fail=preprocess_cfg.direction_on_fail,
        )
    except Exception:
        if bool(dataset_cfg.tooth_directions_required):
            raise
        print(
            "[inference][directions] "
            f"case={case_id} status=sanitize_error required=false -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, DirectionDiagnostics(missing_labels=present_labels)
    return occ.to(dtype=torch.float32), buc.to(dtype=torch.float32), diag


def build_case_tensors(
    rec: RawCaseRecord,
    preprocess_cfg: PreprocessConfig,
    dataset_cfg: RawDatasetConfig,
) -> Dict[str, torch.Tensor | str]:
    raw_teeth = load_xyz_teeth(rec.xyz_dir)
    pre = preprocess_case(raw_teeth=raw_teeth, cfg=preprocess_cfg)
    tooth_label_ids = pre["tooth_ids"].clone().to(dtype=torch.long)
    tooth_ids_order = [int(v) for v in tooth_label_ids.tolist()]
    occ, buc, dir_diag = _resolve_case_direction_tensors(
        case_id=rec.case_id,
        directions_path=rec.directions_path,
        tooth_ids_order=tooth_ids_order,
        tooth_mask=pre["tooth_mask"],
        normalization_scale_xyz=pre["normalization_scale_xyz"],
        preprocess_cfg=preprocess_cfg,
        dataset_cfg=dataset_cfg,
    )
    out: Dict[str, torch.Tensor | str] = dict(pre)
    out["tooth_ids"] = torch.arange(len(tooth_label_ids), dtype=torch.long)
    out["tooth_label_ids"] = tooth_label_ids
    out["occlusal_dirs"] = occ
    out["buccal_dirs"] = buc
    out["bases_entries_found"] = torch.tensor(int(dir_diag.entries_found), dtype=torch.long)
    out["bases_missing_count"] = torch.tensor(len(dir_diag.missing_labels), dtype=torch.long)
    out["bases_invalid_count"] = torch.tensor(len(dir_diag.invalid_labels), dtype=torch.long)
    out["case_id"] = rec.case_id
    return out
