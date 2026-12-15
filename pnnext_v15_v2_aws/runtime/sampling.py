from __future__ import annotations

from typing import Optional

import torch


def _as_torch_xyz(points: torch.Tensor | list | tuple) -> torch.Tensor:
    """
    Convert input cloud to float32 tensor with shape (N, 3).
    """
    if not isinstance(points, torch.Tensor):
        points = torch.as_tensor(points, dtype=torch.float32)
    else:
        points = points.to(dtype=torch.float32)
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Expected point cloud shape (N,3), got {tuple(points.shape)}")
    return points


def _fps_start_index(points: torch.Tensor, random_start: bool) -> int:
    """
    Pick initial FPS centroid index.

    Deterministic mode uses farthest point from origin.
    """
    n = int(points.shape[0])
    if n <= 0:
        raise ValueError("Cannot pick FPS start on empty cloud.")
    if random_start:
        return int(torch.randint(0, n, (1,), device=points.device).item())
    sq_norm = torch.sum(points * points, dim=-1)
    return int(torch.argmax(sq_norm).item())


def farthest_point_sample(
    points: torch.Tensor,
    num_samples: int,
    random_start: bool = True,
) -> torch.Tensor:
    """
    Pure-torch FPS indices for one cloud.
    """
    pts = _as_torch_xyz(points)
    n_points = int(pts.shape[0])
    if n_points == 0:
        raise ValueError("Cannot sample from empty cloud.")
    if int(num_samples) <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    num_unique = min(int(num_samples), n_points)
    device = pts.device
    centroids = torch.empty((num_unique,), dtype=torch.long, device=device)
    min_dist = torch.full((n_points,), 1e10, dtype=torch.float32, device=device)

    farthest = _fps_start_index(pts, random_start=random_start)
    for i in range(num_unique):
        centroids[i] = farthest
        centroid = pts[farthest].view(1, 3)
        dist = torch.sum((pts - centroid) ** 2, dim=1)
        min_dist = torch.minimum(min_dist, dist)
        farthest = int(torch.argmax(min_dist).item())

    if num_unique == int(num_samples):
        return centroids
    # Repeat existing indices to preserve exact output size.
    extra_count = int(num_samples) - num_unique
    extra_idx = torch.randint(0, num_unique, (extra_count,), device=device)
    extra = centroids[extra_idx]
    return torch.cat([centroids, extra], dim=0)


def fast_fps_sample(
    points: torch.Tensor | list | tuple,
    num_samples: int,
    random_start: bool = True,
    max_candidates: Optional[int] = None,
) -> torch.Tensor:
    """
    Optional candidate pre-subsampling + FPS.
    """
    pts = _as_torch_xyz(points)
    n = int(pts.shape[0])
    if n == 0:
        raise ValueError("Cannot sample from empty cloud.")

    if (
        max_candidates is not None
        and int(max_candidates) > 0
        and n > int(max_candidates)
    ):
        perm = torch.randperm(n, device=pts.device)[: int(max_candidates)]
        candidates = pts[perm]
    else:
        candidates = pts

    idx = farthest_point_sample(
        candidates,
        num_samples=int(num_samples),
        random_start=bool(random_start),
    )
    return candidates[idx]
