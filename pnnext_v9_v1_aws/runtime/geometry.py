from __future__ import annotations

import torch
import torch.nn.functional as F


def quaternion_normalize(quat_wxyz: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalize quaternion tensor along last dim.
    """
    if quat_wxyz.shape[-1] != 4:
        raise ValueError(
            f"Quaternion tensor must end with dim=4, got {tuple(quat_wxyz.shape)}"
        )
    return F.normalize(quat_wxyz, dim=-1, eps=float(eps))


def quaternion_standardize(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """
    Fix sign ambiguity by enforcing non-negative scalar component (w >= 0).
    """
    q = quaternion_normalize(quat_wxyz)
    flip = (q[..., :1] < 0.0).to(dtype=q.dtype)
    sign = 1.0 - 2.0 * flip
    return q * sign


def quaternion_to_matrix(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion (w, x, y, z) to rotation matrix.
    """
    q = quaternion_normalize(quat_wxyz)
    w, x, y, z = q.unbind(-1)

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z

    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    m00 = ww + xx - yy - zz
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)

    m10 = 2.0 * (xy + wz)
    m11 = ww - xx + yy - zz
    m12 = 2.0 * (yz - wx)

    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = ww - xx - yy + zz

    row0 = torch.stack([m00, m01, m02], dim=-1)
    row1 = torch.stack([m10, m11, m12], dim=-1)
    row2 = torch.stack([m20, m21, m22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to quaternion (w, x, y, z).
    """
    if matrix.ndim < 2 or matrix.shape[-2:] != (3, 3):
        raise ValueError(
            f"Rotation matrix tensor must end with shape (3,3), got {tuple(matrix.shape)}"
        )

    m = matrix
    m00 = m[..., 0, 0]
    m11 = m[..., 1, 1]
    m22 = m[..., 2, 2]
    trace = m00 + m11 + m22

    q = torch.zeros((*m.shape[:-2], 4), dtype=m.dtype, device=m.device)

    cond = trace > 0.0
    s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-12)) * 2.0
    q_trace = torch.stack(
        [
            0.25 * s,
            (m[..., 2, 1] - m[..., 1, 2]) / s,
            (m[..., 0, 2] - m[..., 2, 0]) / s,
            (m[..., 1, 0] - m[..., 0, 1]) / s,
        ],
        dim=-1,
    )

    cond_x = (m00 > m11) & (m00 > m22) & (~cond)
    sx = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-12)) * 2.0
    q_x = torch.stack(
        [
            (m[..., 2, 1] - m[..., 1, 2]) / sx,
            0.25 * sx,
            (m[..., 0, 1] + m[..., 1, 0]) / sx,
            (m[..., 0, 2] + m[..., 2, 0]) / sx,
        ],
        dim=-1,
    )

    cond_y = (m11 > m22) & (~cond) & (~cond_x)
    sy = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-12)) * 2.0
    q_y = torch.stack(
        [
            (m[..., 0, 2] - m[..., 2, 0]) / sy,
            (m[..., 0, 1] + m[..., 1, 0]) / sy,
            0.25 * sy,
            (m[..., 1, 2] + m[..., 2, 1]) / sy,
        ],
        dim=-1,
    )

    cond_z = (~cond) & (~cond_x) & (~cond_y)
    sz = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-12)) * 2.0
    q_z = torch.stack(
        [
            (m[..., 1, 0] - m[..., 0, 1]) / sz,
            (m[..., 0, 2] + m[..., 2, 0]) / sz,
            (m[..., 1, 2] + m[..., 2, 1]) / sz,
            0.25 * sz,
        ],
        dim=-1,
    )

    q = torch.where(cond[..., None], q_trace, q)
    q = torch.where(cond_x[..., None], q_x, q)
    q = torch.where(cond_y[..., None], q_y, q)
    q = torch.where(cond_z[..., None], q_z, q)
    return quaternion_standardize(q)


def quaternion_apply(quat_wxyz: torch.Tensor, points_xyz: torch.Tensor) -> torch.Tensor:
    """
    Rotate points by quaternion.
    """
    q = quaternion_normalize(quat_wxyz)
    if points_xyz.shape[-1] != 3:
        raise ValueError(f"Points must end with dim=3, got {tuple(points_xyz.shape)}")
    q_xyz = q[..., 1:]
    qw = q[..., :1]
    # Broadcast quaternion components to point tensor rank, e.g.:
    # q: (B,T,4), points: (B,T,N,3) -> q_xyz: (B,T,1,3), qw: (B,T,1,1)
    while q_xyz.ndim < points_xyz.ndim:
        q_xyz = q_xyz.unsqueeze(-2)
        qw = qw.unsqueeze(-2)

    # v' = v + 2 * (qw * (q_xyz x v) + q_xyz x (q_xyz x v))
    uv = torch.cross(q_xyz, points_xyz, dim=-1)
    uuv = torch.cross(q_xyz, uv, dim=-1)
    return points_xyz + 2.0 * (qw * uv + uuv)


def rotation_geodesic_deg(
    q_pred_wxyz: torch.Tensor, q_ref_wxyz: torch.Tensor
) -> torch.Tensor:
    """
    Geodesic angle between two quaternion rotations in degrees.
    """
    q1 = quaternion_normalize(q_pred_wxyz)
    q2 = quaternion_normalize(q_ref_wxyz)
    dot = torch.abs(torch.sum(q1 * q2, dim=-1))
    dot = torch.clamp(dot, max=1.0)
    angle = 2.0 * torch.arccos(dot)
    return angle * (180.0 / torch.pi)


def denormalize_centers(
    centers_norm: torch.Tensor,
    scale_xyz: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """
    Convert per-tooth centers from normalized space to world coordinates.

    Args:
        centers_norm: Normalized centers (T, 3).
        scale_xyz: Per-axis scale (3,) or (1, 3).
        shift: Per-axis shift (3,) or (1, 3).

    Returns:
        World-space centers (T, 3).
    """
    return centers_norm * scale_xyz.view(1, 3) + shift.view(1, 3)


def compute_xf_b_world(
    final_centers_world: torch.Tensor,
    rot_mats: torch.Tensor,
    input_centers_world: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-tooth xf_b = final_center - R @ input_center.

    Args:
        final_centers_world: Predicted final centers (T, 3) in world space.
        rot_mats: Rotation matrices (T, 3, 3).
        input_centers_world: Input tooth centers (T, 3) in world space.

    Returns:
        Translation offsets xf_b (T, 3).
    """
    return final_centers_world - torch.einsum("tij,tj->ti", rot_mats, input_centers_world)
