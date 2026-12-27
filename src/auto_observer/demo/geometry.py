"""3D spatial, line-of-sight, smoke-occlusion, and imminent-peek geometry utilities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from auto_observer.demo.assets import MapAssets

EYE_HEIGHT_STAND = 64.0
EYE_HEIGHT_CROUCH = 46.0
TARGET_CHEST_HEIGHT = 46.0
SMOKE_RADIUS_HU = 144.0
SMOKE_CENTER_Z_OFFSET = 60.0
FUTURE_LOS_MAX_DIST = 2500.0


def eye_position(
    x: float, y: float, z: float, is_crouched: bool
) -> tuple[float, float, float]:
    return (float(x), float(y), float(z + (EYE_HEIGHT_CROUCH if is_crouched else EYE_HEIGHT_STAND)))


def view_direction_unit(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """Convert Source 2 (yaw, pitch) in degrees to unit 3D forward vectors (..., 3).

    In Source/CS2: yaw=0 faces +X, yaw=90 faces +Y; pitch>0 looks downward, pitch<0 looks upward.
    """
    yaw = np.deg2rad(yaw_deg.astype(np.float64))
    pitch = np.deg2rad(pitch_deg.astype(np.float64))
    cos_p = np.cos(pitch)
    dx = cos_p * np.cos(yaw)
    dy = cos_p * np.sin(yaw)
    dz = -np.sin(pitch)
    return np.stack([dx, dy, dz], axis=-1).astype(np.float32)


def segment_intersects_sphere(
    p0: np.ndarray, p1: np.ndarray, center: np.ndarray, radius: float
) -> bool:
    """Return True if 3D line segment p0->p1 intersects sphere(center, radius)."""
    d = p1 - p0
    seg_len_sq = float(np.dot(d, d))
    if seg_len_sq < 1e-8:
        diff = p0 - center
        return float(np.dot(diff, diff)) <= radius * radius
    t = float(np.dot(center - p0, d)) / seg_len_sq
    t = max(0.0, min(1.0, t))
    closest = p0 + t * d
    diff = closest - center
    return float(np.dot(diff, diff)) <= radius * radius


def ray_blocked_by_smokes(
    p0: np.ndarray,
    p1: np.ndarray,
    smoke_centers: np.ndarray,
    radius: float = SMOKE_RADIUS_HU,
) -> bool:
    """Return True if segment p0->p1 intersects any active smoke volume."""
    if smoke_centers.shape[0] == 0:
        return False
    for k in range(smoke_centers.shape[0]):
        if segment_intersects_sphere(p0, p1, smoke_centers[k], radius):
            return True
    return False


def compute_pairwise_step_geometry(
    positions: np.ndarray,          # (10, 3) feet xyz
    velocities: np.ndarray,         # (10, 3) vel xyz
    yaws: np.ndarray,               # (10,) deg
    pitches: np.ndarray,            # (10,) deg
    is_crouched: np.ndarray,        # (10,) bool
    is_alive: np.ndarray,           # (10,) bool
    side_is_t: np.ndarray,          # (10,) bool
    active_smokes: np.ndarray,      # (M, 3) smoke center xyz (with z offset applied)
    assets: MapAssets | None,
) -> dict[str, np.ndarray]:
    """Compute (10, 10) pairwise geometric & visibility matrices for a single timestep.

    Returns dict of arrays shaped (10, 10) float32:
      - dist_3d, nav_dist, has_geo_los, has_clear_los,
        has_future_los_05, has_future_los_10,
        aim_angle_i_to_j, aim_angle_j_to_i, closing_speed
    """
    n = positions.shape[0]
    diff = positions[None, :, :] - positions[:, None, :]  # (10, 10, 3): p_j - p_i
    dist_3d = np.linalg.norm(diff, axis=-1).astype(np.float32)

    # Unit direction vector from i to j
    safe_dist = np.maximum(dist_3d, 1e-4)
    dir_ij = diff / safe_dist[:, :, None]

    # Eye height adjusted aim angle from i to j
    eye_z = positions[:, 2] + np.where(is_crouched, EYE_HEIGHT_CROUCH, EYE_HEIGHT_STAND)
    eyes = np.stack([positions[:, 0], positions[:, 1], eye_z], axis=-1).astype(np.float32)
    chests = np.stack(
        [positions[:, 0], positions[:, 1], positions[:, 2] + TARGET_CHEST_HEIGHT], axis=-1
    ).astype(np.float32)

    aim_diff = chests[None, :, :] - eyes[:, None, :]  # (10, 10, 3)
    aim_dist = np.maximum(np.linalg.norm(aim_diff, axis=-1), 1e-4)
    aim_unit = aim_diff / aim_dist[:, :, None]

    fwd = view_direction_unit(yaws, pitches)  # (10, 3)
    cos_ang = np.clip(np.einsum("ik,ijk->ij", fwd, aim_unit), -1.0, 1.0)
    aim_angle_i_to_j = (np.arccos(cos_ang) * (180.0 / math.pi)).astype(np.float32)
    np.fill_diagonal(aim_angle_i_to_j, 180.0)
    aim_angle_j_to_i = aim_angle_i_to_j.T.copy()

    # Closing speed: rate at which distance between i and j is shrinking (>0 means approaching)
    rel_vel = velocities[:, None, :] - velocities[None, :, :]  # v_i - v_j
    closing_speed = np.einsum("ijk,ijk->ij", rel_vel, dir_ij).astype(np.float32)
    np.fill_diagonal(closing_speed, 0.0)

    nav_dist = dist_3d.copy()
    has_geo_los = np.zeros((n, n), dtype=np.float32)
    has_clear_los = np.zeros((n, n), dtype=np.float32)
    has_future_05 = np.zeros((n, n), dtype=np.float32)
    has_future_10 = np.zeros((n, n), dtype=np.float32)

    # Pre-resolve nav area IDs once per alive player
    area_ids: list[int | None] = [None] * n
    if assets is not None and assets.nav is not None:
        for i in range(n):
            if is_alive[i]:
                area_ids[i] = assets.find_area_id(
                    (float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2]))
                )

    # Precompute extrapolated eye positions for +0.5s and +1.0s
    eyes_05 = eyes + 0.5 * velocities
    eyes_10 = eyes + 1.0 * velocities

    for i in range(n):
        if not is_alive[i]:
            continue
        p_i = (float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2]))
        e_i = (float(eyes[i, 0]), float(eyes[i, 1]), float(eyes[i, 2]))
        for j in range(i + 1, n):
            if not is_alive[j]:
                continue
            d3 = float(dist_3d[i, j])

            # NavMesh path distance (cached by area pair)
            if assets is not None and assets.nav is not None:
                p_j = (float(positions[j, 0]), float(positions[j, 1]), float(positions[j, 2]))
                nd = assets.nav_distance(
                    p_i, p_j, area_a=area_ids[i], area_b=area_ids[j], fallback_3d=d3
                )
                nav_dist[i, j] = nd
                nav_dist[j, i] = nd

            # Visibility raycasts only needed for enemy pairs (symmetric)
            if side_is_t[i] == side_is_t[j]:
                continue

            if assets is not None and assets.vis is not None:
                e_j = (float(eyes[j, 0]), float(eyes[j, 1]), float(eyes[j, 2]))
                geo = assets.is_visible(e_i, e_j)
                if geo:
                    has_geo_los[i, j] = has_geo_los[j, i] = 1.0
                    clear = not ray_blocked_by_smokes(eyes[i], eyes[j], active_smokes)
                    if clear:
                        has_clear_los[i, j] = has_clear_los[j, i] = 1.0

                # Velocity-extrapolated imminent peek LOS (within reasonable duel range)
                if d3 <= FUTURE_LOS_MAX_DIST:
                    if geo and has_clear_los[i, j] > 0.5:
                        has_future_05[i, j] = has_future_05[j, i] = 1.0
                        has_future_10[i, j] = has_future_10[j, i] = 1.0
                    else:
                        e_i05 = (float(eyes_05[i, 0]), float(eyes_05[i, 1]), float(eyes_05[i, 2]))
                        e_j05 = (float(eyes_05[j, 0]), float(eyes_05[j, 1]), float(eyes_05[j, 2]))
                        if assets.is_visible(e_i05, e_j05) and not ray_blocked_by_smokes(
                            eyes_05[i], eyes_05[j], active_smokes
                        ):
                            has_future_05[i, j] = has_future_05[j, i] = 1.0
                            has_future_10[i, j] = has_future_10[j, i] = 1.0
                        else:
                            e_i10 = (
                                float(eyes_10[i, 0]),
                                float(eyes_10[i, 1]),
                                float(eyes_10[i, 2]),
                            )
                            e_j10 = (
                                float(eyes_10[j, 0]),
                                float(eyes_10[j, 1]),
                                float(eyes_10[j, 2]),
                            )
                            if assets.is_visible(e_i10, e_j10) and not ray_blocked_by_smokes(
                                eyes_10[i], eyes_10[j], active_smokes
                            ):
                                has_future_10[i, j] = has_future_10[j, i] = 1.0

    return {
        "dist_3d": dist_3d,
        "nav_dist": nav_dist,
        "has_geo_los": has_geo_los,
        "has_clear_los": has_clear_los,
        "has_future_los_05": has_future_05,
        "has_future_los_10": has_future_10,
        "aim_angle_i_to_j": aim_angle_i_to_j,
        "aim_angle_j_to_i": aim_angle_j_to_i,
        "closing_speed": closing_speed,
    }
