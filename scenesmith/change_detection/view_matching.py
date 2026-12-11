"""Top-k frame matches between the trajectories of two states (`view_match_*.npz`).

Not used for rendering; stored in `scenes-cd-meta/` for choosing frame pairs downstream, as in
HSSD-CD. Ported from HSSD-CD's view_matching.py; footprints use `coverage_planner.reveal_fog_of_war`
(no angle offset is needed on this grid). Each state has exactly one trajectory, so trajectory
index equals state index.
"""

from __future__ import annotations

import dataclasses as dc

from pathlib import Path

import numpy as np
from scipy import sparse

from pydrake.common.eigen_geometry import Quaternion
from pydrake.math import RotationMatrix

from scenesmith.change_detection.coverage_planner import reveal_fog_of_war
from scenesmith.change_detection.navmesh import HouseNavmesh
from scenesmith.change_detection.trajectories import CameraFrame, Trajectory, yaw_facing

DEFAULT_K = 5
DEFAULT_MAX_LINE_LEN_PX = 200.0
DEFAULT_COMBINE_ALPHA = 0.7
DEFAULT_POSE_DIST_SCALE_M = 2.0
DEFAULT_POSE_ANGLE_SCALE_DEG = 60.0


def frame_yaw_rad(frame: CameraFrame) -> float:
    """Yaw of a frame: its camera +Z axis (the `look_at` view direction) projected on XY."""
    q = Quaternion(wxyz=frame.rotation_wxyz)
    forward = RotationMatrix(q) @ np.array([0.0, 0.0, 1.0])
    return yaw_facing(float(forward[0]), float(forward[1]))


def frame_positions_and_yaws(trajectory: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    positions = np.array([f.position for f in trajectory.frames], dtype=np.float32).reshape(-1, 3)
    yaws = np.array([frame_yaw_rad(f) for f in trajectory.frames], dtype=np.float32)
    return positions, yaws


def pose_similarity_matrix(
    positions_i: np.ndarray,
    yaws_i: np.ndarray,
    positions_j: np.ndarray,
    yaws_j: np.ndarray,
    dist_scale_m: float,
    angle_scale_rad: float,
) -> np.ndarray:
    """(n_i, n_j) pose-similarity score in (0, 1], separable double-exponential falloff in
    position distance and yaw delta (ported verbatim -- pure numpy)."""
    delta = positions_i[:, None, :] - positions_j[None, :, :]
    dist = np.linalg.norm(delta, axis=-1)

    ang_delta = yaws_i[:, None] - yaws_j[None, :]
    ang = np.abs(np.arctan2(np.sin(ang_delta), np.cos(ang_delta)))

    return np.exp(-dist / dist_scale_m) * np.exp(-ang / angle_scale_rad)


def _topk_per_row(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k (index, score) per row, descending. Rows padded with -1 / 0.0 if k > ncols. Ported
    verbatim."""
    n, m = scores.shape
    k_eff = min(k, m)

    if k_eff == 0:
        return (np.full((n, k), -1, dtype=np.int32), np.zeros((n, k), dtype=np.float32))

    part = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(n)[:, None]
    part_scores = scores[row_idx, part]
    order = np.argsort(-part_scores, axis=1, kind="stable")
    idx_sorted = part[row_idx, order].astype(np.int32)
    score_sorted = part_scores[row_idx, order].astype(np.float32)

    if k_eff < k:
        pad_idx = np.full((n, k - k_eff), -1, dtype=np.int32)
        pad_score = np.zeros((n, k - k_eff), dtype=np.float32)
        idx_sorted = np.concatenate([idx_sorted, pad_idx], axis=1)
        score_sorted = np.concatenate([score_sorted, pad_score], axis=1)

    return idx_sorted, score_sorted


def compute_frame_footprints(
    trajectory: Trajectory,
    navmesh: HouseNavmesh,
    max_line_len_px: float = DEFAULT_MAX_LINE_LEN_PX,
    hfov_degrees: float | None = None,
) -> sparse.csr_matrix:
    """Navmesh cells visible from each frame (one fog-of-war reveal per frame), as a sparse
    (n_frames, grid.size) uint8 CSR matrix.
    """
    if hfov_degrees is None:
        hfov_degrees = trajectory.hfov_degrees

    grid = navmesh.grid
    zero_mask = np.zeros_like(grid, dtype=bool)
    n_cells = grid.size
    max_range_px = int(round(max_line_len_px))

    indptr = [0]
    indices_parts: list[np.ndarray] = []
    for frame in trajectory.frames:
        point_rc = navmesh.world_to_pixel(np.array(frame.position[:2]))
        angle_rad = frame_yaw_rad(frame)
        revealed = reveal_fog_of_war(grid, zero_mask, point_rc, angle_rad, hfov_degrees, max_range_px)
        nz = np.flatnonzero(revealed)
        indices_parts.append(nz)
        indptr.append(indptr[-1] + len(nz))

    indices = np.concatenate(indices_parts) if indices_parts else np.array([], dtype=np.int64)
    data = np.ones(len(indices), dtype=np.uint8)
    return sparse.csr_matrix((data, indices, np.array(indptr)), shape=(len(trajectory.frames), n_cells))


@dc.dataclass
class ViewMatchCache:
    """Top-k frame matches between trajectories `traj_i < traj_j` by coverage, IoU and the combined
    coverage + pose-similarity score (default).
    """

    scene_id: str
    plan_name: str
    traj_i: int
    traj_j: int
    k: int
    meters_per_pixel: float
    max_line_len_px: float
    combine_alpha: float
    pose_dist_scale_m: float
    pose_angle_scale_deg: float
    n_frames_i: int
    n_frames_j: int
    area_i: np.ndarray
    area_j: np.ndarray
    idx_i_to_j_coverage: np.ndarray
    score_i_to_j_coverage: np.ndarray
    idx_i_to_j_iou: np.ndarray
    score_i_to_j_iou: np.ndarray
    idx_i_to_j: np.ndarray
    score_i_to_j: np.ndarray
    idx_j_to_i_coverage: np.ndarray
    score_j_to_i_coverage: np.ndarray
    idx_j_to_i_iou: np.ndarray
    score_j_to_i_iou: np.ndarray
    idx_j_to_i: np.ndarray
    score_j_to_i: np.ndarray

    _ARRAY_FIELDS = (
        "area_i", "area_j",
        "idx_i_to_j_coverage", "score_i_to_j_coverage",
        "idx_i_to_j_iou", "score_i_to_j_iou",
        "idx_i_to_j", "score_i_to_j",
        "idx_j_to_i_coverage", "score_j_to_i_coverage",
        "idx_j_to_i_iou", "score_j_to_i_iou",
        "idx_j_to_i", "score_j_to_i",
    )
    _SCALAR_FIELDS = (
        "scene_id", "plan_name", "traj_i", "traj_j", "k",
        "meters_per_pixel", "max_line_len_px", "combine_alpha",
        "pose_dist_scale_m", "pose_angle_scale_deg",
        "n_frames_i", "n_frames_j",
    )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: getattr(self, name) for name in self._ARRAY_FIELDS}
        payload.update({name: np.asarray(getattr(self, name)) for name in self._SCALAR_FIELDS})
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> "ViewMatchCache":
        with np.load(path) as data:
            kwargs = {name: data[name][()] for name in cls._SCALAR_FIELDS}
            kwargs["scene_id"] = str(kwargs["scene_id"])
            kwargs["plan_name"] = str(kwargs["plan_name"])
            kwargs["traj_i"] = int(kwargs["traj_i"])
            kwargs["traj_j"] = int(kwargs["traj_j"])
            kwargs["k"] = int(kwargs["k"])
            kwargs["meters_per_pixel"] = float(kwargs["meters_per_pixel"])
            kwargs["max_line_len_px"] = float(kwargs["max_line_len_px"])
            kwargs["combine_alpha"] = float(kwargs["combine_alpha"])
            kwargs["pose_dist_scale_m"] = float(kwargs["pose_dist_scale_m"])
            kwargs["pose_angle_scale_deg"] = float(kwargs["pose_angle_scale_deg"])
            kwargs["n_frames_i"] = int(kwargs["n_frames_i"])
            kwargs["n_frames_j"] = int(kwargs["n_frames_j"])
            for name in cls._ARRAY_FIELDS:
                kwargs[name] = data[name]
        return cls(**kwargs)

    def top_matches(self, query_frame_index: int, direction: str, metric: str) -> list[tuple[int, float]]:
        if direction not in ("i_to_j", "j_to_i"):
            raise ValueError(f"direction must be 'i_to_j' or 'j_to_i', got {direction!r}")
        if metric not in ("coverage", "iou", "combined"):
            raise ValueError(f"metric must be 'coverage', 'iou', or 'combined', got {metric!r}")

        suffix = "" if metric == "combined" else f"_{metric}"
        idx = getattr(self, f"idx_{direction}{suffix}")[query_frame_index]
        score = getattr(self, f"score_{direction}{suffix}")[query_frame_index]
        return [(int(i), float(s)) for i, s in zip(idx, score) if i >= 0]


def compute_view_match(
    footprints_i: sparse.csr_matrix,
    footprints_j: sparse.csr_matrix,
    positions_i: np.ndarray,
    yaws_i: np.ndarray,
    positions_j: np.ndarray,
    yaws_j: np.ndarray,
    scene_id: str,
    plan_name: str,
    traj_i: int,
    traj_j: int,
    k: int = DEFAULT_K,
    meters_per_pixel: float = 0.05,
    max_line_len_px: float = DEFAULT_MAX_LINE_LEN_PX,
    combine_alpha: float = DEFAULT_COMBINE_ALPHA,
    pose_dist_scale_m: float = DEFAULT_POSE_DIST_SCALE_M,
    pose_angle_scale_deg: float = DEFAULT_POSE_ANGLE_SCALE_DEG,
) -> ViewMatchCache:
    """Ported verbatim (pure numpy/scipy.sparse) -- see module/class docstrings."""
    fi = footprints_i.astype(np.float32)
    fj = footprints_j.astype(np.float32)
    intersections = np.asarray((fi @ fj.T).todense(), dtype=np.float32)
    area_i = np.asarray(fi.sum(axis=1), dtype=np.float32).reshape(-1)
    area_j = np.asarray(fj.sum(axis=1), dtype=np.float32).reshape(-1)

    union = area_i[:, None] + area_j[None, :] - intersections

    coverage_i_to_j = np.divide(
        intersections, area_i[:, None], out=np.zeros_like(intersections), where=area_i[:, None] > 0
    )
    coverage_j_to_i = np.divide(
        intersections.T, area_j[:, None], out=np.zeros_like(intersections.T), where=area_j[:, None] > 0
    )
    iou = np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)

    idx_i_to_j_cov, score_i_to_j_cov = _topk_per_row(coverage_i_to_j, k)
    idx_i_to_j_iou, score_i_to_j_iou = _topk_per_row(iou, k)
    idx_j_to_i_cov, score_j_to_i_cov = _topk_per_row(coverage_j_to_i, k)
    idx_j_to_i_iou, score_j_to_i_iou = _topk_per_row(iou.T, k)

    for idx_arr, score_arr, zero_area_mask in (
        (idx_i_to_j_cov, score_i_to_j_cov, area_i == 0),
        (idx_i_to_j_iou, score_i_to_j_iou, area_i == 0),
        (idx_j_to_i_cov, score_j_to_i_cov, area_j == 0),
        (idx_j_to_i_iou, score_j_to_i_iou, area_j == 0),
    ):
        idx_arr[zero_area_mask] = -1
        score_arr[zero_area_mask] = 0.0

    pose_angle_scale_rad = np.radians(pose_angle_scale_deg)
    pose_i_to_j = pose_similarity_matrix(
        positions_i, yaws_i, positions_j, yaws_j, pose_dist_scale_m, pose_angle_scale_rad
    )
    combined_i_to_j = combine_alpha * coverage_i_to_j + (1.0 - combine_alpha) * pose_i_to_j
    combined_j_to_i = combine_alpha * coverage_j_to_i + (1.0 - combine_alpha) * pose_i_to_j.T

    idx_i_to_j, score_i_to_j = _topk_per_row(combined_i_to_j, k)
    idx_j_to_i, score_j_to_i = _topk_per_row(combined_j_to_i, k)

    return ViewMatchCache(
        scene_id=scene_id, plan_name=plan_name, traj_i=traj_i, traj_j=traj_j, k=k,
        meters_per_pixel=meters_per_pixel, max_line_len_px=max_line_len_px,
        combine_alpha=combine_alpha, pose_dist_scale_m=pose_dist_scale_m,
        pose_angle_scale_deg=pose_angle_scale_deg,
        n_frames_i=footprints_i.shape[0], n_frames_j=footprints_j.shape[0],
        area_i=area_i, area_j=area_j,
        idx_i_to_j_coverage=idx_i_to_j_cov, score_i_to_j_coverage=score_i_to_j_cov,
        idx_i_to_j_iou=idx_i_to_j_iou, score_i_to_j_iou=score_i_to_j_iou,
        idx_i_to_j=idx_i_to_j, score_i_to_j=score_i_to_j,
        idx_j_to_i_coverage=idx_j_to_i_cov, score_j_to_i_coverage=score_j_to_i_cov,
        idx_j_to_i_iou=idx_j_to_i_iou, score_j_to_i_iou=score_j_to_i_iou,
        idx_j_to_i=idx_j_to_i, score_j_to_i=score_j_to_i,
    )


def view_match_cache_name(plan_name: str, i: int, j: int) -> str:
    """Cache filename for the unordered state-index pair (i, j) -- ported verbatim."""
    lo, hi = (i, j) if i <= j else (j, i)
    return f"view_match_{plan_name}_{lo:02d}{hi:02d}.npz"


def build_view_match_caches_for_scene(
    scene_id: str,
    meta_dir: Path,
    navmesh: HouseNavmesh,
    trajectories: dict[int, Trajectory],
    plan_name: str = "default",
    k: int = DEFAULT_K,
    max_line_len_px: float = DEFAULT_MAX_LINE_LEN_PX,
    combine_alpha: float = DEFAULT_COMBINE_ALPHA,
    pose_dist_scale_m: float = DEFAULT_POSE_DIST_SCALE_M,
    pose_angle_scale_deg: float = DEFAULT_POSE_ANGLE_SCALE_DEG,
    overwrite: bool = False,
) -> list[Path]:
    """Write `view_match_<plan_name>_<lo><hi>.npz` for every pair of `trajectories` into `meta_dir`.

    Args:
        trajectories: `{state_index: Trajectory}`; footprints are computed once per state.

    Returns:
        Paths written (none if fewer than two trajectories).
    """
    indices = sorted(trajectories.keys())
    if len(indices) < 2:
        return []

    pair_indices = [(i, j) for a, i in enumerate(indices) for j in indices[a + 1 :]]
    pending_pairs = [
        (i, j)
        for i, j in pair_indices
        if overwrite or not (meta_dir / view_match_cache_name(plan_name, i, j)).exists()
    ]
    if not pending_pairs:
        return []

    footprints: dict[int, sparse.csr_matrix] = {}
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    needed = sorted({idx for pair in pending_pairs for idx in pair})
    for idx in needed:
        trajectory = trajectories[idx]
        footprints[idx] = compute_frame_footprints(
            trajectory, navmesh, max_line_len_px=max_line_len_px
        )
        poses[idx] = frame_positions_and_yaws(trajectory)

    written: list[Path] = []
    for i, j in pending_pairs:
        positions_i, yaws_i = poses[i]
        positions_j, yaws_j = poses[j]
        cache = compute_view_match(
            footprints[i], footprints[j],
            positions_i, yaws_i, positions_j, yaws_j,
            scene_id=scene_id, plan_name=plan_name, traj_i=i, traj_j=j, k=k,
            meters_per_pixel=navmesh.meters_per_pixel,
            max_line_len_px=max_line_len_px,
            combine_alpha=combine_alpha,
            pose_dist_scale_m=pose_dist_scale_m,
            pose_angle_scale_deg=pose_angle_scale_deg,
        )
        cache_path = meta_dir / view_match_cache_name(plan_name, i, j)
        cache.save(cache_path)
        written.append(cache_path)

    return written
