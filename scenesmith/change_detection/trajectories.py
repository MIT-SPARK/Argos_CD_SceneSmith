"""Dense camera trajectories from a routed CoveragePlan (port of HSSD-CD's, in Z-up).

Eye height is added on Z, yaw is atan2(dy, dx), and orientations come from `look_at`, so a
frame's pose matches how its candidate's visibility was tested. Position follows each segment's
navmesh polyline; rotation is slerped independently (scipy `Slerp`).
"""

from __future__ import annotations

import dataclasses as dc
import json
import math

from pathlib import Path

import numpy as np

from pydrake.math import RigidTransform, RotationMatrix
from scipy.spatial.transform import Rotation, Slerp

from scenesmith.change_detection.config import TrajectoryConfig
from scenesmith.change_detection.coverage_planner import CoveragePlan
from scenesmith.change_detection.trajectory_renderer import look_at


@dc.dataclass
class CameraFrame:
    position: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]  # Scalar-first quaternion, Z-up.


@dc.dataclass
class Trajectory:
    fps: float
    resolution: tuple[int, int]
    hfov_degrees: float
    frames: list[CameraFrame]

    def to_dict(self) -> dict:
        return {
            "fps": self.fps,
            "resolution": list(self.resolution),
            "hfov_degrees": self.hfov_degrees,
            "frames": [dc.asdict(f) for f in self.frames],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            fps=d["fps"],
            resolution=tuple(d["resolution"]),
            hfov_degrees=d["hfov_degrees"],
            frames=[
                CameraFrame(position=tuple(f["position"]), rotation_wxyz=tuple(f["rotation_wxyz"]))
                for f in d["frames"]
            ],
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "Trajectory":
        return cls.from_dict(json.loads(path.read_text()))


def yaw_pitch_to_rotation(yaw_rad: float, pitch_rad: float) -> RotationMatrix:
    """The same yaw/pitch -> orientation convention `Candidate.pose()` uses, factored
    out so trajectory assembly can slerp between two stops' orientations consistently with how
    their visibility was originally tested."""
    direction = np.array(
        [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), np.sin(pitch_rad)]
    )
    return look_at(np.zeros(3), direction).rotation()


def yaw_facing(dx: float, dy: float) -> float:
    """Yaw (radians) so the camera faces direction (dx, dy) -- Z-up `atan2(dy, dx)`, matching
    `look_at`'s yaw=0 => +X-facing convention (NOT the reference's Y-up `atan2(-dx, -dz)`)."""
    return math.atan2(dy, dx)


def compute_segment_frame_count(
    linear_delta_m: float, angular_delta_deg: float, walk_step_m: float, rotation_step_deg: float
) -> int:
    """Ported verbatim: whichever axis (walking distance or turning angle) needs more resolution
    determines the frame count for one segment. Always >= 1."""
    linear_steps = math.ceil(linear_delta_m / walk_step_m) if linear_delta_m > 0 else 0
    angular_steps = math.ceil(angular_delta_deg / rotation_step_deg) if angular_delta_deg > 0 else 0
    return max(1, linear_steps, angular_steps)


def resample_polyline_by_count(points: list[np.ndarray], n: int) -> list[np.ndarray]:
    """Ported verbatim: resample a polyline to an EXACT count `n`, evenly spaced in arc length.
    Guarantees the first/last output points exactly match points[0]/points[-1]."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 1 or n == 1:
        return [pts[0].copy() for _ in range(n)]

    segment_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cumulative[-1]

    if total_length == 0.0:
        return [pts[0].copy() for _ in range(n)]

    sample_arc_lengths = np.linspace(0.0, total_length, n)
    segment_idx = np.clip(
        np.searchsorted(cumulative, sample_arc_lengths, side="right") - 1, 0, len(segment_lengths) - 1
    )

    resampled = []
    for arc_len, seg_i in zip(sample_arc_lengths, segment_idx):
        seg_start_arc = cumulative[seg_i]
        seg_len = segment_lengths[seg_i]
        t = 0.0 if seg_len == 0.0 else (arc_len - seg_start_arc) / seg_len
        resampled.append(pts[seg_i] + t * (pts[seg_i + 1] - pts[seg_i]))
    resampled[-1] = pts[-1].copy()
    return resampled


def _rotation_to_wxyz(rotation: RotationMatrix) -> tuple[float, float, float, float]:
    q = rotation.ToQuaternion()
    return (q.w(), q.x(), q.y(), q.z())


def _slerp(rotation_a: RotationMatrix, rotation_b: RotationMatrix, t: float) -> RotationMatrix:
    """Slerp between two orientations via scipy (Drake has no built-in slerp)."""
    qa, qb = rotation_a.ToQuaternion(), rotation_b.ToQuaternion()
    # scipy's Rotation.from_quat wants (x, y, z, w) order.
    key_rots = Rotation.from_quat([[qa.x(), qa.y(), qa.z(), qa.w()], [qb.x(), qb.y(), qb.z(), qb.w()]])
    slerp = Slerp([0.0, 1.0], key_rots)
    x, y, z, w = slerp(t).as_quat()
    from pydrake.common.eigen_geometry import Quaternion

    return RotationMatrix(Quaternion(w=w, x=x, y=y, z=z))


def _rotation_angle_deg(rotation_a: RotationMatrix, rotation_b: RotationMatrix) -> float:
    relative = rotation_a.inverse() @ rotation_b
    return float(np.rad2deg(relative.ToAngleAxis().angle()))


def assemble_trajectory(
    coverage_plan: CoveragePlan,
    config: TrajectoryConfig,
    eye_height_m: float,
    resolution: tuple[int, int],
    hfov_degrees: float,
) -> Trajectory:
    """Turn a routed CoveragePlan into frames.

    Args:
        coverage_plan: `.route` (eye-height stops) and `.route_polylines` (floor-level paths).
        config: walk_step_m, rotation_step_deg, dwell_frames, fps, face_forward_before_move.
        eye_height_m, resolution, hfov_degrees: Recorded in the trajectory.

    Raises:
        ValueError: If the number of polylines does not match the route.
    """
    route = coverage_plan.route
    route_polylines = coverage_plan.route_polylines
    if len(route_polylines) != len(route) - 1:
        raise ValueError(
            f"route_polylines has {len(route_polylines)} segments, expected "
            f"{len(route) - 1} for a {len(route)}-stop route."
        )

    def frame_at(position_floor_xy: np.ndarray, rotation: RotationMatrix) -> CameraFrame:
        position = (float(position_floor_xy[0]), float(position_floor_xy[1]), eye_height_m)
        return CameraFrame(position=position, rotation_wxyz=_rotation_to_wxyz(rotation))

    frames: list[CameraFrame] = []

    def dwell(position_floor_xy: np.ndarray, rotation: RotationMatrix) -> None:
        target_frame = frame_at(position_floor_xy, rotation)
        held = 0
        for f in reversed(frames):
            if f.position == target_frame.position and f.rotation_wxyz == target_frame.rotation_wxyz:
                held += 1
            else:
                break
        for _ in range(max(0, config.dwell_frames - held)):
            frames.append(target_frame)

    if not route:
        return Trajectory(fps=config.fps, resolution=resolution, hfov_degrees=hfov_degrees, frames=[])

    first_rotation = yaw_pitch_to_rotation(route[0]["yaw_rad"], route[0]["pitch_rad"])
    dwell(np.array(route[0]["position"][:2]), first_rotation)

    for k in range(len(route) - 1):
        start_stop, end_stop = route[k], route[k + 1]
        polyline = [np.asarray(p, dtype=np.float64) for p in route_polylines[k]]
        linear_delta_m = float(np.linalg.norm(np.diff(np.array(polyline), axis=0), axis=1).sum())

        r_start = yaw_pitch_to_rotation(start_stop["yaw_rad"], start_stop["pitch_rad"])
        r_end = yaw_pitch_to_rotation(end_stop["yaw_rad"], end_stop["pitch_rad"])

        r_walk_start = r_start
        if config.face_forward_before_move:
            dx = float(polyline[-1][0] - polyline[0][0])
            dy = float(polyline[-1][1] - polyline[0][1])
            if dx != 0.0 or dy != 0.0:
                r_facing = yaw_pitch_to_rotation(yaw_facing(dx, dy), start_stop["pitch_rad"])
                turn_deg = _rotation_angle_deg(r_start, r_facing)
                n_turn_steps = compute_segment_frame_count(
                    0.0, turn_deg, config.walk_step_m, config.rotation_step_deg
                )
                start_floor_xy = np.array(start_stop["position"][:2])
                for i in range(1, n_turn_steps + 1):
                    t = i / n_turn_steps
                    frames.append(frame_at(start_floor_xy, _slerp(r_start, r_facing, t)))
                r_walk_start = r_facing

        angular_delta_deg = _rotation_angle_deg(r_walk_start, r_end)
        n_steps = compute_segment_frame_count(
            linear_delta_m, angular_delta_deg, config.walk_step_m, config.rotation_step_deg
        )
        positions = resample_polyline_by_count(polyline, n_steps + 1)

        for i in range(1, n_steps + 1):
            t = i / n_steps
            frames.append(frame_at(positions[i], _slerp(r_walk_start, r_end, t)))

        dwell(np.array(end_stop["position"][:2]), r_end)

    return Trajectory(fps=config.fps, resolution=resolution, hfov_degrees=hfov_degrees, frames=frames)
