"""Tests for scenesmith.change_detection.trajectories (need data/House; skipped otherwise)."""

from pathlib import Path

import numpy as np
import pytest

from pydrake.common.eigen_geometry import Quaternion
from pydrake.math import RotationMatrix

from scenesmith.change_detection.config import CDConfig
from scenesmith.change_detection.coverage_planner import build_coverage_plan
from scenesmith.change_detection.navmesh import build_navmesh
from scenesmith.change_detection.sample_scene_states import sample_states, write_state
from scenesmith.change_detection.scene_inventory import load_scene_inventory
from scenesmith.change_detection.trajectories import (
    assemble_trajectory,
    compute_segment_frame_count,
    resample_polyline_by_count,
    yaw_facing,
)
from scenesmith.change_detection.trajectory_renderer import build_trajectory_renderer

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


@pytest.fixture(scope="module")
def cfg():
    return CDConfig.load()


@pytest.fixture(scope="module")
def inventory(cfg):
    return load_scene_inventory(SCENE_047_DIR, config=cfg.inventory)


@pytest.fixture(scope="module")
def navmesh(inventory, cfg):
    return build_navmesh(SCENE_047_DIR, inventory, config=cfg.navmesh)


@pytest.fixture(scope="module")
def plan(inventory, navmesh, cfg, tmp_path_factory):
    states = sample_states(inventory, cfg.sampling)
    state = states[0]
    state_dir = tmp_path_factory.mktemp("cd_traj_state")
    write_state(SCENE_047_DIR, inventory, state, state_dir)
    dmd_path = state_dir / f"state_{state.state_index:02d}" / "house.dmd.yaml"
    renderer = build_trajectory_renderer(
        dmd_path,
        SCENE_047_DIR,
        width=cfg.camera.planning_resolution[0],
        height=cfg.camera.planning_resolution[1],
        hfov_degrees=cfg.camera.hfov_degrees,
    )
    return build_coverage_plan(
        scene_id=inventory.scene_id,
        state_index=state.state_index,
        navmesh=navmesh,
        renderer=renderer,
        target_ids=sorted(state.kept_ids),
        config=cfg.coverage_plan,
        eye_height_m=cfg.camera.eye_height_m,
        hfov_degrees=cfg.camera.hfov_degrees,
        min_clearance_m=cfg.navmesh.min_clearance_m,
        seed=cfg.sampling.seed,
    )


@pytest.fixture(scope="module")
def trajectory(plan, cfg):
    return assemble_trajectory(
        plan, cfg.trajectory, cfg.camera.eye_height_m, cfg.camera.render_resolution, cfg.camera.hfov_degrees
    )


def test_frame_count_matches_segment_formula(plan, cfg):
    """Total frame count must match `compute_segment_frame_count` per segment.

    Uses face_forward_before_move=False, and mirrors `dwell()`, which adds one frame fewer when the
    walk's last frame already equals the stop pose.
    """
    import dataclasses as dc

    from scenesmith.change_detection.trajectories import (
        _rotation_to_wxyz,
        _slerp,
        resample_polyline_by_count,
        yaw_pitch_to_rotation,
    )

    no_turn_cfg = dc.replace(cfg.trajectory, face_forward_before_move=False)
    trajectory = assemble_trajectory(
        plan, no_turn_cfg, cfg.camera.eye_height_m, cfg.camera.render_resolution, cfg.camera.hfov_degrees
    )

    route = plan.route
    expected = no_turn_cfg.dwell_frames  # Initial dwell at stop 0 (frames list starts empty, no dedup possible).
    for k in range(len(route) - 1):
        polyline = [np.asarray(p, dtype=np.float64) for p in plan.route_polylines[k]]
        linear_delta_m = float(np.linalg.norm(np.diff(np.array(polyline), axis=0), axis=1).sum())
        r_start = yaw_pitch_to_rotation(route[k]["yaw_rad"], route[k]["pitch_rad"])
        r_end = yaw_pitch_to_rotation(route[k + 1]["yaw_rad"], route[k + 1]["pitch_rad"])
        relative = r_start.inverse() @ r_end
        angular_delta_deg = float(np.rad2deg(relative.ToAngleAxis().angle()))
        n_steps = compute_segment_frame_count(
            linear_delta_m, angular_delta_deg, no_turn_cfg.walk_step_m, no_turn_cfg.rotation_step_deg
        )
        # Compare full pose tuples, as dwell() does (slerp at t=1 need not equal r_end exactly).
        positions = resample_polyline_by_count(polyline, n_steps + 1)
        last_walk_rotation = _slerp(r_start, r_end, 1.0)
        last_walk_matches_target = (
            np.array_equal(positions[n_steps], np.array(route[k + 1]["position"][:2]))
            and _rotation_to_wxyz(last_walk_rotation) == _rotation_to_wxyz(r_end)
        )
        expected += n_steps + (no_turn_cfg.dwell_frames - 1 if last_walk_matches_target else no_turn_cfg.dwell_frames)

    assert len(trajectory.frames) == expected


def test_every_frame_xy_is_navigable(trajectory, navmesh):
    for frame in trajectory.frames:
        xy = np.array(frame.position[:2])
        assert navmesh.is_navigable(xy)


def test_consecutive_rotations_bounded_by_rotation_step(trajectory, cfg):
    for a, b in zip(trajectory.frames[:-1], trajectory.frames[1:]):
        ra = RotationMatrix(Quaternion(wxyz=a.rotation_wxyz))
        rb = RotationMatrix(Quaternion(wxyz=b.rotation_wxyz))
        relative = ra.inverse() @ rb
        angle_deg = abs(np.rad2deg(relative.ToAngleAxis().angle()))
        # Small numerical slack above the configured step.
        assert angle_deg <= cfg.trajectory.rotation_step_deg + 1e-6


def test_resample_polyline_by_count_preserves_endpoints():
    points = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0])]
    resampled = resample_polyline_by_count(points, 5)
    assert len(resampled) == 5
    np.testing.assert_allclose(resampled[0], points[0])
    np.testing.assert_allclose(resampled[-1], points[-1])


def test_resample_polyline_by_count_single_point_repeats():
    resampled = resample_polyline_by_count([np.array([1.0, 2.0])], 3)
    assert len(resampled) == 3
    for p in resampled:
        np.testing.assert_allclose(p, [1.0, 2.0])


def test_compute_segment_frame_count_is_at_least_one():
    assert compute_segment_frame_count(0.0, 0.0, 0.15, 10.0) == 1


def test_compute_segment_frame_count_picks_the_larger_axis():
    # Long walk, small turn -> linear axis dominates.
    assert compute_segment_frame_count(3.0, 5.0, 0.15, 10.0) == 20
    # Small walk, big turn -> angular axis dominates.
    assert compute_segment_frame_count(0.1, 90.0, 0.15, 10.0) == 9


def test_yaw_facing_matches_look_at_convention():
    # +X direction -> yaw 0 (matches look_at's yaw=0 => +X-facing convention).
    assert yaw_facing(1.0, 0.0) == pytest.approx(0.0)
    # +Y direction -> yaw pi/2.
    assert yaw_facing(0.0, 1.0) == pytest.approx(np.pi / 2)
