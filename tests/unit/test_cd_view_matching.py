"""Tests for scenesmith.change_detection.view_matching (SceneSmith-CD meta persistence)."""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from scenesmith.change_detection.config import CDConfig
from scenesmith.change_detection.coverage_planner import build_coverage_plan
from scenesmith.change_detection.navmesh import build_navmesh
from scenesmith.change_detection.sample_scene_states import sample_states, write_state
from scenesmith.change_detection.scene_inventory import load_scene_inventory
from scenesmith.change_detection.trajectories import assemble_trajectory
from scenesmith.change_detection.trajectory_renderer import build_trajectory_renderer
from scenesmith.change_detection.view_matching import (
    ViewMatchCache,
    _topk_per_row,
    build_view_match_caches_for_scene,
    compute_frame_footprints,
    compute_view_match,
    pose_similarity_matrix,
    view_match_cache_name,
)

SCENE_047_DIR = Path(__file__).resolve().parents[2] / "data" / "House" / "scene_047"

pytestmark = pytest.mark.skipif(
    not SCENE_047_DIR.exists(),
    reason="Example scenes not found under data/House (see README)",
)


def test_pose_similarity_matrix_identical_poses_score_one():
    positions = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    yaws = np.array([0.0], dtype=np.float32)
    scores = pose_similarity_matrix(positions, yaws, positions, yaws, dist_scale_m=2.0, angle_scale_rad=1.0)
    assert scores.shape == (1, 1)
    assert scores[0, 0] == pytest.approx(1.0)


def test_pose_similarity_matrix_decays_with_distance():
    positions_i = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    positions_j = np.array([[0.0, 0.0, 1.5], [5.0, 0.0, 1.5]], dtype=np.float32)
    yaws = np.array([0.0], dtype=np.float32)
    yaws_j = np.array([0.0, 0.0], dtype=np.float32)
    scores = pose_similarity_matrix(positions_i, yaws, positions_j, yaws_j, dist_scale_m=2.0, angle_scale_rad=1.0)
    assert scores[0, 0] > scores[0, 1]


def test_topk_per_row_basic():
    scores = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.8]])
    idx, score = _topk_per_row(scores, k=2)
    assert idx[0].tolist() == [1, 2]
    np.testing.assert_allclose(score[0], [0.9, 0.5])
    assert idx[1].tolist() == [2, 0]


def test_topk_per_row_pads_when_k_exceeds_columns():
    scores = np.array([[0.5, 0.2]])
    idx, score = _topk_per_row(scores, k=5)
    assert idx.shape == (1, 5)
    assert idx[0, 0] == 0
    assert idx[0, -1] == -1
    assert score[0, -1] == 0.0


def test_compute_view_match_perfect_overlap_gives_coverage_one():
    # Two identical footprints -> coverage/IoU both 1.0 for the matching frame.
    footprints_i = sparse.csr_matrix(np.array([[1, 1, 0, 0]], dtype=np.uint8))
    footprints_j = sparse.csr_matrix(np.array([[1, 1, 0, 0]], dtype=np.uint8))
    positions = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    yaws = np.array([0.0], dtype=np.float32)

    cache = compute_view_match(
        footprints_i, footprints_j, positions, yaws, positions, yaws,
        scene_id="test", plan_name="default", traj_i=0, traj_j=1, k=1,
    )
    assert cache.score_i_to_j_coverage[0, 0] == pytest.approx(1.0)
    assert cache.score_i_to_j_iou[0, 0] == pytest.approx(1.0)


def test_compute_view_match_zero_area_frame_gets_padded():
    footprints_i = sparse.csr_matrix(np.array([[0, 0, 0, 0]], dtype=np.uint8))  # Empty footprint.
    footprints_j = sparse.csr_matrix(np.array([[1, 1, 0, 0]], dtype=np.uint8))
    positions = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    yaws = np.array([0.0], dtype=np.float32)

    cache = compute_view_match(
        footprints_i, footprints_j, positions, yaws, positions, yaws,
        scene_id="test", plan_name="default", traj_i=0, traj_j=1, k=1,
    )
    assert cache.idx_i_to_j_coverage[0, 0] == -1
    assert cache.score_i_to_j_coverage[0, 0] == 0.0


def test_view_match_cache_name_sorts_pair():
    assert view_match_cache_name("default", 2, 0) == view_match_cache_name("default", 0, 2)
    assert view_match_cache_name("default", 0, 2) == "view_match_default_0002.npz"


def test_view_match_cache_save_load_round_trip(tmp_path):
    footprints_i = sparse.csr_matrix(np.array([[1, 0], [0, 1]], dtype=np.uint8))
    footprints_j = sparse.csr_matrix(np.array([[1, 1], [0, 0]], dtype=np.uint8))
    positions = np.array([[0.0, 0.0, 1.5], [1.0, 0.0, 1.5]], dtype=np.float32)
    yaws = np.array([0.0, 1.0], dtype=np.float32)

    cache = compute_view_match(
        footprints_i, footprints_j, positions, yaws, positions, yaws,
        scene_id="scene_047", plan_name="default", traj_i=0, traj_j=1, k=2,
    )
    path = tmp_path / "view_match_default_0001.npz"
    cache.save(path)
    loaded = ViewMatchCache.load(path)

    assert loaded.scene_id == cache.scene_id
    assert loaded.traj_i == cache.traj_i
    assert loaded.traj_j == cache.traj_j
    assert loaded.k == cache.k
    np.testing.assert_array_equal(loaded.idx_i_to_j, cache.idx_i_to_j)
    np.testing.assert_allclose(loaded.score_i_to_j, cache.score_i_to_j)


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
def small_trajectories(inventory, navmesh, cfg, tmp_path_factory):
    states = sample_states(inventory, cfg.sampling)[:2]
    states_dir = tmp_path_factory.mktemp("cd_vm_states")
    for s in states:
        write_state(SCENE_047_DIR, inventory, s, states_dir)

    trajectories = {}
    for s in states:
        dmd_path = states_dir / f"state_{s.state_index:02d}" / "house.dmd.yaml"
        renderer = build_trajectory_renderer(
            dmd_path,
            SCENE_047_DIR,
            width=cfg.camera.planning_resolution[0],
            height=cfg.camera.planning_resolution[1],
            hfov_degrees=cfg.camera.hfov_degrees,
        )
        plan = build_coverage_plan(
            scene_id=inventory.scene_id,
            state_index=s.state_index,
            navmesh=navmesh,
            renderer=renderer,
            target_ids=sorted(s.kept_ids),
            config=cfg.coverage_plan,
            eye_height_m=cfg.camera.eye_height_m,
            hfov_degrees=cfg.camera.hfov_degrees,
            min_clearance_m=cfg.navmesh.min_clearance_m,
            seed=cfg.sampling.seed,
        )
        trajectory = assemble_trajectory(
            plan, cfg.trajectory, cfg.camera.eye_height_m, (128, 128), cfg.camera.hfov_degrees
        )
        trajectories[s.state_index] = trajectory
    return trajectories


def test_compute_frame_footprints_nonzero_and_subset_of_navmesh(navmesh, small_trajectories):
    trajectory = next(iter(small_trajectories.values()))
    footprints = compute_frame_footprints(trajectory, navmesh)
    assert footprints.shape[0] == len(trajectory.frames)
    assert footprints.nnz > 0

    navigable_flat = navmesh.grid.reshape(-1)
    footprint_indices = footprints.tocsr().indices
    # Every revealed cell must itself be a navigable grid cell.
    assert navigable_flat[footprint_indices].all()


def test_build_view_match_caches_for_scene(navmesh, small_trajectories, inventory, tmp_path):
    written = build_view_match_caches_for_scene(inventory.scene_id, tmp_path, navmesh, small_trajectories)
    assert len(written) == 1
    assert written[0].name == "view_match_default_0001.npz"

    cache = ViewMatchCache.load(written[0])
    assert cache.n_frames_i == len(small_trajectories[0].frames)
    assert cache.n_frames_j == len(small_trajectories[1].frames)


def test_build_view_match_caches_skips_with_fewer_than_two_trajectories(navmesh, inventory, tmp_path):
    written = build_view_match_caches_for_scene(inventory.scene_id, tmp_path, navmesh, {0: None})
    assert written == []
